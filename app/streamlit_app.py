"""Interactive demo: step through the simulation day by day; approve or reject high-value POs yourself.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import os

import pandas as pd
import streamlit as st
from langgraph.types import Command

from replenish.agent import AgentContext, build_graph, reflect
from replenish.config import SimConfig
from replenish.llm import GeminiLLM
from replenish.metrics import episode_kpis
from replenish.runner import run_baseline
from replenish.scenario import make_scenario
from replenish.simulator import WarehouseSim

st.set_page_config(page_title="Inventory Replenishment Agent", layout="wide")
st.title("Autonomous Inventory Replenishment Agent")
st.caption("LangGraph + Gemini. The agent proposes purchase orders; high-value orders wait for YOUR approval.")

with st.sidebar:
    seed = st.number_input("Scenario seed", 0, 999, 0)
    horizon = st.slider("Horizon (days)", 30, 90, 60, 10)
    threshold = st.number_input("Approval threshold ($)", 500, 20000, 3000, 500)
    if st.button("Start new simulation", type="primary"):
        if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            st.error("Set GEMINI_API_KEY first (see README).")
        else:
            cfg = SimConfig(seed=int(seed), horizon_days=int(horizon), approval_threshold=float(threshold))
            sim = WarehouseSim(make_scenario(cfg))
            ctx = AgentContext(sim=sim, llm=GeminiLLM(), approval_mode="human")
            st.session_state.update(cfg=cfg, sim=sim, ctx=ctx, graph=build_graph(ctx), pending=None)

if "sim" not in st.session_state:
    st.info("Choose a scenario in the sidebar and click **Start new simulation**.")
    st.stop()

ss = st.session_state
sim: WarehouseSim = ss.sim
ctx: AgentContext = ss.ctx


def thread() -> dict:
    return {"configurable": {"thread_id": f"day{sim.day}"}}


def finish_day() -> None:
    sim.end_day()
    if sim.day % ss.cfg.reflect_every_days == 0 and not sim.done:
        reflect(ctx, ss.cfg.reflect_every_days)


def advance(n: int) -> None:
    for _ in range(n):
        if sim.done or ss.pending:
            return
        sim.receive()
        out = ss.graph.invoke({}, thread())
        if "__interrupt__" in out:
            ss.pending = out["__interrupt__"][0].value
            return
        finish_day()


c1, c2, c3 = st.columns(3)
if c1.button("Advance 1 day", disabled=bool(ss.pending) or sim.done):
    with st.spinner("Agent working..."):
        advance(1)
if c2.button("Advance 7 days", disabled=bool(ss.pending) or sim.done):
    with st.spinner("Agent working..."):
        advance(7)
if c3.button("Compare with (s,Q) baselines"):
    ss.baselines = {n: run_baseline(ss.cfg, n)["kpis"] for n in ("sq", "sq_cheapest")}

# ---------------------------------------------------------------- human-in-the-loop approval
if ss.pending:
    st.warning(f"Day {ss.pending['day']}: {len(ss.pending['orders'])} purchase order(s) need your approval")
    decisions = {}
    for o in ss.pending["orders"]:
        decisions[o["proposal_id"]] = st.checkbox(
            f"{o['sku']} from {o['supplier_id']}: {o['qty']} units, ${o['order_value']:,.0f} "
            f"(cover after: {o['cover_days_after']} days) | {o['rationale']}", value=True, key=o["proposal_id"])
    if st.button("Submit decisions", type="primary"):
        ss.graph.invoke(Command(resume=decisions), thread())
        ss.pending = None
        finish_day()
        st.rerun()

# ---------------------------------------------------------------- dashboard
k = episode_kpis(sim)
m = st.columns(5)
m[0].metric("Day", f"{sim.day} / {ss.cfg.horizon_days}")
m[1].metric("Fill rate", f"{k['fill_rate']:.1%}")
m[2].metric("Lost units", k["lost_units"])
m[3].metric("Purchase orders", k["n_purchase_orders"])
m[4].metric("LLM calls", ctx.llm.usage.calls)

if ss.get("baselines") and sim.done:
    st.subheader("Agent vs baselines (same demand)")
    st.dataframe(pd.DataFrame({"agent": k, **ss.baselines}).T[
        ["fill_rate", "stockout_rate", "net_cost", "stockout_penalty", "holding_cost", "n_purchase_orders"]])

if sim.records:
    df = pd.DataFrame([r.__dict__ for r in sim.records])
    st.subheader("On-hand inventory by SKU")
    st.line_chart(df.pivot(index="day", columns="sku", values="on_hand_end"))

left, right = st.columns([2, 1])
with left:
    st.subheader("Agent decisions (latest first)")
    for d in reversed(ctx.decision_log[-15:]):
        with st.expander(f"Day {d['day']}: flagged {[f['sku'] for f in d['flagged']]}, "
                         f"placed {len([p for p in d['placed'] if 'po_id' in p])} PO(s)"):
            st.write(d["summary"] or "(no summary)")
            st.json(d["transcript"], expanded=False)
with right:
    st.subheader("Announced events")
    st.json(sim.announced_events(), expanded=False)
    st.subheader("Reflection memory")
    st.write(ctx.memory.lessons or "(none yet)")
