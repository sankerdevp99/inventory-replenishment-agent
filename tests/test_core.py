import json
import re

import pytest
from langgraph.types import Command

from replenish.agent import AgentContext, ReflectionMemory, build_graph, monitor_flags
from replenish.baselines import SQCheapestPolicy, SQPolicy
from replenish.config import SimConfig
from replenish.forecasting import forecast
from replenish.guardrails import check_purchase_order
from replenish.llm import LLMResponse, ScriptedLLM, ToolCall
from replenish.metrics import episode_kpis
from replenish.runner import run_agent, run_baseline
from replenish.scenario import make_scenario
from replenish.simulator import OrderError, WarehouseSim
from replenish.tools import ToolBox


def make_sim(seed=0, **kw):
    return WarehouseSim(make_scenario(SimConfig(seed=seed, **kw)))


# ---------------------------------------------------------------- scenario / simulator
def test_scenario_is_deterministic():
    a, b = make_scenario(SimConfig(seed=3)), make_scenario(SimConfig(seed=3))
    assert (a.demand == b.demand).all() and (a.delay == b.delay).all()
    assert [p.start for p in a.promotions] == [p.start for p in b.promotions]


def test_inventory_balance_and_costs():
    sim = make_sim()
    sku = sim.sku_ids[0]
    start = sim.on_hand[sku]
    po = sim.place_order(sku, "S1", 100)
    while sim.day <= po.arrival_day:
        sim.receive()
        sim.end_day()
    sold = sum(r.sold for r in sim.records if r.sku == sku)
    assert sim.on_hand[sku] == start + 100 - sold
    assert all(v >= 0 for v in sim.costs.values())


def test_unavailable_supplier_rejects_order():
    sim = make_sim()
    d = next(d for d in sim.sc.disruptions if d.kind == "unavailable") if any(
        d.kind == "unavailable" for d in sim.sc.disruptions) else None
    if d is None:
        pytest.skip("no 'unavailable' disruption in this seed")
    sim.day = d.start
    with pytest.raises(OrderError):
        sim.place_order(sim.sku_ids[0], d.supplier, 500)


def test_forecast_constant_series():
    fc = forecast([10] * 28, first_day=0, horizon=7)
    assert fc["total_mean"] == pytest.approx(70, rel=0.01)


# ---------------------------------------------------------------- baselines
@pytest.mark.parametrize("name", ["sq", "sq_cheapest"])
def test_baselines_run_full_horizon(name):
    k = run_baseline(SimConfig(seed=1), name)["kpis"]
    assert k["days"] == 90 and 0.8 < k["fill_rate"] <= 1.0


# ---------------------------------------------------------------- guardrails / tools
def test_guardrails_block_overstock_and_flag_approval():
    sim = make_sim()
    sku = sim.sku_ids[0]
    huge = check_purchase_order(sim, sku, "S2", 100_000)
    assert not huge.allowed and any("cover" in r for r in huge.reasons)
    big_ok = None
    for q in range(10, 2000, 10):
        g = check_purchase_order(sim, sku, "S2", q)
        if g.allowed and g.needs_approval:
            big_ok = g
            break
    small = check_purchase_order(sim, sku, "S1", 5)
    assert small.allowed and not small.needs_approval
    assert big_ok is None or big_ok.order_value > sim.cfg.approval_threshold


def test_toolbox_reports_errors_instead_of_raising():
    tb = ToolBox(make_sim())
    assert "error" in tb.call("get_supplier_quotes", {"sku_id": "NOPE", "qty": 5})
    assert "error" in tb.call("calculate_order_quantity", {"wrong": 1})
    assert "error" in tb.call("not_a_tool", {})


# ---------------------------------------------------------------- agent graph with a scripted LLM
def scripted_policy(history):
    """Mimics an efficient agent: one turn of parallel proposals sized by the calculator."""
    n_tools = sum(1 for kind, _ in history if kind == "tools")
    if n_tools == 0:
        text = history[0][1]
        context = json.loads(text[text.index("{"):text.rindex("}") + 1])
        calls = [ToolCall(None, "propose_purchase_order",
                          {"sku_id": f["sku"], "supplier_id": "S2", "target_cover_days": 14,
                           "rationale": "restock to 14 days cover"})
                 for f in context["flagged"]]
        return LLMResponse("restocking flagged SKUs", calls)
    return LLMResponse("done", [])


def test_agent_episode_with_scripted_llm():
    res = run_agent(SimConfig(seed=0, horizon_days=30),
                    ScriptedLLM(scripted_policy, reflect=lambda p: {"lessons": ["keep 14 days cover"]}),
                    log=lambda *_: None)
    assert res["kpis"]["days"] == 30
    assert res["kpis"]["n_purchase_orders"] > 0
    assert res["agent_stats"]["sessions"] > 0
    assert res["lessons_history"] and res["lessons_history"][0]["lessons"] == ["keep 14 days cover"]


def test_human_approval_interrupt_and_resume():
    sim = make_sim(approval_threshold=1.0)  # every order needs approval
    for s in sim.sku_ids:
        sim.on_hand[s] = 1  # everything is low -> flagged
    ctx = AgentContext(sim=sim, llm=ScriptedLLM(scripted_policy), approval_mode="human")
    graph = build_graph(ctx)
    cfg = {"configurable": {"thread_id": "t1"}}
    out = graph.invoke({}, cfg)
    assert "__interrupt__" in out
    orders = out["__interrupt__"][0].value["orders"]
    assert orders and not sim.orders  # nothing placed before approval
    decisions = {o["proposal_id"]: i == 0 for i, o in enumerate(orders)}  # approve only the first
    graph.invoke(Command(resume=decisions), cfg)
    assert len(sim.orders) == 1 and sim.orders[0].sku == orders[0]["sku"]


def test_monitor_flags_new_promotion_once():
    sim = make_sim()
    ctx = AgentContext(sim=sim, llm=ScriptedLLM(scripted_policy))
    p = sim.sc.promotions[0]
    sim.day = p.announce_day
    first = [f for f in monitor_flags(ctx) if any(p.id in r for r in f["reasons"])]
    second = [f for f in monitor_flags(ctx) if any(p.id in r for r in f["reasons"])]
    assert first and not second


def test_reflection_memory_caps_lessons():
    m = ReflectionMemory()
    m.update(15, [f"lesson {i}" for i in range(9)])
    assert len(m.lessons) == 5 and "Lessons learned" in m.render()


# ---------------------------------------------------------------- Gemini record/replay cache (no network)
def test_gemini_cache_replays_without_calling_api(tmp_path, monkeypatch):
    pytest.importorskip("google.genai")
    from google.genai import types

    from replenish.llm import GeminiLLM

    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    llm = GeminiLLM(min_interval_s=0, cache_dir=str(tmp_path))
    calls = {"n": 0}

    def fake_generate_content(model, contents, config):
        calls["n"] += 1
        return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(
            role="model", parts=[types.Part(function_call=types.FunctionCall(name="get_upcoming_events", args={}))]))])

    monkeypatch.setattr(llm.client.models, "generate_content", fake_generate_content)
    r1 = llm.start_chat("sys", []).send_user("hello")
    r2 = llm.start_chat("sys", []).send_user("hello")  # identical request -> served from disk
    assert calls["n"] == 1 and llm.usage.cache_hits == 1
    assert [c.name for c in r1.tool_calls] == [c.name for c in r2.tool_calls] == ["get_upcoming_events"]
