"""LangGraph replenishment agent.

Daily graph (one run per simulated day):

    START -> monitor --(nothing flagged)--> END
                 |
                 v
              review  (LLM tool-calling loop: briefing -> quotes -> calculator -> propose)
                 |
                 v
              approval (auto-accept small POs; high-value POs -> interrupt() for a human)
                 |
                 v
              execute (place approved POs in the simulator) -> END

Every `reflect_every_days` the runner calls `reflect()`: the LLM reviews recent outcomes and
rewrites a short list of lessons, which are injected into the next system prompts.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .forecasting import forecast
from .guardrails import auto_approver
from .llm import LLM
from .simulator import OrderError, WarehouseSim
from .tools import TOOL_SCHEMAS, ToolBox

SYSTEM_PROMPT = """You are an autonomous inventory replenishment agent for a warehouse.
Each review you get SKUs flagged by a monitor. Decide for each flagged SKU whether to place a purchase order,
with which supplier and how many units, then propose it with `propose_purchase_order`.

Objective: minimise total cost = purchase cost + $40 per purchase order + holding cost + stockout penalty.
Economics you must respect:
- A lost sale costs about 0.9 x unit cost (lost margin + goodwill). Holding one unit for a day costs only
  about 0.0008 x unit cost. Stockouts are therefore ~1000x worse than one extra day of stock - but stock above
  the cover limit is blocked by guardrails, and every PO has a fixed cost.
- Suppliers: S1 QuickShip (fast ~2 days, +12% price), S2 Standard (~5 days, list price),
  S3 BulkValue (~9 days, -12% price, MOQ, extra -5% for large orders). Lead times can slip by a few days.
- Announced promotions multiply demand for a SKU during their window; the forecast tool does NOT include them.
  Add the expected uplift yourself via `extra_expected_units` (= avg daily demand x (multiplier - 1) x promo days
  that fall within your coverage window).
- Announced supplier disruptions make a supplier unavailable or slower; plan around them before they start.

How to work (be efficient - every model turn costs time and quota):
1. The review message already contains the briefing, supplier quotes, events and budget for the flagged SKUs.
   Only call get_sku_briefing / get_supplier_quotes / get_upcoming_events if something you need is missing.
2. In ONE turn, call propose_purchase_order for every SKU that needs stock (parallel calls). Prefer giving
   `target_cover_days` and `extra_expected_units` and let the calculator size the order - never do arithmetic in
   your head. Choose the supplier: cheap slow suppliers are best when current cover lasts beyond their lead time
   (plus a few days for possible delays); use the fast supplier only when stock would run out first.
3. At most one order per SKU. If a proposal is rejected, read the reasons and propose a fixed version or skip.
4. If a SKU does not need an order yet (inventory position incl. open orders is enough), do not propose one.
5. Write one short line per flagged SKU (decision + reason) as text in the same turn as your tool calls.
"""

REFLECT_PROMPT = """You are reviewing the recent performance of an inventory replenishment agent.
Given the statistics below, write at most 5 short, specific, actionable lessons for future decisions
(e.g. which SKUs/suppliers caused stockouts, whether cover targets were too low/high, how to handle promotions).
Keep useful old lessons, drop ones contradicted by the data. Return JSON: {"lessons": ["...", ...]}."""


@dataclass
class ReflectionMemory:
    lessons: list[str] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)

    def render(self) -> str:
        if not self.lessons:
            return ""
        return "\nLessons learned from previous reviews (apply them):\n" + "\n".join(f"- {l}" for l in self.lessons)

    def update(self, day: int, lessons: list[str]) -> None:
        clean = [str(l).strip()[:240] for l in lessons if str(l).strip()][:5]
        if clean:
            self.lessons = clean
            self.history.append({"day": day, "lessons": clean})


@dataclass
class AgentContext:
    sim: WarehouseSim
    llm: LLM
    approval_mode: Literal["auto", "human"] = "auto"
    memory: ReflectionMemory = field(default_factory=ReflectionMemory)
    seen_events: set[str] = field(default_factory=set)
    snoozed_until: dict[str, int] = field(default_factory=dict)
    decision_log: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=lambda: {"sessions": 0, "proposals": 0, "rejections": 0,
                                                 "approval_requests": 0, "approvals_denied": 0,
                                                 "tool_calls": 0, "tool_errors": 0, "max_steps_hit": 0})

    def __post_init__(self):
        self.toolbox = ToolBox(self.sim)


class DayState(TypedDict, total=False):
    day: int
    flagged: list[dict]
    proposals: list[dict]
    approved: list[dict]
    denied: list[dict]
    placed: list[dict]
    transcript: list[dict]
    summary: str


# ---------------------------------------------------------------------- monitor (deterministic)
def monitor_flags(ctx: AgentContext) -> list[dict]:
    sim = ctx.sim
    new_events = [e for e in sim.announced_events() if e["id"] not in ctx.seen_events]
    trigger = sim.sc.supplier("S2").base_lead + 4
    review_day = sim.day % 7 in sim.cfg.review_weekdays  # periodic review with exception alerts
    flags = []
    for sku in sim.sku_ids:
        fc = forecast(sim.demand_history(sku), sim.day, 14)
        cover = sim.inventory_position(sku) / max(fc["avg_daily"], 0.1)
        reasons = []
        snoozed = ctx.snoozed_until.get(sku, -1) >= sim.day
        if cover < sim.cfg.urgent_cover_days or (review_day and cover < trigger + 3 and not snoozed):
            reasons.append(f"low cover: {cover:.1f} days of inventory position")
        for e in new_events:
            if e["type"] == "promotion" and e["sku"] == sku:
                reasons.append(f"new promotion {e['id']} (x{e['demand_multiplier']} days {e['start_day']}-{e['end_day']})")
            if e["type"] == "supplier_disruption" and cover < 20:
                reasons.append(f"new disruption {e['id']} at {e['supplier']} ({e['kind']}, days {e['start_day']}-{e['end_day']})")
        if reasons:
            flags.append({"sku": sku, "days_of_cover": round(cover, 1), "reasons": reasons})
    ctx.seen_events.update(e["id"] for e in new_events)
    return flags


# ---------------------------------------------------------------------- graph
def build_graph(ctx: AgentContext, checkpointer=None):
    def monitor(state: DayState) -> DayState:
        return {"day": ctx.sim.day, "flagged": monitor_flags(ctx), "proposals": [], "transcript": []}

    def route_after_monitor(state: DayState) -> str:
        return "review" if state["flagged"] else END

    def review(state: DayState) -> DayState:
        sim, tb = ctx.sim, ctx.toolbox
        tb.reset_session()
        ctx.stats["sessions"] += 1
        chat = ctx.llm.start_chat(SYSTEM_PROMPT + ctx.memory.render(), TOOL_SCHEMAS)
        skus = [f["sku"] for f in state["flagged"]]
        context = {
            "flagged": state["flagged"],
            "briefing": tb.get_sku_briefing(skus)["skus"],
            "quotes_for_14_days_of_demand": {
                s: [{k: q[k] for k in ("supplier_id", "status", "unit_price", "promised_lead_days", "moq", "note")}
                    for q in tb.get_supplier_quotes(s, max(1, int(14 * sim.sc.sku(s).base_demand)))["quotes"]]
                for s in skus},
            "budget": {k: v for k, v in tb.get_upcoming_events().items() if k != "events"},
        }
        msg = (f"Today is day {sim.day} (weekday {sim.day % 7}, 0=Mon). Review context:\n"
               + json.dumps(context, separators=(",", ":")) + "\nDecide and act now.")
        transcript: list[dict] = []
        resp = chat.send_user(msg)
        for _ in range(sim.cfg.max_agent_steps):
            if not resp.tool_calls:
                break
            results = []
            for call in resp.tool_calls:
                out = tb.call(call.name, call.args)
                ctx.stats["tool_calls"] += 1
                if "error" in out:
                    ctx.stats["tool_errors"] += 1
                if call.name == "propose_purchase_order":
                    ctx.stats["proposals"] += 1
                    ctx.stats["rejections"] += out.get("status") == "rejected"
                transcript.append({"tool": call.name, "args": call.args, "result": out})
                results.append((call, out))
            # Stop early when the turn only contained proposals and all of them went through:
            # nothing left for the model to react to, so don't spend another call on a summary.
            if all(c.name == "propose_purchase_order" for c in resp.tool_calls) and \
                    all(o.get("status") in ("accepted", "pending_human_approval", "skipped") for _, o in results):
                break
            resp = chat.send_tool_results(results)
        else:
            if resp.tool_calls:
                ctx.stats["max_steps_hit"] += 1
        proposed = {p["sku"] for p in tb.proposals}
        for f in state["flagged"]:  # reviewed but no order -> don't nag the agent again tomorrow
            if f["sku"] not in proposed:
                ctx.snoozed_until[f["sku"]] = sim.day + sim.cfg.snooze_days
        summary = resp.text or "\n".join(f"{p['sku']}: {p['qty']} from {p['supplier_id']} - {p['rationale']}"
                                          for p in tb.proposals)
        return {"proposals": list(tb.proposals), "transcript": transcript, "summary": summary}

    def approval(state: DayState) -> DayState:
        approved, denied, need_human = [], [], []
        for p in state.get("proposals", []):
            if not p["needs_approval"]:
                approved.append(p)
            elif ctx.approval_mode == "auto":
                ok, note = auto_approver(p, ctx.sim)
                ctx.stats["approval_requests"] += 1
                (approved if ok else denied).append({**p, "approval_note": note})
            else:
                need_human.append(p)
        if need_human:
            ctx.stats["approval_requests"] += len(need_human)
            decisions = interrupt({"type": "purchase_order_approval", "day": ctx.sim.day, "orders": need_human})
            for p in need_human:  # decisions: {proposal_id: True/False}
                ok = bool(decisions.get(p["proposal_id"], False))
                (approved if ok else denied).append({**p, "approval_note": "human " + ("approved" if ok else "rejected")})
        ctx.stats["approvals_denied"] += len(denied)
        return {"approved": approved, "denied": denied}

    def execute(state: DayState) -> DayState:
        placed = []
        for p in state.get("approved", []):
            try:
                po = ctx.sim.place_order(p["sku"], p["supplier_id"], p["qty"], rationale=p["rationale"])
                placed.append(po.public())
            except OrderError as e:
                placed.append({"sku": p["sku"], "error": str(e)})
        ctx.decision_log.append({"day": ctx.sim.day, "flagged": state.get("flagged", []),
                                 "placed": placed, "denied": state.get("denied", []),
                                 "summary": state.get("summary", ""), "transcript": state.get("transcript", [])})
        return {"placed": placed}

    g = StateGraph(DayState)
    g.add_node("monitor", monitor)
    g.add_node("review", review)
    g.add_node("approval", approval)
    g.add_node("execute", execute)
    g.add_edge(START, "monitor")
    g.add_conditional_edges("monitor", route_after_monitor, ["review", END])
    g.add_edge("review", "approval")
    g.add_edge("approval", "execute")
    g.add_edge("execute", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


# ---------------------------------------------------------------------- reflection
def reflect(ctx: AgentContext, window: int) -> list[str]:
    sim = ctx.sim
    lo = sim.day - window
    stats = {}
    for sku in sim.sku_ids:
        recs = [r for r in sim.records if r.sku == sku and r.day >= lo]
        pos = [o for o in sim.orders if o.sku == sku and o.day_placed >= lo]
        stats[sku] = {"lost_units": sum(r.lost for r in recs), "stockout_days": sum(r.lost > 0 for r in recs),
                      "avg_on_hand": round(sum(r.on_hand_end for r in recs) / max(len(recs), 1), 1),
                      "orders": [(o.supplier, o.qty, o.day_placed, o.promised_day, o.arrival_day) for o in pos]}
    prompt = (f"Window: days {lo}-{sim.day - 1}. Current lessons: {ctx.memory.lessons}\n"
              f"Per-SKU stats (orders = supplier, qty, day placed, promised day, actual arrival):\n"
              f"{json.dumps(stats)}\nEvents: {json.dumps(sim.announced_events())}")
    out = ctx.llm.generate_json(REFLECT_PROMPT, prompt)
    lessons = out.get("lessons", []) if isinstance(out, dict) else []
    ctx.memory.update(sim.day, lessons)
    return ctx.memory.lessons
