"""Run one 90-day episode with a baseline policy or the agent, on identical demand (same seed)."""
from __future__ import annotations

import time
from typing import Callable

from .agent import AgentContext, build_graph, reflect
from .baselines import SQCheapestPolicy, SQPolicy
from .config import SimConfig
from .llm import LLM
from .metrics import episode_kpis
from .scenario import make_scenario
from .simulator import WarehouseSim

BASELINES = {"sq": SQPolicy, "sq_cheapest": SQCheapestPolicy}


def run_baseline(cfg: SimConfig, name: str) -> dict:
    sim = WarehouseSim(make_scenario(cfg))
    policy = BASELINES[name]()
    while not sim.done:
        sim.receive()
        policy.decide(sim)
        sim.end_day()
    return {"policy": name, "seed": cfg.seed, "kpis": episode_kpis(sim)}


def run_agent(cfg: SimConfig, llm: LLM, use_reflection: bool = True,
              log: Callable[[str], None] = print) -> dict:
    sim = WarehouseSim(make_scenario(cfg))
    ctx = AgentContext(sim=sim, llm=llm, approval_mode="auto")
    graph = build_graph(ctx)
    t0 = time.time()
    while not sim.done:
        sim.receive()
        graph.invoke({}, {"configurable": {"thread_id": f"seed{cfg.seed}-day{sim.day}"}})
        if ctx.decision_log and ctx.decision_log[-1]["day"] == sim.day:
            d = ctx.decision_log[-1]
            log(f"day {sim.day:3d}: flagged {[f['sku'] for f in d['flagged']]} -> "
                f"placed {[(p.get('sku'), p.get('supplier'), p.get('qty')) for p in d['placed']]}")
        sim.end_day()
        if use_reflection and sim.day % cfg.reflect_every_days == 0 and not sim.done:
            lessons = reflect(ctx, cfg.reflect_every_days)
            log(f"day {sim.day:3d}: reflection -> {lessons}")
    return {
        "policy": "agent" if use_reflection else "agent_no_reflection",
        "seed": cfg.seed,
        "kpis": episode_kpis(sim),
        "agent_stats": ctx.stats,
        "llm_usage": llm.usage.as_dict(),
        "wall_time_s": round(time.time() - t0, 1),
        "lessons_history": ctx.memory.history,
        "decision_log": ctx.decision_log,
    }
