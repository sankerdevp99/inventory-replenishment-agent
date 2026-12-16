"""Evaluation harness: run policies x seeds, save every run as JSON (resumable), write a summary.

    python -m replenish.evaluate --seeds 0 1 2 --policies sq sq_cheapest agent

Runs already saved in results/runs/ are skipped, so a free-tier rate-limit stop can be resumed.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

from .config import SimConfig
from .runner import BASELINES, run_agent, run_baseline

METRICS = [("fill_rate", "Fill rate", "{:.1%}"), ("stockout_rate", "Stockout rate (lost/demand)", "{:.2%}"),
           ("stockout_sku_days_pct", "SKU-days with stockout (%)", "{:.2f}"),
           ("net_cost", "Net cost ($)", "{:,.0f}"), ("stockout_penalty", "Stockout penalty ($)", "{:,.0f}"),
           ("holding_cost", "Holding cost ($)", "{:,.0f}"), ("purchase_cost", "Purchase cost ($)", "{:,.0f}"),
           ("n_purchase_orders", "Purchase orders", "{:.0f}")]


def run_one(policy: str, seed: int, out_dir: Path, days: int) -> dict:
    path = out_dir / "runs" / f"{policy}_seed{seed}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    cfg = SimConfig(seed=seed, horizon_days=days)
    if policy in BASELINES:
        res = run_baseline(cfg, policy)
    else:
        from .llm import GeminiLLM
        res = run_agent(cfg, GeminiLLM(), use_reflection=(policy == "agent"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def summarize(results: dict[str, list[dict]], out_dir: Path) -> str:
    pols = list(results)
    lines = ["| Metric | " + " | ".join(pols) + " |", "|---" * (len(pols) + 1) + "|"]
    for key, label, fmt in METRICS:
        row = []
        for p in pols:
            vals = [r["kpis"][key] for r in results[p]]
            m = st.mean(vals)
            sd = st.stdev(vals) if len(vals) > 1 else 0.0
            row.append(fmt.format(m) + (f" ± {fmt.format(sd)}" if len(vals) > 1 else ""))
        lines.append(f"| {label} | " + " | ".join(row) + " |")

    def rel(p, base, key):
        a = st.mean(r["kpis"][key] for r in results[p])
        b = st.mean(r["kpis"][key] for r in results[base])
        return 100 * (b - a) / b if b else 0.0

    notes = []
    for p in pols:
        for base in ("sq", "sq_cheapest"):
            if p.startswith("agent") and base in results:
                notes.append(f"- **{p} vs {base}**: stockout rate {rel(p, base, 'stockout_rate'):+.1f}% reduction, "
                             f"net cost {rel(p, base, 'net_cost'):+.1f}% reduction")
        if p.startswith("agent"):
            u = [r["llm_usage"] for r in results[p]]
            s = [r["agent_stats"] for r in results[p]]
            notes.append(f"- **{p} LLM usage / episode**: {st.mean(x['calls'] for x in u):.0f} calls, "
                         f"{st.mean(x['input_tokens'] for x in u):,.0f} input + {st.mean(x['output_tokens'] for x in u):,.0f} output tokens, "
                         f"{st.mean(x['sessions'] for x in s):.0f} review sessions, "
                         f"{st.mean(x['rejections'] for x in s):.1f} guardrail rejections, "
                         f"{st.mean(x['approval_requests'] for x in s):.1f} approval requests")
    seeds = sorted({r["seed"] for v in results.values() for r in v})
    md = (f"# Evaluation results\n\nSeeds: {seeds} (mean ± std across seeds; identical demand per seed for every policy)\n\n"
          + "\n".join(lines) + "\n\n" + "\n".join(notes) + "\n")
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--policies", nargs="+", default=["sq", "sq_cheapest", "agent"])
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    out = Path(a.out)
    from .llm import DailyQuotaExceeded

    results: dict[str, list[dict]] = {}
    try:
        for p in a.policies:
            results[p] = [run_one(p, s, out, a.days) for s in a.seeds]
    except DailyQuotaExceeded as e:
        print(f"\nStopped: Gemini free-tier daily quota reached ({e}).\n"
              "Re-run the same command later: every saved response in results/llm_cache is replayed instantly, "
              "so the run continues exactly where it stopped.")
        sys.exit(2)
    print(summarize(results, out))


if __name__ == "__main__":
    main()
