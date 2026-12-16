"""Deterministic guardrails that sit between the LLM and the real world.

The LLM can only *propose* a purchase order. Code - not the model - decides whether the
proposal is allowed, rejected (with reasons the agent can read and fix), or must wait for a
human approver.
"""
from __future__ import annotations

from pydantic import BaseModel

from .forecasting import forecast
from .simulator import WarehouseSim


class GuardrailResult(BaseModel):
    allowed: bool
    needs_approval: bool = False
    reasons: list[str] = []
    order_value: float = 0.0
    cover_days_after: float | None = None


def weekly_budget(sim: WarehouseSim) -> float:
    base = sum(s.base_demand * s.unit_cost for s in sim.sc.skus) * 7
    return round(sim.cfg.budget_factor * base, 2)


def check_purchase_order(sim: WarehouseSim, sku_id: str, sup_id: str, qty: int,
                         pending_value: float = 0.0) -> GuardrailResult:
    reasons: list[str] = []
    if sku_id not in sim.sc.sku_index:
        return GuardrailResult(allowed=False, reasons=[f"unknown sku '{sku_id}'"])
    if sup_id not in sim.sc.sup_index:
        return GuardrailResult(allowed=False, reasons=[f"unknown supplier '{sup_id}'"])
    if not isinstance(qty, int) or qty <= 0:
        return GuardrailResult(allowed=False, reasons=["quantity must be a positive integer"])

    q = sim.quote(sku_id, sup_id, qty)
    value = q["total_price"]
    if q["status"] == "unavailable":
        reasons.append(f"supplier {sup_id} is unavailable: {q['note']}")
    if qty < q["moq"]:
        reasons.append(f"quantity {qty} is below the MOQ of {q['moq']} for {sup_id}")

    fc = forecast(sim.demand_history(sku_id), sim.day, 28)
    daily = max(fc["avg_daily"], 0.1)
    cover_after = (sim.inventory_position(sku_id) + qty) / daily
    # allow extra headroom when an announced promotion for this SKU is coming
    promo_extra = sum((e["end_day"] - max(e["start_day"], sim.day) + 1) * (e["demand_multiplier"] - 1)
                      for e in sim.announced_events() if e["type"] == "promotion" and e["sku"] == sku_id)
    limit = sim.cfg.max_cover_days + promo_extra
    if cover_after > limit:
        reasons.append(f"order would raise cover to {cover_after:.0f} days (limit {limit:.0f}); reduce quantity")

    budget = weekly_budget(sim)
    spent = sim.spend_last_days(7) + pending_value
    if spent + value > budget:
        reasons.append(f"7-day spend {spent + value:,.0f} would exceed budget {budget:,.0f}")

    return GuardrailResult(
        allowed=not reasons,
        needs_approval=not reasons and value > sim.cfg.approval_threshold,
        reasons=reasons, order_value=round(value, 2), cover_days_after=round(cover_after, 1),
    )


def auto_approver(proposal: dict, sim: WarehouseSim) -> tuple[bool, str]:
    """Stand-in for the human approver during batch evaluation (documented, deterministic).

    A cautious manager: approves if the order keeps cover <= 30 days, or if a promotion/
    disruption is cited in the rationale (they read the justification). Otherwise rejects.
    """
    cover = proposal.get("cover_days_after") or 0
    text = proposal.get("rationale", "").lower()
    if cover <= 30 or any(k in text for k in ("promo", "disrupt", "unavailable", "delay")):
        return True, "approved (auto-approver policy)"
    return False, f"rejected: cover {cover:.0f} days is too high without an event justification"
