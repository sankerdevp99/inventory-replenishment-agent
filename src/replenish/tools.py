"""Tools the LLM can call. Each tool = a JSON schema (what the model sees) + a Python function.

Design rules
* Tools return compact JSON with only decision-relevant fields (saves tokens, fewer mistakes).
* Arithmetic lives in tools (forecast, order-quantity calculator) - the LLM decides *strategy*.
* Side effects are two-phase: `propose_purchase_order` only stages a proposal after guardrails;
  the LangGraph `execute` node places it after (human) approval.
"""
from __future__ import annotations

import math
from typing import Any, Callable

from .forecasting import forecast
from .guardrails import check_purchase_order, weekly_budget
from .simulator import WarehouseSim

Z = {0.90: 1.28, 0.95: 1.65, 0.97: 1.88, 0.98: 2.05, 0.99: 2.33}


def _z(service_level: float) -> float:
    return Z[min(Z, key=lambda k: abs(k - service_level))]


class ToolBox:
    def __init__(self, sim: WarehouseSim):
        self.sim = sim
        self.proposals: list[dict] = []

    def reset_session(self) -> None:
        self.proposals = []

    # ------------------------------------------------------------------ tools
    def get_sku_briefing(self, sku_ids: list[str]) -> dict:
        out = {}
        for sku_id in sku_ids:
            if sku_id not in self.sim.sc.sku_index:
                out[sku_id] = {"error": "unknown sku"}
                continue
            sku = self.sim.sc.sku(sku_id)
            fc = forecast(self.sim.demand_history(sku_id), self.sim.day, 14)
            ip = self.sim.inventory_position(sku_id)
            recent = [r for r in self.sim.records if r.sku == sku_id and r.day >= self.sim.day - 7]
            out[sku_id] = {
                "name": sku.name, "unit_cost": sku.unit_cost,
                "on_hand": self.sim.on_hand[sku_id],
                "inventory_position": ip,
                "open_orders": [{k: o.public()[k] for k in ("po_id", "supplier", "qty", "promised_day")}
                                for o in self.sim.open_orders(sku_id)],
                "forecast_avg_daily_next14": fc["avg_daily"],
                "forecast_daily_std": fc["daily_std"],
                "days_of_cover": round(ip / max(fc["avg_daily"], 0.1), 1),
                "lost_units_last7": sum(r.lost for r in recent),
                "events": [e for e in self.sim.announced_events()
                           if e.get("sku") == sku_id or e["type"] == "supplier_disruption"],
            }
        return {"today": self.sim.day, "skus": out}

    def get_supplier_quotes(self, sku_id: str, qty: int) -> dict:
        if sku_id not in self.sim.sc.sku_index:
            return {"error": f"unknown sku '{sku_id}'"}
        qty = max(int(qty), 1)
        return {"sku": sku_id, "qty": qty,
                "quotes": [self.sim.quote(sku_id, s.id, qty) for s in self.sim.sc.suppliers]}

    def get_upcoming_events(self) -> dict:
        return {"today": self.sim.day, "events": self.sim.announced_events(),
                "weekly_budget": weekly_budget(self.sim),
                "spent_last_7_days": round(self.sim.spend_last_days(7), 2)}

    def calculate_order_quantity(self, sku_id: str, supplier_id: str, target_cover_days: float,
                                 extra_expected_units: float = 0.0, service_level: float = 0.95) -> dict:
        if sku_id not in self.sim.sc.sku_index or supplier_id not in self.sim.sc.sup_index:
            return {"error": "unknown sku or supplier"}
        q = self.sim.quote(sku_id, supplier_id, 1)
        lead = q["promised_lead_days"]
        horizon = int(math.ceil(lead + max(target_cover_days, 0)))
        fc = forecast(self.sim.demand_history(sku_id), self.sim.day, max(horizon, 1))
        safety = _z(service_level) * fc["daily_std"] * math.sqrt(max(lead, 1))
        need = fc["total_mean"] + extra_expected_units + safety
        ip = self.sim.inventory_position(sku_id)
        qty = max(0, int(math.ceil(need - ip)))
        if 0 < qty < q["moq"]:
            qty = q["moq"]
        return {"sku": sku_id, "supplier_id": supplier_id, "lead_days": lead,
                "demand_over_lead_plus_cover": round(fc["total_mean"], 1),
                "extra_expected_units": extra_expected_units, "safety_stock": round(safety, 1),
                "inventory_position": ip, "recommended_qty": qty, "moq": q["moq"],
                "est_value": round(qty * self.sim.quote(sku_id, supplier_id, max(qty, 1))["unit_price"], 2)}

    def propose_purchase_order(self, sku_id: str, supplier_id: str, rationale: str, qty: int | None = None,
                               target_cover_days: float | None = None, extra_expected_units: float = 0.0,
                               service_level: float = 0.95) -> dict:
        """Give either an explicit qty, or target_cover_days (+ promo uplift) and let the calculator size it."""
        calc = None
        if qty is None:
            if target_cover_days is None:
                return {"status": "rejected", "reasons": ["give qty or target_cover_days"]}
            calc = self.calculate_order_quantity(sku_id, supplier_id, target_cover_days,
                                                 extra_expected_units, service_level)
            if "error" in calc:
                return {"status": "rejected", "reasons": [calc["error"]]}
            qty = calc["recommended_qty"]
            if qty <= 0:
                return {"status": "skipped", "reason": "inventory position already covers the target",
                        "calculation": calc}
        try:
            qty = int(qty)
        except (TypeError, ValueError):
            return {"status": "rejected", "reasons": ["qty must be an integer"]}
        pending = sum(p["order_value"] for p in self.proposals)
        g = check_purchase_order(self.sim, sku_id, supplier_id, qty, pending_value=pending)
        if not g.allowed:
            return {"status": "rejected", "qty": qty, "reasons": g.reasons,
                    "hint": "fix the issue (e.g. smaller target_cover_days or another supplier) and propose again, or skip"}
        prop = {"proposal_id": f"P{self.sim.day:03d}-{len(self.proposals) + 1}", "sku": sku_id,
                "supplier_id": supplier_id, "qty": qty, "rationale": str(rationale)[:400],
                "order_value": g.order_value, "cover_days_after": g.cover_days_after,
                "needs_approval": g.needs_approval}
        self.proposals.append(prop)
        return {"status": "pending_human_approval" if g.needs_approval else "accepted", "proposal": prop}

    # ------------------------------------------------------------------ registry
    def registry(self) -> dict[str, Callable[..., Any]]:
        return {
            "get_sku_briefing": self.get_sku_briefing,
            "get_supplier_quotes": self.get_supplier_quotes,
            "get_upcoming_events": self.get_upcoming_events,
            "calculate_order_quantity": self.calculate_order_quantity,
            "propose_purchase_order": self.propose_purchase_order,
        }

    def call(self, name: str, args: dict) -> dict:
        fn = self.registry().get(name)
        if fn is None:
            return {"error": f"unknown tool '{name}'"}
        try:
            return fn(**args)
        except TypeError as e:  # wrong/missing arguments -> tell the model, let it retry
            return {"error": f"bad arguments for {name}: {e}"}


TOOL_SCHEMAS: list[dict] = [
    {
        "name": "get_sku_briefing",
        "description": "Stock status for SKUs: on hand, inventory position (on hand + on order), open purchase "
                       "orders, 14-day demand forecast, days of cover, recent lost sales and announced events.",
        "parameters": {"type": "object", "properties": {
            "sku_ids": {"type": "array", "items": {"type": "string"}, "description": "e.g. [\"SKU01\"]"}},
            "required": ["sku_ids"]},
    },
    {
        "name": "get_supplier_quotes",
        "description": "Live quotes from all suppliers for one SKU and quantity: unit price (incl. bulk discount), "
                       "promised lead time, MOQ, availability and on-time rate.",
        "parameters": {"type": "object", "properties": {
            "sku_id": {"type": "string"}, "qty": {"type": "integer"}}, "required": ["sku_id", "qty"]},
    },
    {
        "name": "get_upcoming_events",
        "description": "All announced promotions and supplier disruptions, plus weekly budget and recent spend.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "calculate_order_quantity",
        "description": "Calculator: quantity needed so that inventory covers lead time + target_cover_days of "
                       "forecast demand, plus extra_expected_units (use for promotions), plus safety stock.",
        "parameters": {"type": "object", "properties": {
            "sku_id": {"type": "string"}, "supplier_id": {"type": "string"},
            "target_cover_days": {"type": "number", "description": "days of demand to cover after arrival"},
            "extra_expected_units": {"type": "number", "description": "additional units expected, e.g. promotion uplift"},
            "service_level": {"type": "number", "description": "0.90-0.99, default 0.95"}},
            "required": ["sku_id", "supplier_id", "target_cover_days"]},
    },
    {
        "name": "propose_purchase_order",
        "description": "Propose a purchase order. Either give `qty`, or give `target_cover_days` (+ `extra_expected_units` "
                       "for promotions) and the calculator sizes it (lead-time demand + cover + safety stock - inventory "
                       "position). Guardrails check it: accepted, rejected with reasons, skipped (not needed), or queued "
                       "for human approval (high value). Always give a short rationale.",
        "parameters": {"type": "object", "properties": {
            "sku_id": {"type": "string"}, "supplier_id": {"type": "string"},
            "rationale": {"type": "string"},
            "qty": {"type": "integer", "description": "explicit quantity (optional)"},
            "target_cover_days": {"type": "number", "description": "days of demand to cover after arrival"},
            "extra_expected_units": {"type": "number", "description": "promotion uplift units within the window"},
            "service_level": {"type": "number", "description": "0.90-0.99, default 0.95"}},
            "required": ["sku_id", "supplier_id", "rationale"]},
    },
]
