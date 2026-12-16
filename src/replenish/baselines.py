"""Classical (s, Q) reorder-point baselines.

s = expected demand over lead time + z * sigma * sqrt(lead time)      (reorder point)
Q = EOQ = sqrt(2 * D * K / h)                                         (order quantity)

When inventory position (on hand + on order) drops below s, order enough multiples of Q to get
back above s. These rules ignore announced promotions and disruptions - exactly the
information an agent can reason about.
"""
from __future__ import annotations

import math

from .forecasting import forecast
from .simulator import OrderError, WarehouseSim


class SQPolicy:
    name = "sq"

    def __init__(self, supplier_id: str = "S2", z: float = 1.65, fallback=("S1", "S3")):
        self.supplier_id = supplier_id
        self.z = z
        self.fallback = fallback

    def suppliers_in_order(self, sim: WarehouseSim, sku_id: str) -> list[str]:
        return [self.supplier_id, *self.fallback]

    def decide(self, sim: WarehouseSim) -> list:
        placed = []
        for sku_id in sim.sku_ids:
            sku = sim.sc.sku(sku_id)
            for sup_id in self.suppliers_in_order(sim, sku_id):
                sup = sim.sc.supplier(sup_id)
                lead = sup.base_lead + 1  # +1 day allowance for review period
                fc = forecast(sim.demand_history(sku_id), sim.day, lead)
                mu = fc["avg_daily"]
                s = fc["total_mean"] + self.z * fc["daily_std"] * math.sqrt(lead)
                h = sku.unit_cost * sim.cfg.holding_rate_daily
                eoq = math.sqrt(2 * max(mu, 0.1) * sim.cfg.order_fixed_cost / h)
                moq = int(round(sup.moq_days * sku.base_demand))
                q = max(int(round(eoq)), moq, 1)
                ip = sim.inventory_position(sku_id)
                if ip >= s:
                    break  # no order needed
                n = math.ceil((s - ip) / q)
                try:
                    placed.append(sim.place_order(sku_id, sup_id, n * q, rationale=f"(s,Q): IP {ip} < s {s:.0f}"))
                    break
                except OrderError:
                    continue  # supplier unavailable -> try the fallback supplier
        return placed


class SQCheapestPolicy(SQPolicy):
    """Same rule, but sources from the cheapest supplier that is currently available."""
    name = "sq_cheapest"

    def suppliers_in_order(self, sim: WarehouseSim, sku_id: str) -> list[str]:
        quotes = [sim.quote(sku_id, s.id, 1) for s in sim.sc.suppliers]
        ok = [q for q in quotes if q["status"] != "unavailable"]
        return [q["supplier_id"] for q in sorted(ok, key=lambda q: q["unit_price"])]
