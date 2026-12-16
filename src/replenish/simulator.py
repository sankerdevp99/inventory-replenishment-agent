"""Discrete-time (daily) warehouse inventory simulator with lost sales.

Daily sequence
    1. receive()      purchase orders whose arrival day == today are added to stock
    2. <policy acts>  baseline rule or agent places purchase orders via place_order()
    3. end_day()      demand is realised, sales = min(stock, demand), the rest is lost;
                      holding and stockout costs are charged; the clock advances
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .config import SimConfig
from .scenario import Scenario


@dataclass
class PurchaseOrder:
    po_id: str
    sku: str
    supplier: str
    qty: int
    unit_price: float
    day_placed: int
    promised_day: int
    arrival_day: int  # actual (hidden from the policy until it happens)
    rationale: str = ""
    status: str = "open"  # open | received

    def public(self) -> dict:
        d = asdict(self)
        d.pop("arrival_day")  # the policy only knows the promised date
        return d


class OrderError(ValueError):
    pass


@dataclass
class DayRecord:
    day: int
    sku: str
    demand: int
    sold: int
    lost: int
    on_hand_end: int


class WarehouseSim:
    def __init__(self, scenario: Scenario):
        self.sc = scenario
        self.cfg: SimConfig = scenario.cfg
        self.day = 0
        self.on_hand: dict[str, int] = {
            s.id: int(round(s.base_demand * self.cfg.initial_cover_days)) for s in scenario.skus
        }
        self.orders: list[PurchaseOrder] = []
        self.records: list[DayRecord] = []
        self.spend_by_day: dict[int, float] = {}
        self.costs = {"purchase": 0.0, "ordering": 0.0, "holding": 0.0, "stockout": 0.0}
        self._po_counter = 0

    # ------------------------------------------------------------------ queries
    @property
    def sku_ids(self) -> list[str]:
        return [s.id for s in self.sc.skus]

    def demand_history(self, sku_id: str) -> list[int]:
        """Observed demand for days [-history_days, today-1]."""
        j = self.sc.sku_index[sku_id]
        return self.sc.demand[: self.cfg.history_days + self.day, j].tolist()

    def open_orders(self, sku_id: str | None = None) -> list[PurchaseOrder]:
        return [o for o in self.orders if o.status == "open" and (sku_id is None or o.sku == sku_id)]

    def inventory_position(self, sku_id: str) -> int:
        return self.on_hand[sku_id] + sum(o.qty for o in self.open_orders(sku_id))

    def spend_last_days(self, n: int) -> float:
        return sum(v for d, v in self.spend_by_day.items() if self.day - n < d <= self.day)

    def announced_events(self) -> list[dict]:
        out = []
        for p in self.sc.promotions:
            if p.announce_day <= self.day <= p.end:
                out.append({"id": p.id, "type": "promotion", "sku": p.sku, "start_day": p.start,
                            "end_day": p.end, "demand_multiplier": p.multiplier})
        for d in self.sc.disruptions:
            if d.announce_day <= self.day <= d.end:
                out.append({"id": d.id, "type": "supplier_disruption", "supplier": d.supplier,
                            "start_day": d.start, "end_day": d.end, "kind": d.kind,
                            "extra_lead_days": d.extra_lead})
        return out

    def quote(self, sku_id: str, sup_id: str, qty: int) -> dict:
        """What a supplier's quoting API would answer today (only *announced* disruptions are visible)."""
        sku, sup = self.sc.sku(sku_id), self.sc.supplier(sup_id)
        moq = int(round(sup.moq_days * sku.base_demand))
        price = sku.unit_cost * sup.price_mult
        if sup.bulk_days and qty >= sup.bulk_days * sku.base_demand:
            price *= 1 - sup.bulk_discount
        lead, status, note = sup.base_lead, "available", ""
        dis = self.sc.active_disruption(sup_id, self.day)
        if dis and dis.announce_day <= self.day:
            if dis.kind == "unavailable":
                status, note = "unavailable", f"not accepting orders until day {dis.end + 1}"
            else:
                lead += dis.extra_lead
                status, note = "delayed", f"+{dis.extra_lead} days lead time until day {dis.end}"
        return {"supplier_id": sup_id, "supplier_name": sup.name, "status": status,
                "unit_price": round(price, 2), "total_price": round(price * qty, 2),
                "promised_lead_days": lead, "promised_arrival_day": self.day + lead,
                "moq": moq, "on_time_rate": sup.reliability, "note": note}

    # ------------------------------------------------------------------ actions
    def receive(self) -> list[PurchaseOrder]:
        arrived = [o for o in self.open_orders() if o.arrival_day <= self.day]
        for o in arrived:
            self.on_hand[o.sku] += o.qty
            o.status = "received"
        return arrived

    def place_order(self, sku_id: str, sup_id: str, qty: int, rationale: str = "") -> PurchaseOrder:
        qty = int(qty)
        if qty <= 0:
            raise OrderError("quantity must be positive")
        q = self.quote(sku_id, sup_id, qty)
        dis = self.sc.active_disruption(sup_id, self.day)
        if dis and dis.kind == "unavailable":
            raise OrderError(f"{sup_id} is not accepting orders (disruption {dis.id})")
        if qty < q["moq"]:
            raise OrderError(f"quantity {qty} below MOQ {q['moq']} for {sup_id}")
        sup = self.sc.supplier(sup_id)
        lead = sup.base_lead + (dis.extra_lead if dis and dis.kind == "delay" else 0)
        delay = int(self.sc.delay[self.day, self.sc.sku_index[sku_id], self.sc.sup_index[sup_id]])
        self._po_counter += 1
        po = PurchaseOrder(f"PO{self._po_counter:04d}", sku_id, sup_id, qty, q["unit_price"], self.day,
                           promised_day=self.day + lead, arrival_day=self.day + lead + delay,
                           rationale=rationale)
        self.orders.append(po)
        value = po.unit_price * qty
        self.costs["purchase"] += value
        self.costs["ordering"] += self.cfg.order_fixed_cost
        self.spend_by_day[self.day] = self.spend_by_day.get(self.day, 0.0) + value
        return po

    def end_day(self) -> list[DayRecord]:
        recs = []
        for s in self.sc.skus:
            dem = self.sc.demand_on(self.day, s.id)
            sold = min(dem, self.on_hand[s.id])
            lost = dem - sold
            self.on_hand[s.id] -= sold
            self.costs["holding"] += self.on_hand[s.id] * s.unit_cost * self.cfg.holding_rate_daily
            self.costs["stockout"] += lost * ((s.price - s.unit_cost) + self.cfg.goodwill_frac * s.price)
            recs.append(DayRecord(self.day, s.id, dem, sold, lost, self.on_hand[s.id]))
        self.records.extend(recs)
        self.day += 1
        return recs

    @property
    def done(self) -> bool:
        return self.day >= self.cfg.horizon_days
