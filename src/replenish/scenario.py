"""Seeded scenario generator: SKUs, suppliers, demand, promotions and supplier disruptions.

All randomness is drawn up-front (demand table + lead-time delay table) so that every policy
faces *exactly the same* world for a given seed ("common random numbers"). That makes the
baseline-vs-agent comparison fair and low-variance.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import SimConfig

SKU_NAMES = [
    "Stretch Wrap Roll", "Shipping Carton M", "Barcode Label Pack", "Scanner Battery",
    "Safety Gloves (pair)", "Packing Tape", "Bubble Mailer", "Thermal Paper Roll",
    "Strapping Band", "Corner Protector", "Pallet Tag", "Void Fill Bag",
]
WEEKLY_PROFILE = np.array([1.10, 1.05, 1.00, 1.00, 1.15, 0.85, 0.65])  # Mon..Sun


@dataclass
class SKU:
    id: str
    name: str
    unit_cost: float
    price: float
    base_demand: float  # mean units/day
    weekly: list[float]
    trend: float  # relative change per day

    def expected_demand(self, day: int, promo_mult: float = 1.0) -> float:
        return self.base_demand * self.weekly[day % 7] * (1 + self.trend * day) * promo_mult


@dataclass
class Supplier:
    id: str
    name: str
    price_mult: float
    base_lead: int  # promised lead time (days)
    reliability: float  # P(on time)
    moq_days: float  # minimum order qty, expressed as days of base demand (0 = none)
    bulk_days: float = 0.0  # order >= this many days of demand gets bulk discount
    bulk_discount: float = 0.0


@dataclass
class Promotion:
    id: str
    sku: str
    start: int
    end: int  # inclusive
    multiplier: float
    announce_day: int


@dataclass
class Disruption:
    id: str
    supplier: str
    start: int
    end: int  # inclusive
    kind: str  # "unavailable" | "delay"
    extra_lead: int
    announce_day: int


@dataclass
class Scenario:
    cfg: SimConfig
    skus: list[SKU]
    suppliers: list[Supplier]
    promotions: list[Promotion]
    disruptions: list[Disruption]
    demand: np.ndarray  # shape (history_days + horizon, n_skus); row 0 = day -history_days
    delay: np.ndarray  # shape (horizon, n_skus, n_suppliers): extra days if the order is late
    sku_index: dict[str, int] = field(default_factory=dict)
    sup_index: dict[str, int] = field(default_factory=dict)

    def sku(self, sku_id: str) -> SKU:
        return self.skus[self.sku_index[sku_id]]

    def supplier(self, sup_id: str) -> Supplier:
        return self.suppliers[self.sup_index[sup_id]]

    def demand_on(self, day: int, sku_id: str) -> int:
        return int(self.demand[day + self.cfg.history_days, self.sku_index[sku_id]])

    def promo_multiplier(self, sku_id: str, day: int) -> float:
        m = 1.0
        for p in self.promotions:
            if p.sku == sku_id and p.start <= day <= p.end:
                m *= p.multiplier
        return m

    def active_disruption(self, sup_id: str, day: int) -> Disruption | None:
        for d in self.disruptions:
            if d.supplier == sup_id and d.start <= day <= d.end:
                return d
        return None


def default_suppliers() -> list[Supplier]:
    return [
        Supplier("S1", "QuickShip Traders", price_mult=1.12, base_lead=2, reliability=0.95, moq_days=0),
        Supplier("S2", "Standard Supply Co", price_mult=1.00, base_lead=5, reliability=0.90, moq_days=0),
        Supplier("S3", "BulkValue Wholesale", price_mult=0.88, base_lead=9, reliability=0.85,
                 moq_days=7, bulk_days=21, bulk_discount=0.05),
    ]


def make_scenario(cfg: SimConfig) -> Scenario:
    rng = np.random.default_rng(cfg.seed)
    H, W = cfg.horizon_days, cfg.history_days

    skus: list[SKU] = []
    names = rng.permutation(SKU_NAMES)[: cfg.n_skus]
    for i, name in enumerate(names):
        unit_cost = float(np.round(rng.uniform(3, 60), 2))
        base = float(np.round(rng.uniform(15, 90) * (20 / (unit_cost + 20)) + 5, 1))
        weekly = (WEEKLY_PROFILE * rng.uniform(0.95, 1.05, 7)).round(3).tolist()
        trend = float(np.round(rng.uniform(-0.002, 0.004), 4))
        skus.append(SKU(f"SKU{i + 1:02d}", str(name), unit_cost,
                        round(unit_cost * (1 + cfg.margin), 2), base, weekly, trend))

    suppliers = default_suppliers()

    promotions: list[Promotion] = []
    for k in range(cfg.n_promotions):
        sku = skus[int(rng.integers(len(skus)))]
        start = int(rng.integers(12, max(13, H - 12)))
        dur = int(rng.integers(5, 10))
        promotions.append(Promotion(
            f"PROMO{k + 1}", sku.id, start, min(H - 1, start + dur - 1),
            float(np.round(rng.uniform(2.0, 3.0), 2)),
            announce_day=max(0, start - int(rng.integers(10, 15)))))

    disruptions: list[Disruption] = []
    # the first disruption always hits the "standard" supplier the classical policy relies on
    sup_choices = ["S2"] + [str(rng.choice(["S1", "S2"])) for _ in range(cfg.n_disruptions - 1)]
    for k, sup in enumerate(sup_choices):
        start = int(rng.integers(15, max(16, H - 15)))
        dur = int(rng.integers(8, 15))
        kind = "unavailable" if rng.random() < 0.5 else "delay"
        disruptions.append(Disruption(
            f"DISRUPT{k + 1}", sup, start, min(H - 1, start + dur - 1), kind,
            extra_lead=0 if kind == "unavailable" else int(rng.integers(5, 9)),
            announce_day=max(0, start - int(rng.integers(4, 8)))))

    # demand table (history + horizon), Poisson around the expected demand incl. promotions
    scen = Scenario(cfg, skus, suppliers, promotions, disruptions,
                    demand=np.zeros((W + H, len(skus)), dtype=int),
                    delay=np.zeros((H, len(skus), len(suppliers)), dtype=int))
    scen.sku_index = {s.id: i for i, s in enumerate(skus)}
    scen.sup_index = {s.id: i for i, s in enumerate(suppliers)}

    drng = np.random.default_rng(cfg.seed + 10_000)
    for row in range(W + H):
        day = row - W
        for j, s in enumerate(skus):
            lam = s.expected_demand(day, scen.promo_multiplier(s.id, day) if day >= 0 else 1.0)
            scen.demand[row, j] = drng.poisson(max(lam, 0.1))

    lrng = np.random.default_rng(cfg.seed + 20_000)
    for k, sup in enumerate(suppliers):
        late = lrng.random((H, len(skus))) > sup.reliability
        scen.delay[:, :, k] = np.where(late, lrng.integers(1, 5, (H, len(skus))), 0)
    return scen
