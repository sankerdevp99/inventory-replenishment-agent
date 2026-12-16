"""Episode KPIs. Net cost subtracts the value of stock still held at the end, so a policy cannot
look cheap by under-buying or look 'safe' by hoarding."""
from __future__ import annotations

from .simulator import WarehouseSim


def episode_kpis(sim: WarehouseSim) -> dict:
    recs = sim.records
    demand = sum(r.demand for r in recs)
    sold = sum(r.sold for r in recs)
    lost = sum(r.lost for r in recs)
    sku_days = len(recs)
    stockout_days = sum(1 for r in recs if r.lost > 0)
    end_value = sum((sim.on_hand[s.id] + sum(o.qty for o in sim.open_orders(s.id))) * s.unit_cost
                    for s in sim.sc.skus)
    c = sim.costs
    gross = c["purchase"] + c["ordering"] + c["holding"] + c["stockout"]
    avg_inv_value = (sum(r.on_hand_end * sim.sc.sku(r.sku).unit_cost for r in recs) / max(sim.day, 1))
    return {
        "days": sim.day,
        "demand_units": demand,
        "fill_rate": round(sold / demand, 4) if demand else 1.0,
        "lost_units": lost,
        "stockout_rate": round(lost / demand, 4) if demand else 0.0,
        "stockout_sku_days_pct": round(100 * stockout_days / max(sku_days, 1), 2),
        "purchase_cost": round(c["purchase"], 2),
        "ordering_cost": round(c["ordering"], 2),
        "holding_cost": round(c["holding"], 2),
        "stockout_penalty": round(c["stockout"], 2),
        "ending_inventory_value": round(end_value, 2),
        "net_cost": round(gross - end_value, 2),
        "avg_inventory_value": round(avg_inv_value, 2),
        "n_purchase_orders": len(sim.orders),
    }
