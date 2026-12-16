"""Seasonal-level demand forecast (weekly seasonality, recent level, residual std).

Deliberately simple and explainable: the agent uses it as a *tool*. It does not know about
upcoming promotions - deciding how to adjust for announced events is the agent's job.
"""
from __future__ import annotations

import math

import numpy as np


def forecast(history: list[int], first_day: int, horizon: int, window: int = 28) -> dict:
    """Forecast demand for days [first_day, first_day + horizon).

    history: observed daily demand ending the day before `first_day`.
    Day index d has weekday d % 7 (day 0 is a Monday).
    """
    h = np.asarray(history[-window:], dtype=float)
    n = len(h)
    if n == 0:
        return {"daily_mean": [0.0] * horizon, "total_mean": 0.0, "total_std": 0.0, "daily_std": 0.0}
    days = np.arange(first_day - n, first_day)
    overall = h.mean() if h.mean() > 0 else 1.0
    idx = np.ones(7)
    for w in range(7):
        vals = h[days % 7 == w]
        if len(vals):
            idx[w] = vals.mean() / overall
    idx = idx / idx.mean()
    deseason = h / idx[days % 7]
    level = deseason[-14:].mean()
    resid = deseason - level
    daily_std = float(resid.std(ddof=1)) if n > 1 else math.sqrt(max(level, 1.0))
    daily = [float(level * idx[d % 7]) for d in range(first_day, first_day + horizon)]
    return {
        "daily_mean": [round(x, 2) for x in daily],
        "total_mean": round(sum(daily), 1),
        "total_std": round(daily_std * math.sqrt(horizon), 1),
        "daily_std": round(daily_std, 2),
        "avg_daily": round(sum(daily) / max(horizon, 1), 2),
    }
