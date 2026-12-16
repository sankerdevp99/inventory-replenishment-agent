"""Simulation + agent configuration (one Pydantic model, so every run is reproducible)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class SimConfig(BaseModel):
    # --- world ---
    seed: int = 0
    n_skus: int = 8
    horizon_days: int = 90
    history_days: int = 28  # demand history available before day 0 (for forecasting)
    initial_cover_days: float = 14.0

    # --- economics ---
    order_fixed_cost: float = 40.0  # $ per purchase order (admin + freight)
    holding_rate_annual: float = 0.30  # 30%/yr of unit cost
    margin: float = 0.60  # selling price = unit_cost * (1 + margin)
    goodwill_frac: float = 0.20  # extra stockout penalty = goodwill_frac * price

    # --- events ---
    n_promotions: int = 4
    n_disruptions: int = 2

    # --- guardrails (agent only; the baseline is a fixed rule) ---
    approval_threshold: float = 3000.0  # POs above this $ value need human approval
    budget_factor: float = 1.8  # weekly budget = factor * expected weekly purchase value
    max_cover_days: float = 45.0  # never order more than this many days of demand

    # --- agent loop ---
    reflect_every_days: int = 15
    max_agent_steps: int = 10  # LLM turns per review session
    snooze_days: int = 2  # after a "no order" decision, don't re-flag the SKU for N days
    review_weekdays: tuple[int, ...] = (0, 3)  # routine reviews Mon + Thu; urgent cover & new events any day
    urgent_cover_days: float = 4.0  # below this cover a SKU is flagged even on non-review days

    model_config = {"frozen": False}

    @property
    def holding_rate_daily(self) -> float:
        return self.holding_rate_annual / 365.0


class AgentSettings(BaseModel):
    model: str = Field(default="gemini-3.5-flash", description="Gemini model id (env GEMINI_MODEL)")
    temperature: float = 0.2
    min_interval_s: float = 4.0  # simple client-side rate limit for the free tier
    max_retries: int = 6
