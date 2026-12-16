# Project Report: Autonomous Inventory Replenishment Agent

## 1. Problem

A warehouse must decide every day, for every SKU (stock keeping unit), **whether to reorder, from which
supplier, and how much**. Ordering too little causes stockouts (lost sales, unhappy customers); ordering
too much ties up cash and space. Classical policies such as the **(s, Q) reorder-point rule** handle normal
demand well, but they are blind to information that planners read in emails and calendars:

- a marketing **promotion** next week will triple demand for one SKU;
- the usual **supplier** will be shut for 10 days starting Thursday;
- a slower supplier is 12% cheaper if the current stock can last until its delivery.

The project asks: **can an LLM agent that reads this information, uses tools for the numbers, and is boxed in
by deterministic guardrails make better purchasing decisions than the classical rule?**

## 2. Simulated environment

All randomness is drawn up front from the seed, so every policy sees *identical* demand and supplier delays
(common random numbers). This removes luck from the comparison.

| Element | Model |
|---|---|
| SKUs | 8 per scenario, unit cost $3–60, base demand ~5–90 units/day, weekly seasonality (Fri peak, Sun low), small trend |
| Demand | Poisson around expected demand; 28 days of history available before day 0 |
| Promotions | 4 per scenario, x2.0–3.0 demand for 5–9 days, announced 10–14 days ahead |
| Suppliers | S1 QuickShip: 2-day lead, +12% price, 95% on time. S2 Standard: 5 days, list price, 90%. S3 BulkValue: 9 days, −12% price, MOQ = 7 days of demand, extra −5% above 21 days of demand, 85% on time |
| Delays | A late order arrives 1–4 days after its promised date (hidden until it happens) |
| Disruptions | 2 per scenario (the first always hits S2), 8–14 days, either *unavailable* or *+5–8 days lead time*, announced 4–7 days ahead |
| Sales | Lost sales: sold = min(stock, demand); no backorders |
| Costs | Purchase price; $40 per purchase order; holding 30%/year of unit cost; stockout penalty per lost unit = margin + 20% of price (≈0.92 x unit cost) |

**Daily sequence:** receive arriving orders, then the policy places orders, then demand happens and costs
are charged.

**Net cost** = purchase + ordering + holding + stockout penalty − value of stock on hand and on order at the
end. Subtracting the ending stock value stops a policy from looking cheap by under-buying in the last weeks.

## 3. Baselines

1. **(s, Q), standard supplier.** Reorder point s = forecast demand over (lead time + 1) + z·σ·√L with
   z = 1.65 (95% cycle service level). Q = EOQ = √(2DK/h). If inventory position < s, order enough
   multiples of Q. Falls back to S1, then S3, if S2 refuses the order.
2. **(s, Q), cheapest available supplier.** The same rule, but it always buys from the cheapest supplier
   currently accepting orders, using that supplier's lead time.

Both rules use the same forecast tool as the agent. They do not read promotion or disruption announcements.

## 4. Agent design

### 4.1 Graph (LangGraph)

```
START -> monitor --(nothing flagged)--> END
            |
          review  -> approval -> execute -> END
```

- **monitor (no LLM):** flags a SKU when its inventory position covers less than 9 days of forecast demand,
  or less than 3 days even if recently reviewed, or when a new promotion or disruption is announced. This
  *exception-based* design means the LLM is called only when there is a decision to make.
- **review (LLM):** a tool-calling loop (at most 10 model turns). The model gets the flagged SKUs and their
  reasons, calls tools, and ends with a one-line decision per SKU.
- **approval:** proposals at or below $3,000 pass automatically. Larger ones need approval. In the demo app,
  LangGraph's `interrupt()` pauses the graph until a human approves or rejects each order; the graph state is
  checkpointed, so it resumes exactly where it stopped. In batch evaluation a documented, deterministic
  *auto-approver* stands in for the human (approve if cover after the order ≤ 30 days, or if the rationale
  cites a promotion or disruption).
- **execute (no LLM):** places approved orders in the simulator and logs the decision.

### 4.2 Tools

| Tool | Purpose |
|---|---|
| `get_sku_briefing(sku_ids)` | On hand, inventory position, open orders, 14-day forecast, days of cover, recent lost sales, relevant events |
| `get_supplier_quotes(sku_id, qty)` | Price incl. bulk discount, promised lead time, MOQ, availability, on-time rate for all suppliers |
| `get_upcoming_events()` | Announced promotions and disruptions, weekly budget, spend so far |
| `calculate_order_quantity(...)` | Calculator: demand over lead time + target cover + extra units (promotion uplift) + safety stock − inventory position |
| `propose_purchase_order(...)` | Stages an order after guardrail checks; returns accepted / rejected with reasons / pending approval |

The LLM never computes quantities itself. It chooses the **strategy** (supplier, cover target, how much
promotion uplift to add) and the tools do the arithmetic. This is the most important reliability decision in
the project.

### 4.3 Guardrails (deterministic Python)

A proposal is rejected, with reasons the model can read and act on, if:
- the supplier is unavailable, or the quantity is below the MOQ;
- cover after the order would exceed 45 days (plus allowance for an announced promotion);
- spend over the last 7 days plus this order would exceed the weekly budget (1.8x expected weekly purchases).

Orders above the approval threshold are held for human approval.

### 4.4 Reflection memory

Every 15 days the model receives per-SKU statistics for the window (lost units, stockout days, average
stock, each order's promised and actual arrival) and rewrites at most 5 lessons, such as "S2 orders for SKU07
were late twice; use S1 when cover < 6 days". The lessons are appended to the system prompt of later reviews.
This is a simple, inspectable form of long-term memory.

### 4.5 LLM integration

- `google-genai` SDK, manual function-calling loop (automatic function calling disabled, so every call
  passes through our code and is logged).
- Provider-neutral `ChatSession` interface, so the agent code does not depend on Gemini.
- Free-tier handling: a minimum gap between requests and exponential backoff on 429 and 5xx errors.
- Tool errors such as bad arguments or unknown SKUs are returned to the model as data instead of raising,
  so the model can correct itself.

## 5. Evaluation method

- Policies: `sq`, `sq_cheapest`, `agent` (optionally `agent_no_reflection` as an ablation).
- Seeds 0, 1, 2; 90 days; identical demand per seed across policies.
- Metrics: fill rate, stockout rate (lost/demand), share of SKU-days with a stockout, net cost and its parts,
  number of purchase orders, plus agent metrics: LLM calls, tokens, review sessions, guardrail rejections and
  approval requests.
- Runs are saved as JSON (including every decision and tool transcript) and skipped if already present, so
  the evaluation is resumable and auditable.

## 6. Results

### Baselines (measured)

| Metric | (s,Q) standard | (s,Q) cheapest |
|---|---|---|
| Fill rate | 97.0% ± 1.1% | 95.7% ± 0.4% |
| Stockout rate | 3.02% ± 1.09% | 4.31% ± 0.43% |
| Net cost ($) | 495,282 ± 76,516 | 419,349 ± 64,721 |
| Stockout penalty ($) | 17,898 ± 5,889 | 25,791 ± 1,442 |
| Holding cost ($) | 2,952 ± 454 | 3,148 ± 303 |

Observations:
- The cheapest-supplier rule saves about 15% of net cost by buying from S3, but its stockouts rise because
  9-day lead times are exposed to demand spikes and delays.
- Most baseline stockouts happen during promotions and supplier disruptions, the events the rules cannot see.
  That is the gap the agent is designed to close.

### Agent (measured, gemini-3.5-flash, seeds 0-2)

| Metric | (s,Q) standard | (s,Q) cheapest | Agent | Agent, no reflection |
|---|---|---|---|---|
| Fill rate | 97.0% ± 1.1% | 95.7% ± 0.4% | 99.2% ± 0.7% | 99.7% ± 0.2% |
| Stockout rate | 3.02% ± 1.09% | 4.31% ± 0.43% | 0.84% ± 0.69% | 0.28% ± 0.18% |
| Net cost ($) | 495,282 ± 76,516 | 419,349 ± 64,721 | 453,053 ± 68,775 | 449,957 ± 54,326 |
| Stockout penalty ($) | 17,898 ± 5,889 | 25,791 ± 1,442 | 3,777 ± 3,069 | 1,309 ± 939 |
| Holding cost ($) | 2,952 ± 454 | 3,148 ± 303 | 4,267 ± 708 | 4,320 ± 590 |
| Purchase cost ($) | 544,445 ± 82,997 | 493,107 ± 76,354 | 543,547 ± 79,672 | 548,862 ± 83,047 |
| Purchase orders | 59 ± 4 | 63 ± 5 | 64 ± 2 | 63 ± 2 |

Per seed (stockout rate / net cost):

| Seed | Agent | Agent, no reflection |
|---|---|---|
| 0 | 1.18% / $417,702 | 0.40% / $426,166 |
| 1 | 0.05% / $532,314 | 0.07% / $512,120 |
| 2 | 1.29% / $409,142 | 0.36% / $411,586 |

Findings:
1. **Service level.** The agent reduces lost demand by 72% against the standard rule and 80% against the
   cheapest-supplier rule. Its fill rate is 99.2% versus 97.0% and 95.7%. Reading the event calendar is the
   main reason: stock is built up before promotions and before the announced S2 outage.
2. **Cost trade-off.** Net cost is 8.5% below the standard rule but 8.0% above the cheapest-supplier rule.
   The agent holds about 40% more inventory and pays slightly more per unit. A cost-only manager would prefer
   the cheapest-supplier rule. A manager who values availability (the stockout penalty already prices goodwill
   at 20% of price plus lost margin) would prefer the agent. The agent is not a free win; it sits at a
   different point on the cost and service curve.
3. **Reflection ablation: no measurable benefit.** Without reflection the agent was as good or slightly better
   on stockouts, and the net-cost difference changes sign across seeds. Likely reasons:
   (a) the system prompt and the prefetched context already contain the information the lessons repeat
   (events, lead times, supplier reliability);
   (b) the lessons tend to push towards extra caution ("order earlier from S2"), which adds stock but does not
   fix the remaining misses;
   (c) three seeds with one LLM run each cannot separate a small effect from LLM run-to-run variance.
   The honest conclusion is that, in this environment, reflection memory adds cost (about 20% more tokens)
   without a detectable benefit. It should either be removed or redesigned, for example by storing
   quantitative per-SKU corrections instead of free-text lessons.
4. **Approvals.** About 56 orders per episode exceeded the $3,000 approval threshold. Most of these are
   normal-sized orders for high-value SKUs, so the threshold is too low to be useful for a human reviewer. In a
   real deployment it should scale with the SKU's typical order value.
5. **LLM cost and efficiency.** About 34 calls, 75k input and 76k output tokens per 90-day episode, about
   US$0.30 on gemini-3.5-flash. Exception-based monitoring means the model is called only on review days with
   flagged SKUs, about 25 sessions in 90 days.

## 7. Limitations and honest caveats

- The world is simulated. Real demand has more structure (correlated SKUs, returns, substitution).
- The forecast is intentionally simple; a stronger forecaster would raise all policies.
- The auto-approver is a stand-in for a human and slightly favours rationales that mention events.
- Three seeds give a rough estimate of variance; more seeds would tighten the confidence intervals.
- LLM decisions vary from run to run even at low temperature, so repeated runs can differ slightly.

## 8. Future work

- A stronger optimisation baseline (for example a tuned (s, S) policy or a lookahead heuristic that also
  reads events), to measure how much of the agent's gain comes from *reading events* rather than *reasoning*.
- More ablations: no event tool, a smaller model, and several LLM runs per seed to measure LLM variance.
- A redesigned memory (numeric per-SKU corrections) and a re-test of whether memory helps.
- Multi-echelon (several warehouses) and a negotiation agent for supplier quotes.
- Tracing dashboards (OpenTelemetry) and cost per decision.
