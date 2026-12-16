# Autonomous Inventory Replenishment Agent

An LLM agent (LangGraph + Gemini) that runs daily purchasing for a simulated warehouse: it monitors stock,
forecasts demand, compares supplier quotes, reacts to announced promotions and supplier disruptions, and
places purchase orders through **code-enforced guardrails** with **human-in-the-loop approval** for
high-value orders. A **reflection memory** turns recent outcomes into lessons for later decisions.

It is evaluated against classical **(s, Q) reorder-point policies** on the *same* simulated demand.

## Architecture

```mermaid
flowchart LR
    subgraph day["One LangGraph run per simulated day"]
    M[monitor<br/>deterministic flags:<br/>low cover, new events] -->|nothing flagged| E((END))
    M -->|flagged SKUs| R[review<br/>Gemini tool-calling loop]
    R --> A[approval<br/>auto for small POs,<br/>human interrupt for high value]
    A --> X[execute<br/>place POs in simulator]
    X --> E
    end
    R <--> T[(Tools)]
    T --- T1[get_sku_briefing]
    T --- T2[get_supplier_quotes]
    T --- T3[get_upcoming_events]
    T --- T4[calculate_order_quantity]
    T --- T5[propose_purchase_order<br/>+ guardrails]
    REF[reflect every 15 days] -. lessons .-> R
```

| Component | File | What it does |
|---|---|---|
| Scenario generator | `src/replenish/scenario.py` | Seeded SKUs, 3 suppliers, Poisson demand with weekly seasonality, promotions, disruptions |
| Simulator | `src/replenish/simulator.py` | Daily receive -> decide -> demand loop, lost sales, cost accounting |
| Forecast tool | `src/replenish/forecasting.py` | Weekly-seasonal level forecast with residual std |
| Baselines | `src/replenish/baselines.py` | (s, Q) with standard supplier; (s, Q) with cheapest available supplier |
| Tools | `src/replenish/tools.py` | 5 tools + JSON schemas the LLM sees |
| Guardrails | `src/replenish/guardrails.py` | Budget, max cover, MOQ, availability, approval threshold |
| Agent graph | `src/replenish/agent.py` | LangGraph `monitor -> review -> approval -> execute`, reflection memory |
| LLM adapter | `src/replenish/llm.py` | Provider-neutral chat interface; Gemini implementation with retry and rate limiting |
| Evaluation | `src/replenish/evaluate.py` | Policies x seeds, resumable JSON runs, markdown summary |
| Demo app | `app/streamlit_app.py` | Step through days, approve/reject orders yourself |

## Key design decisions

- **The LLM decides strategy; tools do arithmetic.** Quantities come from `calculate_order_quantity`;
  the model chooses supplier, cover target and promotion uplift.
- **Two-phase actions.** The model can only *propose* orders. Guardrails (plain Python) accept, reject with
  readable reasons the model can fix, or queue for approval. Nothing reaches the "real world" before `execute`.
- **Exception-based invocation.** A deterministic monitor wakes the agent only when a SKU is at risk or a new
  event is announced. This keeps LLM cost and latency proportional to the problems, not to the calendar.
- **Fair evaluation.** All randomness (demand, supplier delays) is pre-drawn per seed, so every policy faces
  identical conditions (common random numbers). Net cost subtracts the value of stock left at the end.
- **Provider-neutral.** The agent talks to a small `ChatSession` interface; Gemini is one implementation.

## Results

Three seeds x 90 days, 8 SKUs, 4 promotions and 2 supplier disruptions per seed. Mean ± std across seeds.

| Metric | (s,Q) standard supplier | (s,Q) cheapest supplier | Agent | Agent, no reflection |
|---|---|---|---|---|
| Fill rate | 97.0% ± 1.1% | 95.7% ± 0.4% | 99.2% ± 0.7% | 99.7% ± 0.2% |
| Stockout rate (lost/demand) | 3.02% ± 1.09% | 4.31% ± 0.43% | 0.84% ± 0.69% | 0.28% ± 0.18% |
| Net cost ($) | 495,282 ± 76,516 | 419,349 ± 64,721 | 453,053 ± 68,775 | 449,957 ± 54,326 |
| Stockout penalty ($) | 17,898 ± 5,889 | 25,791 ± 1,442 | 3,777 ± 3,069 | 1,309 ± 939 |
| Holding cost ($) | 2,952 ± 454 | 3,148 ± 303 | 4,267 ± 708 | 4,320 ± 590 |
| Purchase orders | 59 ± 4 | 63 ± 5 | 64 ± 2 | 63 ± 2 |

What the numbers say:
- **Stockouts:** the agent loses 72% less demand than the standard (s,Q) rule and 80% less than the
  cheapest-supplier rule, because it reads promotions and supplier disruptions before they happen.
- **Cost:** the agent's net cost is 8.5% lower than the standard rule but **8.0% higher than the
  cheapest-supplier rule**. It buys more safety stock and sometimes uses faster, pricier suppliers. Fewer
  stockouts are paid for with purchase and holding cost.
- **Reflection did not help.** The no-reflection ablation did as well or slightly better on every metric. With
  three seeds and one LLM run per seed the gap is within run-to-run noise, but there is no evidence that the
  lessons improve decisions. Possible reasons are in the project report.
- **LLM cost:** about 34 Gemini calls and 150k tokens per 90-day episode, about US$0.30 with gemini-3.5-flash.

Full table: [`results/summary.md`](results/summary.md). Per-run JSON with every decision is in `results/runs/`.

## Setup (Windows / macOS / Linux)

```bash
git clone https://github.com/sankerdevp99/inventory-replenishment-agent
cd inventory-replenishment-agent
pip install -e ".[app,dev]"
```

Get a free Gemini API key at https://aistudio.google.com (Get API key) and set it:

```powershell
setx GEMINI_API_KEY "your-key"      # Windows (reopen the terminal afterwards)
```
```bash
export GEMINI_API_KEY="your-key"    # macOS / Linux
```

## Usage

```bash
pytest -q                                   # 12 tests, no API key needed
python -m replenish.check_gemini            # verify key, list models, test tool calling
python -m replenish.evaluate --policies sq sq_cheapest            # baselines only (no key)
python -m replenish.evaluate --seeds 0 1 2 --policies sq sq_cheapest agent
streamlit run app/streamlit_app.py          # interactive demo with human approval
```

Evaluation runs are saved to `results/runs/` and skipped on re-run, so a stop caused by free-tier rate limits
can simply be resumed. Use `GEMINI_MODEL` to choose a model and `GEMINI_MIN_INTERVAL_S` to space requests.

## Docs

- [Project report](docs/PROJECT_REPORT.md): problem, design, evaluation method, results and limitations
- [Interview guide](docs/INTERVIEW_GUIDE.md): how to present the project and answers to common questions
