# Interview Guide: Autonomous Inventory Replenishment Agent

How to explain this project, demo it, and answer follow-up questions. Learn the ideas rather than the exact
sentences, so that you can answer in your own words.

---

## 1. Pitches

### 30 seconds
"I built an LLM agent that does daily purchasing for a simulated warehouse. It monitors stock, forecasts
demand, compares supplier quotes, and reacts to announced promotions and supplier shutdowns, which classical
reorder-point rules ignore. The LLM only decides strategy; tools do the arithmetic, deterministic guardrails
validate every order, and high-value orders pause for human approval using LangGraph interrupts. I
benchmarked it against two (s, Q) policies on identical simulated demand: it cut lost sales by 72 to 80 percent and was 8.5% cheaper than the standard rule, but 8% more expensive than the cheapest-supplier rule, so it's a service-versus-cost trade-off, not a free win."

### 2 minutes (use this structure)
1. **Problem:** reorder rules handle normal demand but can't read "promotion next week" or "supplier shut on
   Thursday". Planners do that by hand.
2. **Environment:** I wrote a seeded simulator with 8 SKUs, 3 suppliers with different price, lead time and
   reliability, promotions, disruptions, lost sales and full cost accounting. Common random numbers make the
   comparison fair.
3. **Agent:** a LangGraph graph per day: a deterministic monitor wakes the agent only for at-risk SKUs or new
   events; a Gemini tool-calling loop uses 5 tools; guardrails accept, reject or escalate; execute places
   the orders. Every 15 days a reflection step writes lessons into memory.
4. **Safety:** two-phase actions. The model can only propose. Budget, cover limit, MOQ and availability are
   checked in Python, and orders above $3,000 need human approval.
5. **Results:** over 3 seeds the fill rate was 99.2% versus 97.0% and 95.7%, and the stockout rate 0.84% versus 3.02% and 4.31%.
   Net cost was 8.5% below the standard rule and 8.0% above the cheapest-supplier rule. Each 90-day episode
   used about 34 LLM calls and cost about $0.30. A reflection ablation showed no benefit, and I report that.
6. **What I learned:** keeping arithmetic out of the LLM and returning readable rejection reasons did more
   for reliability than prompt tuning.

---

## 2. Study plan (read the code in this order)

| Step | File | What to understand |
|---|---|---|
| 1 | `config.py` | Every parameter of the world and the guardrails |
| 2 | `scenario.py` | How demand, promotions, disruptions and delays are generated; why everything is pre-drawn |
| 3 | `simulator.py` | The daily loop; `quote` (what is visible) vs `place_order` (what actually happens) |
| 4 | `forecasting.py`, `baselines.py` | Weekly-seasonal forecast; (s, Q) and EOQ formulas |
| 5 | `metrics.py` | Why net cost subtracts ending stock value |
| 6 | `tools.py` | The 5 tools and their JSON schemas; why errors are returned, not raised |
| 7 | `guardrails.py` | Rejection vs approval; the auto-approver |
| 8 | `llm.py` | Function-calling loop with Gemini; retries; the provider-neutral interface |
| 9 | `agent.py` | The LangGraph graph, `interrupt()`, reflection |
| 10 | `runner.py`, `evaluate.py` | How an episode runs and how results are aggregated |
| 11 | `tests/test_core.py` | Especially `test_human_approval_interrupt_and_resume` |

**Exercises to really own it:**
1. Change the approval threshold to $1,000 in the Streamlit app and approve or reject orders yourself.
2. Add a 6th tool, `get_sales_history(sku_id, days)`, and its schema. Watch whether the agent uses it.
3. Run `--policies agent_no_reflection` on one seed and compare it with `agent`.
4. Break something on purpose (for example, remove the MOQ check) and see which test fails.

---

## 3. Concepts you must be able to explain

- **Agent vs workflow:** in a workflow the code decides the steps; in an agent the model chooses which tool to
  call next. This project mixes both: the graph is a fixed workflow (monitor, review, approval, execute), and
  only the review node is agentic.
- **Tool / function calling:** the model returns a structured request `{name, args}`; *our* code runs the
  function and sends the result back; this repeats until the model answers in plain text. That is the ReAct
  loop (reason, act, observe).
- **LangGraph:** state (a typed dict), nodes (functions that return state updates), edges (including
  conditional ones), a checkpointer that saves state after each step, and `interrupt()`, which pauses a node
  and waits for `Command(resume=...)`.
- **Human-in-the-loop:** pausing before irreversible or high-value actions. It needs persisted state, which
  is why the checkpointer matters.
- **Guardrails:** deterministic checks *outside* the model. Never rely on the prompt alone for safety.
- **Reflection / memory:** the agent summarizes its own outcomes into lessons that later prompts include.
  This is short, inspectable memory, not fine-tuning.
- **(s, Q) policy and EOQ:** reorder point s = lead-time demand + safety stock (z·σ·√L); order quantity
  Q = √(2DK/h). Know what D, K and h are.
- **Common random numbers:** use the same random draws for every policy, so differences come from the
  policies and not from luck.

---

## 4. Likely questions and strong answers

**Q1. Why use an LLM at all? Couldn't you hard-code rules for promotions?**
You could, for the events you anticipate. The value of the agent is handling *unstructured, changing*
information (announcements, supplier notes) without writing a rule for each case. I kept the parts that rules
do well (forecast, quantity maths, guardrails) as code, and used the LLM only for judgment. An honest next
step is an event-aware heuristic baseline, to measure how much of the gain is "reading events" versus
"reasoning".

**Q2. How do you stop the LLM from doing something harmful, like ordering 1 million units?**
Two-phase actions: the model can only call `propose_purchase_order`. Python guardrails check the budget,
maximum cover, MOQ and supplier availability. Rejections come back as readable reasons the model can fix.
High-value orders need human approval through a LangGraph interrupt. The model never touches the simulator
directly.

**Q3. Why does the LLM not compute quantities itself?**
LLMs make arithmetic mistakes and are inconsistent. A calculator tool is deterministic and testable. The
model chooses inputs such as the target cover days and the promotion uplift; the tool does the maths.

**Q4. How does human-in-the-loop work technically?**
The approval node calls `interrupt(payload)`. LangGraph saves the graph state through the checkpointer and
returns the payload to the caller (the Streamlit UI). When the human submits decisions, we call
`graph.invoke(Command(resume=decisions), same_thread_id)`, and execution continues from that node. I have a
unit test that checks nothing is placed before approval and that only approved orders are placed.

**Q5. How did you evaluate it? How do you know the result isn't luck?**
Same seeds and identical demand for all policies (common random numbers), 3 seeds x 90 days, mean ± std,
two baselines. Every run is saved with its full decision log, so any number can be traced back to decisions.

**Q6. Why net cost minus ending inventory value?**
Without it, a policy that stops buying near the end looks cheaper. Valuing the remaining stock makes the
comparison fair.

**Q7. What was the cost and latency of the agent?**
Per 90-day episode: about 34 Gemini calls in 25 review sessions, 75k input and 76k output tokens, about
US$0.30, and about 6 to 7 minutes of total model latency. Output tokens, mostly thinking, dominate the cost. The monitor keeps calls low:
the agent runs only when a SKU is at risk or an event appears, not for every SKU every day.

**Q8. What happens when a tool call fails or the model passes bad arguments?**
The tool layer catches it and returns `{"error": ...}` as the tool result. The model sees the error and
retries or changes course. There is also a 10-turn cap per review to prevent loops; the `max_steps_hit`
counter tracks how often the cap is reached.

**Q9. How does reflection help? Did you measure it?**
Every 15 days the model gets per-SKU outcomes, including promised versus actual arrival dates, and writes at
most 5 lessons that are added to later prompts. I measured it with an
`agent_no_reflection` ablation on the same three seeds. **It didn't help.** Without reflection, the stockout
rate was 0.28% versus 0.84%, and net cost was within noise ($449,957 versus $453,053, with the sign changing
across seeds). My reading is that the prompt and prefetched context already gave the model what the lessons
repeated, and that the free-text lessons pushed it towards over-caution. With one LLM run per seed I can't
claim reflection is *harmful*, only that it gave no detectable benefit for about 20% more tokens. Next I would
try structured memory (numeric per-SKU forecast corrections) and run several LLM samples per seed.

**Q10. Why LangGraph rather than a simple while loop?**
For the loop alone, a while loop is enough, and the review node is one. LangGraph adds the things that are
hard to build yourself: explicit state, checkpointing, interrupt and resume for human approval, and a graph
that is easy to extend (for example a separate supplier-negotiation node).

**Q11. Why Gemini? Would it work with other models?**
I chose Gemini for cost: a full 90-day episode costs about US$0.30 on gemini-3.5-flash. The agent depends only on a small `ChatSession` interface (`send_user`,
`send_tool_results`), so another provider is one new adapter class.

**Q12. What are the limitations?**
The world is simulated, the forecast is simple, there are only 3 seeds, the auto-approver is a stand-in for
a human, and LLM runs are not perfectly reproducible. See section 7 of the report.

**Q13. How would you deploy it for real?**
Replace the simulator with ERP/WMS APIs (read stock, open POs, supplier quotes), keep guardrails server-side,
send approvals to Slack or email, log every tool call with tracing, start in shadow mode (the agent proposes,
humans decide) and compare it with the current process before giving it autonomy.

**Q14. How do you handle rate limits?**
A minimum interval between requests, exponential backoff on 429 and 5xx errors, and resumable evaluation that
saves each run as soon as it finishes.

**Q15. What would you improve first?**
A stronger baseline, more seeds, ablations, and structured outputs for the final summary so that decisions
can be machine-checked.

### Tough follow-ups
- *"Isn't your simulator designed to make the agent win?"* The baselines get the same forecast, the same
  suppliers and fallbacks. Events are announced to *everyone*; the rules just can't use them. That limitation
  is real in practice. I also report metrics where the agent is worse.
- *"Your agent might be overfitting to your prompt."* The prompt describes the economics and process, not
  seed-specific facts. Each seed has different SKUs, promotions and disruptions.
- *"What if the LLM ignores a promotion?"* The monitor flags every new event explicitly, and the
  stockout statistics in reflection make misses visible in the next lessons.

---

## 5. Demo script (3 minutes)

1. `streamlit run app/streamlit_app.py`, seed 0, 60 days, threshold $3,000, then Start.
2. Click "Advance 7 days". Show the decision log: flagged SKUs, the tool transcript, the summary.
3. When an approval appears, read the rationale aloud, then approve one order and reject one.
4. Open "Announced events". Show a promotion and point out the agent's extra units for it.
5. At the end, click "Compare with (s,Q) baselines" to show the KPI table.

---

## 6. What not to say
- Don't claim it is in production or used by a company.
- Don't quote numbers you haven't measured. Use `results/summary.md`.
- Don't say "the LLM is always right". Talk about guardrails and failure modes instead.
