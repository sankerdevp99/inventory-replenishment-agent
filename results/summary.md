# Evaluation results

Seeds: [0, 1, 2] (mean ± std across seeds; identical demand per seed for every policy)

| Metric | sq | sq_cheapest | agent | agent_no_reflection |
|---|---|---|---|---|
| Fill rate | 97.0% ± 1.1% | 95.7% ± 0.4% | 99.2% ± 0.7% | 99.7% ± 0.2% |
| Stockout rate (lost/demand) | 3.02% ± 1.09% | 4.31% ± 0.43% | 0.84% ± 0.69% | 0.28% ± 0.18% |
| SKU-days with stockout (%) | 2.92 ± 1.21 | 4.03 ± 0.60 | 1.07 ± 0.77 | 0.42 ± 0.00 |
| Net cost ($) | 495,282 ± 76,516 | 419,349 ± 64,721 | 453,053 ± 68,775 | 449,957 ± 54,326 |
| Stockout penalty ($) | 17,898 ± 5,889 | 25,791 ± 1,442 | 3,777 ± 3,069 | 1,309 ± 939 |
| Holding cost ($) | 2,952 ± 454 | 3,148 ± 303 | 4,267 ± 708 | 4,320 ± 590 |
| Purchase cost ($) | 544,445 ± 82,997 | 493,107 ± 76,354 | 543,547 ± 79,672 | 548,862 ± 83,047 |
| Purchase orders | 59 ± 4 | 63 ± 5 | 64 ± 2 | 63 ± 2 |

- **agent vs sq**: stockout rate +72.2% reduction, net cost +8.5% reduction
- **agent vs sq_cheapest**: stockout rate +80.5% reduction, net cost -8.0% reduction
- **agent LLM usage / episode**: 34 calls, 75,091 input + 75,670 output tokens, 25 review sessions, 3.0 guardrail rejections, 56.3 approval requests
- **agent_no_reflection vs sq**: stockout rate +90.8% reduction, net cost +9.2% reduction
- **agent_no_reflection vs sq_cheapest**: stockout rate +93.6% reduction, net cost -7.3% reduction
- **agent_no_reflection LLM usage / episode**: 28 calls, 64,938 input + 62,018 output tokens, 26 review sessions, 2.7 guardrail rejections, 55.0 approval requests
