# Summary: exact top-10 (src/report/summary.py)

| exact top-10, total work vs. linear scan (median) | LoTTE | MS MARCO |
|---|---|---|
| TA + PQ 32 B (baseline) | 30.4% | 28.6% |
| TA + IVF residual 32 B (2^16 centers) + groups of 8 | 30.4% → **9.3%** (÷3.3) | 28.6% → **8.9%** (÷3.2) |

Recall (min over queries) / missed + violations: LoTTE baseline: 1.00/0; LoTTE ivf: 1.00/0; MS MARCO baseline: 1.00/0; MS MARCO ivf: 1.00/0
Real distances (median): LoTTE baseline: 3.83%; LoTTE ivf: 1.98%; MS MARCO baseline: 2.04%; MS MARCO ivf: 0.64%
