# RESULTS

Work is a percentage of a linear scan (32 × N distances), **median over queries**. "Real" counts only real 128-d
distances; "total" also counts reading the compressed copies, groups, centers and tables (see `METHOD.md`,
section 5). Full tables are in `reports/`, made by `src/report/*.py` from the raw results in `results/` (not in git).

## Best so far: exact top-10

| exact top-10, total work vs. linear scan | LoTTE (269K docs) | MS MARCO (1M docs) |
|---|---|---|
| stage 2: TA + PQ check, 32 B | 30.4% | 28.6% |
| **stage 3: TA + IVF residual 32 B (2^16 centers) + groups of 8** | 30.4% → **9.3%** (÷3.3) | 28.6% → **8.9%** (÷3.2) |

- Recall 100% on every query (417 / 1,000), with 0 missed vectors and 0 bound violations.
- Real distances: LoTTE 3.8% → 2.0%, MS MARCO 2.0% → 0.6%.
- Where the work goes on LoTTE (mean over queries, 10.4% in all): residual codes read 5.2% (only 18.6% of the vectors' codes are read), group
  bounds 2.4%, the TA itself (HNSW + scoring) 1.8%, survivors and found documents 0.8%, centers 0.2%.
- Other combinations (`reports/ivf_check.md`):
  - PQ 32 B + groups of 8, without IVF residuals: 10.5% / 9.8%.
  - IVF residual 16 B (2^18 centers), without groups: 21.1% / 20.3%.
  - Smaller radii: almost no effect.
  - Groups of 4 or 16 are slightly worse than groups of 8.

## Stage 1: threshold algorithm on HNSW lists (approximate) — `reports/hnsw_ta.md`

| dataset | K | documents scored | work vs. linear scan | recall | queries exactly right |
|---|---|---|---|---|---|
| LoTTE | 10 | 1.35% | 1.4% | 99.93% | 99.8% |
| | 100 | 4.7% | 4.8% | 99.89% | 98.6% |
| | 1000 | 14.1% | 14.9% | 99.98% | 89.9% |
| MS MARCO | 10 | 0.32% | 0.39% | 99.95% | 99.5% |
| | 100 | 1.47% | 1.7% | 99.95% | 95.3% |
| | 1000 | 5.1% | 5.9% | 99.97% | 83.6% |

The HNSW lists are as good as exact lists: rows read and documents scored match the exact-list ideal.

## Stage 2: TA + PQ check (exact), all K — `reports/pq_check.md`

Total work vs. linear scan (extra space for the copies, as a share of the dataset):

| copy | K = 10 LoTTE | K = 10 MS MARCO | K = 100 LoTTE | K = 100 MS MARCO | K = 1000 LoTTE | K = 1000 MS MARCO |
|---|---|---|---|---|---|---|
| PQ 16 B (7%) | 52.3% | 64.6% | 83.2% | 95.7% | 107% | 111% |
| **PQ 32 B (13%)** | **30.4%** | **28.6%** | **41.5%** | **43.3%** | 69.3% | 70.5% |
| PQ 64 B (26%) | 53.2% | 52.0% | 56.6% | 53.4% | **67.1%** | **57.9%** |

Recall 100% everywhere, 0 bound violations, 0 missed. At 32 B the codes pass alone is 26.6% of a linear scan,
which is what stage 3 cuts.

## Run times (Google Cloud, 1 × A100 40 GB, December 2026)

| step | LoTTE | MS MARCO |
|---|---|---|
| HNSW build (24 vCPUs) | 44 min (20 GiB index) | 82 min (33 GiB) |
| PQ copies 8/16/32/64 B | 3 min | 4 min |
| TA state, K = 10, all queries | 3 min | 13 min |
| PQ baseline check | 9 min | 35 min |
| IVF build (centers, copies, groups) | 67 min | about 3.4 h |
| IVF check, all combinations | 60 min (8.6 s/query) | about 4.7 h (16.8 s/query; was split over 2 VMs) |

The IVF stage needs about 40 GB of GPU memory on MS MARCO.
