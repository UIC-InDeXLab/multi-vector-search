# Stage 1: threshold algorithm on per-query-vector HNSW lists

Setup: see METHOD.md, section 2. Each of the 32 query vectors gets its own list of closest documents (exact, or from an
HNSW search); the threshold algorithm reads the 32 lists row by row and stops when no unseen document can
beat the current K-th best. Lists start at the smallest power of 2 ≥ K and double until it stops.

How to read the columns:
- **rows read**: stopping row ÷ number of documents.
- **documents scored**: documents whose exact query distance was computed ÷ number of documents.
- **total work vs linear scan**: (distance computations inside HNSW + distance computations to score the
  documents) ÷ (distance computations of a linear scan). Not shown for exact lists, which are an ideal.
- **share of true top-K returned**: how many of the true K nearest documents are in the answer.

## LoTTE lifestyle (268,893 docs) — 417 queries

| K | list source | rows read (median / 90th pct) | documents scored (median / 90th pct) | total work vs linear scan (median / 90th pct) | share of true top-K returned (mean) | queries with exactly the right top-K | queries that hit the depth cap (full scan) |
|---|---|---|---|---|---|---|---|
| 10 | exact lists (ideal) | 0.20% / 0.52% | 1.35% / 3.75% | — | 100.00% | 100.0% | 0.0% |
| 10 | HNSW, effort 1 | 0.20% / 0.52% | 1.35% / 3.82% | 1.35% / 3.79% | 98.03% | 93.8% | 0.0% |
| 10 | HNSW, effort 1, min 1,024 | 0.20% / 0.52% | 1.35% / 3.82% | 1.37% / 3.82% | 99.93% | 99.8% | 0.0% |
| 10 | HNSW, effort 2 | 0.20% / 0.52% | 1.34% / 3.79% | 1.41% / 3.96% | 98.82% | 96.6% | 0.0% |
| 100 | exact lists (ideal) | 0.76% / 1.49% | 4.74% / 9.92% | — | 100.00% | 100.0% | 0.0% |
| 100 | HNSW, effort 1 | 0.75% / 1.48% | 4.74% / 9.91% | 4.85% / 10.2% | 99.89% | 98.6% | 0.0% |
| 100 | HNSW, effort 1, min 1,024 | 0.75% / 1.48% | 4.73% / 9.89% | 4.83% / 10.2% | 99.89% | 98.6% | 0.0% |
| 100 | HNSW, effort 2 | 0.76% / 1.49% | 4.73% / 9.90% | 5.12% / 10.5% | 99.90% | 98.8% | 0.0% |
| 1000 | exact lists (ideal) | 2.28% / 3.59% | 14.2% / 24.0% | — | 100.00% | 100.0% | 0.0% |
| 1000 | HNSW, effort 1 | 2.25% / 3.57% | 14.1% / 23.9% | 14.9% / 26.0% | 99.98% | 89.9% | 0.0% |
| 1000 | HNSW, effort 1, min 1,024 | 2.25% / 3.57% | 14.1% / 23.9% | 14.9% / 26.0% | 99.98% | 89.9% | 0.0% |
| 1000 | HNSW, effort 2 | 2.27% / 3.59% | 14.2% / 24.0% | 15.8% / 27.5% | 99.99% | 91.8% | 0.0% |

Where the total work goes (mean over queries, % of a linear scan):

| K | list source | finding the lists (HNSW search) | scoring documents | total |
|---|---|---|---|---|
| 10 | HNSW, effort 1 | 0.10% | 1.64% | 1.74% |
| 10 | HNSW, effort 1, min 1,024 | 0.14% | 1.65% | 1.79% |
| 10 | HNSW, effort 2 | 0.19% | 1.64% | 1.83% |
| 100 | HNSW, effort 1 | 0.28% | 5.35% | 5.63% |
| 100 | HNSW, effort 1, min 1,024 | 0.29% | 5.34% | 5.63% |
| 100 | HNSW, effort 2 | 0.56% | 5.35% | 5.91% |
| 1000 | HNSW, effort 1 | 0.81% | 15.1% | 16.0% |
| 1000 | HNSW, effort 1, min 1,024 | 0.81% | 15.1% | 16.0% |
| 1000 | HNSW, effort 2 | 1.72% | 15.2% | 16.9% |

![documents scored](figs/hnsw_ta_lotte_lifestyle_dev_docs_scored.png)

![list quality](figs/hnsw_ta_lotte_lifestyle_dev_list_recall.png)

## MS MARCO 1M sample (1,000,000 docs) — 1000 queries

| K | list source | rows read (median / 90th pct) | documents scored (median / 90th pct) | total work vs linear scan (median / 90th pct) | share of true top-K returned (mean) | queries with exactly the right top-K | queries that hit the depth cap (full scan) |
|---|---|---|---|---|---|---|---|
| 10 | exact lists (ideal) | 0.05% / 0.20% | 0.32% / 1.52% | — | 100.00% | 100.0% | 0.0% |
| 10 | HNSW, effort 1 | 0.05% / 0.20% | 0.32% / 1.51% | 0.37% / 1.70% | 99.14% | 95.5% | 0.0% |
| 10 | HNSW, effort 1, min 1,024 | 0.05% / 0.20% | 0.32% / 1.50% | 0.39% / 1.72% | 99.95% | 99.5% | 0.0% |
| 10 | HNSW, effort 2 | 0.05% / 0.20% | 0.32% / 1.51% | 0.42% / 1.87% | 99.79% | 98.8% | 0.0% |
| 100 | exact lists (ideal) | 0.24% / 0.57% | 1.48% / 4.18% | — | 100.00% | 100.0% | 0.0% |
| 100 | HNSW, effort 1 | 0.24% / 0.56% | 1.47% / 4.18% | 1.70% / 4.67% | 99.95% | 95.3% | 0.0% |
| 100 | HNSW, effort 1, min 1,024 | 0.24% / 0.56% | 1.47% / 4.17% | 1.69% / 4.67% | 99.95% | 95.3% | 0.0% |
| 100 | HNSW, effort 2 | 0.24% / 0.56% | 1.47% / 4.19% | 1.91% / 5.19% | 99.96% | 96.4% | 0.0% |
| 1000 | exact lists (ideal) | 0.85% / 1.45% | 5.06% / 10.5% | — | 100.00% | 100.0% | 0.0% |
| 1000 | HNSW, effort 1 | 0.85% / 1.48% | 5.05% / 10.5% | 5.93% / 12.0% | 99.97% | 83.6% | 0.0% |
| 1000 | HNSW, effort 1, min 1,024 | 0.85% / 1.48% | 5.05% / 10.5% | 5.93% / 12.0% | 99.97% | 83.6% | 0.0% |
| 1000 | HNSW, effort 2 | 0.85% / 1.49% | 5.07% / 10.6% | 6.77% / 13.1% | 99.98% | 86.9% | 0.0% |

Where the total work goes (mean over queries, % of a linear scan):

| K | list source | finding the lists (HNSW search) | scoring documents | total |
|---|---|---|---|---|
| 10 | HNSW, effort 1 | 0.07% | 0.60% | 0.68% |
| 10 | HNSW, effort 1, min 1,024 | 0.10% | 0.60% | 0.70% |
| 10 | HNSW, effort 2 | 0.14% | 0.61% | 0.75% |
| 100 | HNSW, effort 1 | 0.24% | 2.01% | 2.25% |
| 100 | HNSW, effort 1, min 1,024 | 0.24% | 2.01% | 2.25% |
| 100 | HNSW, effort 2 | 0.48% | 2.01% | 2.49% |
| 1000 | HNSW, effort 1 | 0.76% | 6.01% | 6.77% |
| 1000 | HNSW, effort 1, min 1,024 | 0.76% | 6.01% | 6.77% |
| 1000 | HNSW, effort 2 | 1.55% | 6.03% | 7.58% |

![documents scored](figs/hnsw_ta_msmarco_1M_docs_scored.png)

![list quality](figs/hnsw_ta_msmarco_1M_list_recall.png)
