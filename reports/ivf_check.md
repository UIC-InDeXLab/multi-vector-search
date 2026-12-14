# Stage 3b: IVF residual codes and tiny groups (top-10, exact)

- LoTTE: 417 queries, 55,044 rows | missed 0, vector-bound violations 0, group-bound violations 0 | min recall 1.000
- MS MARCO: 1000 queries, 132,000 rows | missed 0, vector-bound violations 0, group-bound violations 0 | min recall 1.000

## Copy error ||v - v_hat||, LoTTE

| copy | bytes | median error | p90 |
|---|---|---|---|
| IVF residual 8 B (2^16 centers) | 8 | 0.379 | 0.494 |
| PQ 16 B | 16 | 0.490 | 0.553 |
| IVF residual 16 B (2^14 centers) | 16 | 0.310 | 0.404 |
| IVF residual 16 B (2^16 centers) | 16 | 0.288 | 0.378 |
| IVF residual 16 B (2^18 centers) | 16 | 0.259 | 0.347 |
| IVF residual 16 B (2^20 centers) | 16 | 0.236 | 0.325 |
| PQ 32 B | 32 | 0.274 | 0.312 |
| IVF residual 32 B (2^14 centers) | 32 | 0.173 | 0.226 |
| IVF residual 32 B (2^16 centers) | 32 | 0.160 | 0.211 |
| IVF residual 32 B (2^18 centers) | 32 | 0.144 | 0.194 |
| IVF residual 32 B (2^20 centers) | 32 | 0.132 | 0.182 |

## Copy error ||v - v_hat||, MS MARCO

| copy | bytes | median error | p90 |
|---|---|---|---|
| IVF residual 8 B (2^16 centers) | 8 | 0.420 | 0.558 |
| PQ 16 B | 16 | 0.535 | 0.576 |
| IVF residual 16 B (2^14 centers) | 16 | 0.352 | 0.455 |
| IVF residual 16 B (2^16 centers) | 16 | 0.319 | 0.426 |
| IVF residual 16 B (2^18 centers) | 16 | 0.287 | 0.396 |
| IVF residual 16 B (2^20 centers) | 16 | 0.266 | 0.380 |
| PQ 32 B | 32 | 0.297 | 0.323 |
| IVF residual 32 B (2^14 centers) | 32 | 0.195 | 0.254 |
| IVF residual 32 B (2^16 centers) | 32 | 0.177 | 0.238 |
| IVF residual 32 B (2^18 centers) | 32 | 0.160 | 0.222 |
| IVF residual 32 B (2^20 centers) | 32 | 0.149 | 0.213 |

## Main table (median over queries; % of a linear scan; best so far = TA+PQ 32 B, 30.4% / 28.6%)

| method | LoTTE real | LoTTE total | LoTTE recall | MS MARCO real | MS MARCO total | MS MARCO recall |
|---|---|---|---|---|---|---|
| PQ 32 B | 4.0% | 30.4% → 30.5% | 100% | 2.2% | 28.6% → 28.7% | 100% |
| IVF residual 32 B (2^16 centers) + groups of 8 + smaller radii | 2.0% | 30.4% → 9.3% | 100% | 0.6% | 28.6% → 8.9% | 100% |
| IVF residual 16 B (2^18 centers) | 4.8% | 30.4% → 21.1% | 100% | 4.3% | 28.6% → 20.3% | 100% |
| PQ 32 B + groups of 8 | 3.7% | 30.4% → 10.5% | 100% | 1.8% | 28.6% → 9.8% | 100% |
| IVF residual 32 B (2^16 centers) + groups of 8 | 2.0% | 30.4% → 9.4% | 100% | 0.6% | 28.6% → 8.9% | 100% |

## All combinations, ranked by the sum of the two medians

| method | LoTTE total | MS MARCO total |
|---|---|---|
| IVF residual 32 B (2^16 centers) + groups of 8 + smaller radii | 9.3% | 8.9% |
| IVF residual 32 B (2^16 centers) + groups of 8 | 9.4% | 8.9% |
| IVF residual 32 B (2^14 centers) + groups of 8 + smaller radii | 9.5% | 9.0% |
| IVF residual 32 B (2^14 centers) + groups of 8 | 9.5% | 9.0% |
| IVF residual 32 B (2^18 centers) + groups of 8 + smaller radii | 9.9% | 9.2% |
| IVF residual 32 B (2^18 centers) + groups of 8 | 9.9% | 9.2% |
| IVF residual 32 B (2^16 centers) + groups of 4 + smaller radii | 9.8% | 9.4% |
| IVF residual 32 B (2^16 centers) + groups of 4 | 9.9% | 9.4% |
| IVF residual 32 B (2^14 centers) + groups of 4 + smaller radii | 9.9% | 9.5% |
| IVF residual 32 B (2^14 centers) + groups of 4 | 10.1% | 9.5% |
| IVF residual 16 B (2^18 centers) + groups of 8 + smaller radii | 10.2% | 9.9% |
| IVF residual 32 B (2^18 centers) + groups of 4 + smaller radii | 10.4% | 9.8% |
| IVF residual 32 B (2^16 centers) + groups of 16 + smaller radii | 10.1% | 10.0% |
| IVF residual 16 B (2^18 centers) + groups of 8 | 10.3% | 9.9% |
| IVF residual 32 B (2^16 centers) + groups of 16 | 10.2% | 10.0% |
| IVF residual 32 B (2^18 centers) + groups of 4 | 10.5% | 9.8% |
| PQ 32 B + groups of 8 + smaller radii | 10.5% | 9.8% |
| PQ 32 B + groups of 8 | 10.5% | 9.8% |
| IVF residual 32 B (2^14 centers) + groups of 16 + smaller radii | 10.2% | 10.2% |
| IVF residual 32 B (2^14 centers) + groups of 16 | 10.3% | 10.2% |
| IVF residual 16 B (2^18 centers) + groups of 16 + smaller radii | 10.5% | 10.3% |
| IVF residual 16 B (2^18 centers) + groups of 16 | 10.5% | 10.3% |
| PQ 32 B + groups of 4 + smaller radii | 10.8% | 10.2% |
| IVF residual 32 B (2^18 centers) + groups of 16 + smaller radii | 10.7% | 10.3% |
| IVF residual 32 B (2^18 centers) + groups of 16 | 10.7% | 10.3% |
| PQ 32 B + groups of 4 | 10.9% | 10.3% |
| IVF residual 16 B (2^20 centers) + groups of 8 + smaller radii | 11.2% | 10.1% |
| IVF residual 16 B (2^20 centers) + groups of 8 | 11.2% | 10.1% |
| IVF residual 16 B (2^20 centers) + groups of 16 + smaller radii | 11.3% | 10.3% |
| IVF residual 16 B (2^20 centers) + groups of 16 | 11.3% | 10.3% |
| IVF residual 16 B (2^18 centers) + groups of 4 + smaller radii | 11.0% | 10.7% |
| IVF residual 16 B (2^16 centers) + groups of 8 + smaller radii | 10.7% | 11.0% |
| IVF residual 16 B (2^16 centers) + groups of 8 | 10.7% | 11.0% |
| IVF residual 16 B (2^18 centers) + groups of 4 | 11.0% | 10.7% |
| IVF residual 32 B (2^20 centers) + groups of 8 + smaller radii | 11.8% | 10.4% |
| PQ 32 B + groups of 16 + smaller radii | 11.4% | 10.8% |
| IVF residual 16 B (2^16 centers) + groups of 4 + smaller radii | 11.0% | 11.2% |
| PQ 32 B + groups of 16 | 11.4% | 10.8% |
| IVF residual 32 B (2^20 centers) + groups of 8 | 11.9% | 10.4% |
| IVF residual 16 B (2^16 centers) + groups of 4 | 11.0% | 11.2% |

## Where the work goes, IVF residual 32 B (2^16 centers) + groups of 8 + smaller radii (mean over queries, % of a linear scan)

| dataset | HNSW+scoring | centers | group bounds | codes | tables | check | found docs | total | codes read |
|---|---|---|---|---|---|---|---|---|---|
| LoTTE | 1.79% | 0.16% | 2.35% | 5.24% | 0.001% | 0.43% | 0.400% | 10.4% | 18.6% |
| MS MARCO | 0.70% | 0.10% | 2.79% | 5.79% | 0.001% | 0.53% | 0.052% | 10.0% | 20.6% |

- LoTTE: median mean radius beta 0.8068, smaller 0.8067
- MS MARCO: median mean radius beta 0.8141, smaller 0.8139
