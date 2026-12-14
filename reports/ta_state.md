# Stage 3a: TA + plain PQ check, top-10, from the saved TA state

Work vs linear scan (median over queries); real = HNSW + scoring + check distances + found documents; total = real + codes pass ((B+2)/128 per code). Old = stage 2 run (same method, earlier HNSW build).

## LoTTE (417 queries) | bound violations 0, missed 0 | median threshold T 0.8068, median s10 0.8067

| method | real | total | recall | queries exact |
|---|---|---|---|---|
| plain HNSW, not exact | 1.4% | 1.4% | 99.93% | 99.8% |
| TA+PQ, 8 B | 80.2% | 88.1% | 100.00% | 100.0% |
| TA+PQ, 16 B | 38.5% | 52.6% | 100.00% | 100.0% |
| TA+PQ, 32 B | 3.8% | 30.4% | 100.00% | 100.0% |
| TA+PQ, 64 B | 1.6% | 53.2% | 100.00% | 100.0% |

PQ 32 B vs the stage 2 run: total 30.4% → 30.4%, real 3.8% → 3.8%

Mean breakdown (PQ 32 B): hnsw 0.14%, scoring 1.65%, codes 26.56%, check 3.94%, found 0.41%, total 32.70%

## MS MARCO (1000 queries) | bound violations 0, missed 0 | median threshold T 0.8141, median s10 0.8139

| method | real | total | recall | queries exact |
|---|---|---|---|---|
| plain HNSW, not exact | 0.39% | 0.39% | 99.95% | 99.5% |
| TA+PQ, 8 B | 94.5% | 102.3% | 100.00% | 100.0% |
| TA+PQ, 16 B | 50.6% | 64.6% | 100.00% | 100.0% |
| TA+PQ, 32 B | 2.0% | 28.6% | 100.00% | 100.0% |
| TA+PQ, 64 B | 0.43% | 52.0% | 100.00% | 100.0% |

PQ 32 B vs the stage 2 run: total 28.6% → 28.6%, real 2.0% → 2.0%

Mean breakdown (PQ 32 B): hnsw 0.10%, scoring 0.60%, codes 26.56%, check 4.62%, found 0.05%, total 31.94%

