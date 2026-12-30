# LoTTE HNSW-TA fixed-L QPS–recall reproduction

Reproduces the presentation figure **"LoTTE lifestyle: QPS–recall, HNSW-TA vs LEMUR-L2"**
(`qps_recall_lemur_vs_hnsw_ta.png`). The blue curve is recomputed from the fixed-L HNSW-TA sweep;
the orange LEMUR-L2 points are measured constants documented below.

## What the HNSW-TA arm is (fixed L, not l-doubling)

Each point runs:

```
./src/chamfer_bench_v6 --methods hnsw_ta --k K --initial-list L --max-list L
```

- `L` = `--initial-list` = `--max-list` is the HNSW list length (`ef = L`), the number of top
  token vectors returned per query-vector list.
- Every query does **one** HNSW search per query vector at that fixed `L` (`searches == 1` in every
  TSV row). L never doubles.
- TA walks rows `0..L-1` of the 32 per-query-vector lists, scores each newly seen passage, and stops
  at row `r` if the exact K-th best Chamfer score is `<= mean_j d_j(r)`. If it does not stop by row
  `L-1`, it returns the capped top-K of passages seen in the 32 lists (`ta_stopped=0`).

The default `hnsw_ta` without `--max-list` (starts at 1024 and doubles until TA stops) is **not**
used here; neither is the per-query oracle list length.

## Data, index and timing

- LoTTE `lifestyle/dev`: 268,893 passages, 40,925,212 ColBERTv2 token vectors (128-d), 417 queries
  × 32 tokens; K=10 and K=100.
- HNSW index: hnswlib L2, `M=16`, `efConstruction=200`, over all 40,925,212 vectors (label = vector
  row), built with `/scratch/liming76/lotte_colbert/build_hnsw.py`; index
  `hnsw/lotte_hnsw_M16_efc200.bin`. Index build and data loading are outside query timing.
- Ground truth: exact Chamfer top-1000 in `bench/ground_truth_passages_top1000.i32` and
  `bench/ground_truth_scores_top1000.f32`.
- QPS = `1000 / mean(total_ms)` over all 417 queries; `total_ms` is the per-query `hnsw_ta` wall
  time (32 HNSW searches + TA scoring). 20 warmup queries per method. Single thread per process
  (`OMP_NUM_THREADS=1`).
- The reference sweep (job 3200852) ran **5 single-thread processes concurrently**, each pinned to a
  distinct core with `taskset -c`; high-L QPS is ~1.3x conservative for that reason. Recall is
  unaffected. Do not add `OMP_PLACES=cores` / `OMP_PROC_BIND=spread`: the first run (job 3200601)
  pinned all five workers to the same cores and was discarded.

## Build (Trillium)

Prerequisites in `/scratch/liming76/lotte_colbert` (override with `LOTTE_ROOT`):
`hnsw/lotte_base.fbin`, `hnsw/lotte_queries.fbin`, `hnsw/lotte_hnsw_M16_efc200.bin`,
`bench/passage_offsets.i64`, `bench/ground_truth_{passages,scores}_top1000.{i32,f32}`.
The `hnswlib/` headers and `chamfer_bench.cpp` (md5 `524f723aa54534653af25a44df5c261d`) are
included here.

```bash
module load gcc/14.3
cd repro/hnsw_ta_fixed_l_qps_recall
g++ -O3 -march=native -fopenmp -std=c++17 -I. \
    chamfer_bench.cpp -o $LOTTE_ROOT/src/chamfer_bench_v6
```

## Run and plot

```bash
cp repro/hnsw_ta_fixed_l_qps_recall/run_hnsw_ta_efsweep_fixed.sbatch $LOTTE_ROOT/
sbatch $LOTTE_ROOT/run_hnsw_ta_efsweep_fixed.sbatch   # ~3 min on a 192-core node
```

Outputs go to `$LOTTE_ROOT/results/lemur_region/k{K}_L{L}.tsv` and `.log` (12 tasks: K=10 L=16..1024;
K=100 L=64..1024). If your account/project differs, edit `#SBATCH --account` and `--output` in the
script. Then:

```bash
python3 repro/hnsw_ta_fixed_l_qps_recall/plot_qps_recall.py \
    --results-dir $LOTTE_ROOT/results/lemur_region --out-dir .
# -> qps_recall_lemur_vs_hnsw_ta.png (and .pdf)
```

`plot_qps_recall.py` needs only `pandas` and `matplotlib`. Compare its output with
[`expected/points.tsv`](expected/points.tsv) and the presentation figure.

## Expected HNSW-TA points (reference job 3200852; all 417 queries)

| K | L | recall@K | QPS | mean total ms |
|---:|---:|---:|---:|---:|
| 10 | 16 | 0.631894 | 442.84 | 2.258 |
| 10 | 32 | 0.754916 | 277.73 | 3.601 |
| 10 | 64 | 0.858993 | 152.47 | 6.559 |
| 10 | 128 | 0.925659 | 83.54 | 11.970 |
| 10 | 256 | 0.960192 | 49.90 | 20.042 |
| 10 | 512 | 0.988729 | 40.21 | 24.872 |
| 10 | 1024 | 0.997842 | 21.38 | 46.764 |
| 100 | 64 | 0.509712 | 173.40 | 5.767 |
| 100 | 128 | 0.669688 | 86.49 | 11.562 |
| 100 | 256 | 0.814556 | 52.93 | 18.893 |
| 100 | 512 | 0.919736 | 36.24 | 27.593 |
| 100 | 1024 | 0.974700 | 22.31 | 44.822 |

Recall and the deterministic TSV columns should match on the same index and ground truth; QPS is
wall-clock. A 2026-12-30 rerun from this package (job 3260279) matched recall and counters exactly
and QPS within 0.4–12% (high-L slower on that run). `expected/points.tsv` also includes
median/search/TA-scoring breakdown and `mean_searches=1.000`.

## Orange LEMUR-L2 points (fixed measured constants)

Same unsquared L2 Chamfer objective; LEMUR retrained with that target; single-thread timings.

- **Star:** measured Glass HNSW pipeline point, `k'=1000`, `ef=256` (`R=64`, `L=800`, `SQ8U`, IP):
  candidate recall = recall after exact L2 rerank **0.8887 @10 / 0.7839 @100**;
  feature MLP 0.245 ms + Glass search 3.045 ms + L2 rerank 14.806 ms = **18.096 ms → 55 QPS**.
- **Dashed upper bound:** rerank-only at `k'=1000 / 5000 / 50000`, using exact-MIPS candidates and
  ignoring candidate search and feature time (favours LEMUR): recall@10/@100 =
  0.9439/0.8373, 0.9823/0.9392, 0.99856/0.99573; rerank ms = 14.8, 73.8, 739 (50k is a linear
  extrapolation of the measured 100/1000/5000 times); the plotted QPS values are
  `1000 / rerank_ms` = 67.6, 13.6, 1.35.

These numbers are the measured constants hardcoded in `plot_qps_recall.py`.

## Files

- `chamfer_bench.cpp`, `hnswlib/` — canonical benchmark source and headers used for the sweep.
- `run_hnsw_ta_efsweep_fixed.sbatch` — fixed-L sweep test script.
- `plot_qps_recall.py` — presentation-figure plot script.
- `expected/points.tsv` — reference sweep points.
