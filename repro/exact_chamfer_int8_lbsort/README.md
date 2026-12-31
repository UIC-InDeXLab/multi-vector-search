# Exact Chamfer int8 IVF-PQ lbsort (`finali`)

Self-contained reproduction package for the **exact Chamfer** multi-vector top-K arm used in the
LoTTE lifestyle/dev latency comparison. It is an exact alternative to approximate MaxSim: recall@10
is 1.0 and the max score error is 1.79e-7 (identical to brute-force exact Chamfer), whereas the
default LEMUR MaxSim arm is ~91.4% recall@10.

Relative to the **exact brute-force Chamfer flat scan** (the correct exact baseline), this arm is
**2–3× faster** on median/mean latency at 32–96 threads (see table below). It is slower than
approximate LEMUR MaxSim, because those are different objectives (exact Chamfer vs approximate
MaxSim), not because it is slower than exact search.

## What it does

For each query the 32 token-vector streams are rank-contracted with the int8 IVF-PQ **Cauchy-only**
lower bound:

1. **Sample pass** — pick a per-stream threshold `T_j` so that about `--lbsort-target` (500k) rows qualify.
2. **LB pass** — decode one 128-dim int8 VNNI block (16 rows) and, for all 32 streams, compute the
   Cauchy lower bound on `||q - v||^2`; materialize rows with `key^2 < T_j`, bucketed by the float
   bits of `key^2`.
3. **Emission** — lazily sort buckets, exact-score candidates in key order (8-ary packed min-heap),
   and emit the exact top passages under the rank contract with a TA stop. Blocked streams are
   resolved by an exact extension pass over the band `[T_j, T_j')`.

`finali` layers these optimizations on the int8 bound (all exactness-preserving):

- fused FMA Cauchy bound with **packed per-row constants** (`int8_kernel.h`, `INT8_PACKED_ROWS`);
- hand-written **EVEX `{1to16}` memory-broadcast VNNI dot loop**;
- vectorized compact materialization (masked `compressstoreu`);
- active-stream gating for extension passes (EVEX grouped kernel gated to `<=32` threads);
- no per-bucket `Clock` timing on the hot sort path (`-DR9_NO_SORT_TIMER`);
- **8-ary packed min-heap** for the document-stream emission (`-DR9_DARY_HEAP -DR9_DARY_ARITY=8`);
- **bulk-synchronous parallel emission** at `>=32` threads (`-DR9_PARALLEL_EMIT`).

## Files

- `emission_kernel_konly.cpp` — benchmark harness (`finali`); includes the flat scan and the
  `ta_ivfpq_int8c_lbsort_m0_doc` arm plus diagnostics.
- `int8_kernel.h` — int8 IVF-PQ index layout, conservative Cauchy/norm-aware bounds, the VNNI dot
  kernels, and the EVEX active-stream extension kernel.
- `build_int8_index.cpp` — offline int8 index builder (quantized 128-dim int8 + per-row metadata).
- `hnswlib/` — vendored headers needed by the harness's HNSW-TA comparison arms.
- `run_full417.sbatch` — generic same-node template: runs `flat_scan` vs the lbsort arm at 8/32/64/96
  threads with a `KERN_DUMP` exactness check at 8t. Edit `ROOT` and `ACCOUNT` before submitting.
- `results.tsv` — measured full-417 summary (`finali` vs the `finalh` control).

## Build

Both binaries are single-file C++17 (GCC, `-march=native` for AVX-512/VNNI):

```bash
# benchmark harness (finali)
g++ -O3 -march=native -fopenmp -std=c++17 -DINT8_PACKED_ROWS=1 \
    -DR9_NO_SORT_TIMER -DR9_DARY_HEAP -DR9_DARY_ARITY=8 -DR9_PARALLEL_EMIT \
    -I . emission_kernel_konly.cpp -o emission_finali

# int8 index builder
g++ -O3 -march=native -fopenmp -std=c++17 -I . build_int8_index.cpp -o build_int8_index
```

## Data and index

Inputs (see `DATASETS.md` for how to obtain LoTTE lifestyle/dev):

- `base.fbin` — int32 n, int32 dim, then `n * 128` float32 token vectors.
- `queries.fbin` — int32 rows, int32 dim, then `rows * 32 * 128` float32 (32 query vectors/query).
- `ivf_raw/` — coarse IVF assignment/metadata produced by the pipeline.
- ground-truth passages/scores (for recall/score-error reporting).

Build the int8 index once:

```bash
./build_int8_index base.fbin ivf_raw out_int8_dir
# writes out_int8_dir/int8_x_u8.bin (128 B/row) and out_int8_dir/int8_meta.f32 (12 B/row)
```

## Run

```bash
OMP_NUM_THREADS=96 OMP_PROC_BIND=spread OMP_PLACES=cores OMP_WAIT_POLICY=active \
./emission_finali \
  --directory /path/to/data/root --ivf-dir ivf_raw --int8-dir out_int8_dir \
  --k 10 --ivfpq-tight-bound \
  --lbsort-target 500000 --lbsort-sample-stride 512 --lbsort-extension-factor 4.0 \
  --ta-row-batch 64 \
  --methods ta_ivfpq_int8c_lbsort_m0_doc__b18d4e8e12k3 \
  --query-ids "$(seq -s, 0 416)" --warmup-queries 1 --output out.tsv
```

`KERN_DUMP=1` emits per-query top-K `(passage, score)` lines to stderr for the exactness check.
`--directory` defaults to `.` (the data/index root), so the flags above can be relative when the
harness is run from that root; see `run_full417.sbatch` for the full same-node sweep.

## Results (full 417, K=10, exact Chamfer)

Same-node control = `finalh` (the Round-8 build). Two reps pooled per thread count (`results.tsv`).

| T | finalh med/mean ms | finali med/mean ms | Δ median / mean | finali p90 / p99 | QPS |
|---:|---:|---:|---:|---:|---:|
| 8 | 122.71 / 147.49 | **117.44 / 137.50** | −4.3% / −6.8% | 209.7 / 380.2 | 7.27 |
| 32 | 54.00 / 69.57 | **44.57 / 56.30** | −17.5% / −19.1% | 100.4 / 184.3 | 17.76 |
| 64 | 43.88 / 59.16 | **34.92 / 46.35** | −20.4% / −21.7% | 91.1 / 173.7 | 21.58 |
| 96 | 42.04 / 56.91 | **33.78 / 45.70** | −19.7% / −19.7% | 90.0 / 184.3 | 21.88 |

Versus the **exact flat scan** (brute-force exact Chamfer, full 417, same nodes):

| T | exact flat scan med/mean ms | finali med/mean ms | speedup med / mean |
|---:|---:|---:|---:|
| 8 | 238.2 / 241.4 | 117.4 / 137.5 | 2.03× / 1.76× |
| 32 | 125.8 / 126.0 | 44.6 / 56.3 | 2.82× / 2.24× |
| 96 | 102.7 / 101.7 | 33.8 / 45.7 | 3.04× / 2.23× |

## Exactness

- recall 1.0 on 417/417 queries; max score error 1.79e-7 (identical to exact flat scan).
- `KERN_DUMP` top-10 identical to control on 417/417 at 8t and 96t.
- emitted rows, stop rows, list lengths, searches, extension passes/streams unchanged vs `finalh`.
- BSP pre-scoring intentionally raises `popped`/`units_exact` by ~17% mean and shifts
  `materialized_mean` on 2 queries (secondary work metrics only; outputs unchanged).
- Work (vs a 32-stream linear scan): median ~29.7%, mean ~35.5% at target 500k (the mean rises with
  extension passes).

## Notes

- Hardware assumptions: AMD Zen5 with AVX-512/VNNI (`-march=native`), whole-node allocations,
  `OMP_PROC_BIND=spread` across NUMA nodes. 192 threads is bimodal/unstable and not recommended.
- The anchor-stream bound (`g<N>` tag) was explored to cut the 8t dot volume and **rejected**:
  it is exact but the looser bound explodes extension/emission, so it is not part of this package.
