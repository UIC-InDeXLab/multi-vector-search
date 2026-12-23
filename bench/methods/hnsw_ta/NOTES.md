# HNSW-TA

Stage 1 of the team's exact multi-vector search, made into a benchmark method with real single-thread
latency. Their code (`src/hnsw_ta.py` of `iraklis07/multi-vector-search`, branch
`phase0`, commit `e44e580`, `--score maxsim`) is a measurement tool; this is our own engine on faiss and
NumPy, and their code is only the reference.

**Build:** one faiss HNSW index over every document vector (`IndexHNSWSQ`, `QT_fp16`, inner product,
`M` 32, `efConstruction` 200), in corpus order: vector id = position in the concatenated shards.

**Search, per query** (32 query vectors):

1. `l` = the smallest power of 2 ≥ k.
2. Each query vector searches HNSW. Keeping each document's first (best) hit turns its result into a
   list of documents sorted by that vector's best inner product with the document. The first `l` of
   each list are a column of an `l × 32` table of documents and inner products.
3. Threshold algorithm (Fagin's TA): read the table row by row and score every newly seen document
   exactly (MaxSim, on the index's own fp16 vectors). A document not seen by row t has MaxSim at most
   U(t) = Σ_j value(t, j). Stop when the k-th best exact score ≥ U(t), or when every document of the
   corpus has been seen.
4. Not stopped by row `l`: `l` doubles and the table restarts from row 1 (scores are kept, a document
   is never scored twice). Past `depth_cap` (65,536): every document is scored, exact answer.
5. Answer: the top k of all scored documents, by exact score.

The lists, the stop row, the documents scored and the answer are the reference's (tested, below).
Results are approximate only because HNSW can miss vectors, which makes a list's values wrong as bounds.

## Decisions

- **D1** Our own engine (`adapter.py`, Python on faiss and NumPy); no upstream code is installed. It
  reproduces the reference exactly: the same lists, stop row, scored documents and answer.
- **D2** MaxSim throughout: an inner-product index; lists hold inner products, largest first.
- **D3** One copy of the vectors: the index stores them in fp16 (`QT_fp16`, whose code *is* the fp16
  vector), and exact scoring reads a NumPy view of the index's storage
  (`faiss.rev_swig_ptr` on `downcast_index(index.storage).codes`, no copy; the test checks the address
  and the bits).
- **D4** No approximate knob: the stop rule is TA's, k-th best ≥ U(t).
- **D5** One HNSW search per search width, and the depth-l columns from its first 4 l hits only
  (step 2, below).

## Search details

- **Step 2, one search per width, the reference's lists.** HNSW returns its best results among the
  candidates its search width (`efSearch`) explores, and which candidates it explores doesn't depend on
  how many results are asked for. Checked on faiss 1.16: asking for e or e/4 results at `efSearch` e
  gives the same first e/4 results and the same distance count. The reference asks for 4 l hits at
  `efSearch` max(4 l, `ef_min`), once per depth (`hnsw_ta.py:84-87`). Ours searches at
  e = max(4 l, `ef_min`), asks for e hits and keeps them; it searches again only when 4 l exceeds e.
  Each round, the depth-l columns are rebuilt from the first 4 l of the kept hits (`table`), so they
  are exactly the reference's columns. At k10, `ef_min` 1024: widths 1,024, 2,048, 4,096, … instead of
  one search per depth 16, 32, …
- **Short columns.** When a column's 4 l hits hold fewer than l distinct documents (long documents),
  it is padded with its last value, as theirs (`:100-101`). Building columns from all e hits would
  give such a column real documents instead (a tighter bound). The first version did that, and on the
  ArguAna 500-document sample it differed from the reference in 183 of 402 query × k cases. It was
  dropped so the lists are exactly theirs.
- **Row by row.** The documents first seen in row t that have no score yet are scored in one batch;
  then the stop rule is checked at row t. So the scored set is exactly the reference's: every
  document of the earlier, shallower tables and of rows 1..t of the last one.
- **Stop rule over the table's documents, as theirs.** The running top k that is compared with U(t)
  holds the documents seen in rows 1..t of the current table. Documents scored in an earlier table
  but missing from this one still count for the answer (step 5), as in theirs.
- **Tests against the reference** (`test_hnsw_ta.py`): a port of their `hnsw_lists`, `ta_table` and
  the union of scored documents of their `run`, with exact distances by brute force. (a) Our lists, from
  one search per width, equal theirs from one search per depth, for every depth to 128, including
  short columns. (b) For k 1, 3 and 10 at `ef_min` 16 and 1024 (most queries need a second round), the
  stop, the stop row, the final depth, the set of scored documents and the answer are theirs. The same
  check on the ArguAna 500-document sample (201 queries × k 10 and 100): at `ef_min` 1024 all 402 cases
  are equal; at `ef_min` 16 one differs, query 1309 at k10. It stops at row 64 instead of 63, with the
  same scored documents and answer. That is a float tie: their k-th distance equals their threshold
  in float32 (they compare means of 2 − inner product), while our k-th MaxSim is 3e-6 below our sum of
  inner products.
- **Exact MaxSim of a batch:** the batch's vectors are gathered from the fp16 view with one index
  array, converted to float32, `S = q @ V.T`, `np.maximum.reduceat` per document, summed over the 32
  rows: the definition `Exact` uses (`src/mvrbench/testmethods.py`).
- **Per-query state:** exact scores live in an array of n float32 allocated at load (NaN = not
  scored), reset after each query for the documents it scored. That is n × 4 bytes once (~10 MB on
  LoTTE) instead of a fill of that size per query.
- **Full-scan fallback** (past `depth_cap`): the remaining documents are scored in batches of 8,192,
  so the score matrix stays small (32 × ~1M vectors on LoTTE).
- **Threads:** faiss's search uses OpenMP and reads `OMP_NUM_THREADS` (1 for
  timed searches); NumPy's BLAS reads `OPENBLAS_NUM_THREADS`.
- `faiss.InterruptCallback.clear_instance()` at build and load. With Python's Ctrl-C hook, faiss
  splits work into tiny blocks and runs ~10× slower (reference, `hnsw_ta.py:48`).

## Build details

- Training on the first `train_size` (10,000) vectors: `QT_fp16` learns nothing, but faiss requires
  the call. Vectors are added one shard at a time, converted to float32 in slices of 2^20. Each shard is
  dropped from the page cache after use. The index
  is written as `hnsw.faiss`, with a copy of `doclens.npy`.
- **Not bit-reproducible:** the graph's level assignment uses faiss's fixed seed, but a multi-threaded
  add inserts vectors concurrently, so two builds give different graphs. A one-thread build (the
  tests) is reproducible.
- `load` reads the whole file (as large as the index: 131 GiB on LoTTE) and then drops it from the
  page cache.

## Counters (`stats.py`)

`run` (the core that `search` calls) also returns per-query counters: documents and vectors scored,
HNSW distance computations (`faiss.cvar.hnsw_stats.ndis`), HNSW searches, stop row, final depth,
whether it stopped (or fell back), and the array of scored documents (`scored`, for the tests).
`python -m hnsw_ta.stats` runs it untimed over all queries and writes `stats.csv`, `run.trec` and
`meta.json`. Work = (HNSW distances + 32 × vectors scored) /
(32 × N), in 128-d distances (the reference's unit; a linear scan is 1).

## Local profile

ArguAna 500-document sample, k10, one thread: 64 ms per query, of which ~42 ms is the faiss search and
~18 ms exact scoring (~42 row batches per query; about half of it NumPy's fp16 → float32 conversion of
the gathered vectors).

## Upstream

| upstream | version | used for |
|---|---|---|
| [iraklis07/multi-vector-search](https://github.com/iraklis07/multi-vector-search) | `e44e580` (branch `phase0`), `src/hnsw_ta.py` | reference only: nothing is installed or imported |
| faiss-cpu | 1.16.0 (PyPI wheel; picks its AVX2 or AVX-512 code at run time) | HNSW index and search |
| numpy | 1.26.4 | everything else |
