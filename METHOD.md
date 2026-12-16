# METHOD: exact multi-vector top-K search with a threshold algorithm, HNSW lists and compressed copies

This file explains the method in three stages. Each stage builds on the one before it:

| stage | code | what it adds | exact? |
|---|---|---|---|
| 1 | `src/hnsw_ta.py` | threshold algorithm on per-query-vector HNSW lists | no (HNSW can miss vectors) |
| 2 | `src/pq_check.py` | a check with product-quantization (PQ) copies of all vectors | yes |
| 3 | `src/ta_state.py`, `src/ivf_check.py` | IVF residual copies and tiny groups, so the check reads far fewer copies | yes |

Numbers for every stage are in `RESULTS.md`; datasets in `DATASETS.md`.

---

## 1. Problem

- **Corpus:** `n` documents. Each document `D` is a set of vectors in R^128 (ColBERTv2, unit norm, one per token).
- **Query:** a set of 32 vectors `q_1 … q_32`.
- **Distance** (Chamfer style, Euclidean, not squared):

  ```
  ρ(q_j, D) = min_{v ∈ D} ‖q_j − v‖                  per query vector
  δ(q, D)   = (1/32) Σ_j ρ(q_j, D)                    query to document   (Eq. 1)
  ```

- **Goal:** the **exact** K documents with the smallest δ (K = 10, 100, 1000). Exact means recall 100% on every
  query, by proof, not by measurement.
- This is not ColBERT's MaxSim score. With unit vectors the nearest vector per query vector is the same, but the
  average of distances gives a different top-K. Ground truth is always computed with Eq. 1.
- **Baseline: linear scan.** Compute every query vector against every document vector: `32 × N` distances
  (N = number of document vectors). All costs below are a percentage of this.

## 2. Stage 1: the threshold algorithm on HNSW lists (`src/hnsw_ta.py`)

- One HNSW index (faiss `IndexHNSWSQ`, fp16, M = 32, efConstruction = 200) over **all document vectors**.
- For each query vector `q_j`, an HNSW search gives its closest vectors. Keeping only the first hit of each
  document gives a list of documents sorted by ρ(q_j, D). The 32 lists are the 32 columns of a table.
- **Threshold algorithm (Fagin's TA):** read the table one row at a time. Compute the exact δ of every new
  document. After row t, any document not seen yet has ρ(q_j, D) ≥ β_j(t), the row-t value of column j, so
  its δ ≥ T(t) = mean_j β_j(t). **Stop** when the K-th best exact δ found so far is ≤ T(t).
- Lists start at depth l = the smallest power of 2 ≥ K. If the algorithm does not stop within l rows, ask HNSW
  for lists of depth 2l and continue (cap 65,536, then a full scan).
- HNSW setting used everywhere: search effort = number of vectors asked for, never below 1,024 (`--f 1m1024`).
- **Why it is not exact:** the stop rule assumes the lists are complete up to row t. HNSW can miss a close
  vector, so a document can be closer than β_j to q_j and still be missing from the list. In practice recall is
  99.9%, but not 100%.
- This is the threshold algorithm of the original landmark idea, with each query vector as its own landmark.
  The original version, with fixed landmark points and precomputed sorted lists, is not part of this code (see
  "Earlier ideas" below).

### MaxSim variant (stage 1 only)

`hnsw_ta.py build/run --score maxsim` ranks documents by ColBERT's MaxSim instead of Eq. 1, written as a distance
so that every "smaller is better" rule of the code stays the same:

```
ρ(q_j, D) = 2 − max_{v ∈ D} ⟨q_j, v⟩               per query vector
δ(q, D)   = (1/32) Σ_j ρ(q_j, D) = 2 − MaxSim(q, D)/32
```

- δ is a decreasing function of MaxSim, so it ranks documents exactly as MaxSim does.
- All vectors have norm ≈ 1, so ⟨q_j, v⟩ ≤ ~1 and ρ stays positive; the clamps at zero stay valid.
- The index is `IndexHNSWSQ` with `METRIC_INNER_PRODUCT` (same M, efConstruction, training, fp16 storage). Its hits
  come in decreasing inner product, so the first hit of each document is still its best; the list value is 2 − ⟨q_j, v⟩.
  `hnsw_lists` asserts that the index metric matches the score.
- **The stop rule still holds.** Column j lists documents in increasing ρ(q_j, ·), so a document not seen in rows
  1 … t has ρ(q_j, D) ≥ β_j(t) for every j. Averaging over j: δ(q, D) ≥ mean_j β_j(t) = T(t). Nothing in the
  argument uses the form of ρ, only that δ is the mean of the 32 per-column values. (This assumes complete
  lists; with HNSW lists the caveat above applies unchanged.)
- Stages 2 and 3 are not changed: their bounds are Euclidean and they read the L2 index.

## 3. Stage 2: the exact check with PQ copies (`src/pq_check.py`)

After stage 1 stops at row t with radii β_j (row-t distances) and scored documents S:

1. **Offline:** a PQ copy of every document vector: B bytes (B pieces, 256 centers per piece), plus its error
   e(v) = ‖v − v̂‖ stored in fp16, rounded up.
2. **Check:** for every vector v of an unscored document and every q_j, a lower bound from the copy:
   `lb(v) = | ‖q_j − v̂‖ − e(v) | ≤ ‖q_j − v‖` (triangle inequality).
   If lb < β_j, compute the real distance (a "survivor"). If ‖q_j − v‖ < β_j, the document is "found" and gets
   scored.
3. **Answer:** the top-K of the scored and found documents.

**Why it is exact:** every other document has all its vectors at least β_j from q_j. So its δ is at least
mean_j β_j = T, and T ≥ the K-th best score at the stop.

All checks use a float safety margin EPS = 1e-3. Every run also counts **bound violations** (lb > real
distance) and **missed vectors** (inside the ball but skipped). Both must be 0.

## 4. Stage 3: IVF residual copies and tiny groups, top-10 only (`src/ta_state.py`, `src/ivf_check.py`)

In stage 2 almost all the cost is reading the copy of every vector (26.6% of a linear scan at 32 B). Stage 3
reads far fewer copies.

- **Saved TA state** (`ta_state.py ta` + `merge`): stage 1 for K = 10, once per dataset. Per query it saves
  the stop row, β_j, T, the scored documents, s10 (the 10th best exact score found) and the true top-10.
  `ta_state.py check` runs the plain PQ check from this state; this is the baseline that stage 3 beats.
- **IVF residual copies:** k-means centers c (2^14 … 2^20). Each vector is stored as the PQ code of its residual
  v − c(v). Same bytes, much smaller error (LoTTE 32 B: median error 0.27 plain, 0.16 with 2^16 centers), so
  the bound is tighter and fewer vectors survive.
- **Tiny groups:** inside each of the 2^16 clusters, k-means splits the vectors into groups of about 8. Each group
  stores a 32 B code of its unit direction û and the largest angle θ between û and a vector of the group. Angle
  bound for every vector of the group:
  `‖q − v‖² ≥ 2 ‖q‖ n_min (1 − cos(max(0, angle(q, û) − θ)))`, with n_min the smallest vector norm.
  If this is ≥ β_j, the whole group is skipped for q_j and its vector copies are never read. Whole clusters
  are skipped the same way.
- **Smaller radii:** r_j = β_j · s10 / mean(β). This is still exact, because a document with every vector ≥ r_j
  from q_j has δ ≥ mean(r) = s10 ≥ the 10th best score. In practice it barely helps: at the stop, s10 ≈ T.
- **Best setting:** residual 32 B, 2^16 centers, groups of 8, smaller radii.

**Note:** `ivf_check.py run` is a **measurement harness**, not a fast search engine. For every query it makes
one pass over all vectors, evaluates every combination (copy × radius × grouping) at once, and counts what an
index would read. Costs are counted operations, not wall-clock time.

## 5. How work is counted

Unit: one real 128-d distance (128 multiply-adds). A linear scan is 32 × N. Everything is counted, conservatively.

| item | cost |
|---|---|
| HNSW search | faiss's own distance count (`hnsw_stats.ndis`) |
| scoring a document exactly | 32 × its number of vectors |
| survivor (bound below the radius) | 1 per (vector, query vector) pair |
| plain PQ code of B bytes | **(B + 2)/128** per vector (B table reads, the 2-byte error, 1 comparison) |
| IVF residual code of B bytes | **(B + 4)/128** per vector (+2 bytes for the stored term ‖r̂‖² + 2⟨c, r̂⟩) |
| group bound | (32 + 6)/128 per group and query vector |
| centers | 1 per center and query vector |
| PQ lookup tables | 256 per table and query vector |

- **real** = HNSW + scoring + survivors + scoring found documents (real distances only).
- **total** = real + everything read from copies, groups, centers and tables. Results report the **median over
  queries** of total, as a % of a linear scan.
- Careful: a PQ code costs (B+2)/128 of a distance, not (B+2)/256. An earlier version used /256 and
  underestimated the cost of the copies by half.

## 6. Earlier ideas (code in `archive/`, not maintained)

- **Landmarks** (the original idea): fixed points p with precomputed lists of all documents sorted by distance to
  p; the bound ρ(q_j, D) ≥ [h(p, D) − ‖q_j − p‖]₊. Many landmark placements were tried (random, k-means, past
  queries, spread on the sphere, PCA, several per query vector). Using the query vector itself (stage 1) was best
  by far.
- **Exactness by clusters** (bounds from k-means cluster radii): exact but expensive. Replaced by the PQ check.
- **Louver index, paraboloid lifting, subspace TA, grouping probes:** checks for the same purpose. None beat the
  PQ check.
- **Per-document test on top of the PQ check** (skip a document if the mean of its lower bounds ≥ s10, with early
  stop and refine): 30.4% → 25.3% (LoTTE), 28.6% → 23.6% (MS MARCO). Beaten by stage 3.
