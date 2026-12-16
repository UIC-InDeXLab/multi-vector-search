"""Stage 1: threshold algorithm on per-query-vector HNSW lists (each query vector is its own landmark).
Approximate (HNSW can miss vectors); pq_check.py makes it exact. See METHOD.md, section 2.

Two subcommands:
  build  --emb DIR --index FILE --log FILE        build a faiss HNSW index over all document vectors
  run    --emb DIR --index FILE --out DIR --log FILE

For each query and each list source ("exact" = exact per-vector lists computed on the GPU; "hnsw_f{f}" = faiss HNSW
with efSearch = f × vectors requested; "hnsw_f{f}m{e}" = same but efSearch never below e), and each K:
  depth l = smallest power of 2 >= K; repeat:
     table = top-l documents of each of the 32 query vectors (column j sorted by distance to q_j)
     run the threshold algorithm row by row on the table (exact query distance for every newly seen document;
       threshold after row t = mean over columns of the row-t distance); stop at the first row where the K-th best
       exact distance <= threshold
     if it did not stop within l rows: every document in the table was scored; l *= 2 (cap LCAP -> full scan)
Writes results.csv (one row per query × source × K) and lists.csv (one row per query × source × depth).
The setting used by every later stage is --f 1m1024 (effort 1, efSearch never below 1,024).
--score maxsim (build and run; default l2): ColBERT's MaxSim as a distance, rho_j = 2 − max_v <q_j, v> and
delta = mean_j rho_j = 2 − MaxSim/32, with an inner-product HNSW index (METHOD.md §2, "MaxSim variant").
Stage 1 only: the later stages read the L2 index and their bounds are Euclidean.
"""
import argparse, json, os, sys, time

import faiss
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared.log import Log, fmt_eta
from shared.data import Corpus, load
from shared.ta import ta_cost

torch.backends.cuda.matmul.allow_tf32 = False
KS = [10, 100, 1000]
LCAP = 65536
DEV = os.environ.get("MVS_DEVICE", "cuda")   # MVS_DEVICE=cpu only for local tests
EFCAP = 1 << 18   # HNSW search effort cap: faiss search time grows ~quadratically with effort at this size;
                  # only touches lists deeper than 16,384 documents at effort factor 4


# ---------------------------------------------------------------- index build
def build(a):
    log = Log(a.log)
    faiss.omp_set_num_threads(a.threads)
    # Python's Ctrl-C hook makes faiss split deep searches into blocks of 1-2 queries -> ~2 cores used.
    # Clearing it lets one call use all threads (measured 10x faster).
    faiss.InterruptCallback.clear_instance()
    meta = json.load(open(f"{a.emb}/meta.json"))
    V = np.memmap(f"{a.emb}/doc_emb.f16", dtype=np.float16, mode="r").reshape(-1, 128)
    N = V.shape[0]
    log(f"STEP build HNSW | {a.emb}: {N:,} vectors | M={a.M} efConstruction={a.efc} fp16 storage | "
        f"{faiss.omp_get_max_threads()} threads | score {a.score} -> {a.index}")
    if a.score == "maxsim":                                             # inner products, largest first
        idx = faiss.IndexHNSWSQ(128, faiss.ScalarQuantizer.QT_fp16, a.M, faiss.METRIC_INNER_PRODUCT)
    else:
        idx = faiss.IndexHNSWSQ(128, faiss.ScalarQuantizer.QT_fp16, a.M)
    idx.hnsw.efConstruction = a.efc
    idx.train(np.asarray(V[:10000], dtype=np.float32))
    t0, step = time.time(), 1 << 20
    for s in range(0, N, step):
        idx.add(np.asarray(V[s:s + step], dtype=np.float32))
        done = min(s + step, N)
        el = time.time() - t0
        log(f"build: {done:,}/{N:,} vectors ({100 * done / N:.1f}%) | {done / el:,.0f} vec/s | "
            f"elapsed {fmt_eta(el)} | ETA {fmt_eta(el / done * (N - done))}")
    log(f"build: writing index ({fmt_eta(time.time() - t0)} to build)")
    os.makedirs(os.path.dirname(os.path.abspath(a.index)), exist_ok=True)
    faiss.write_index(idx, a.index)
    log(f"DONE build -> {a.index} ({os.path.getsize(a.index) / 2**30:.1f} GiB)")


# ---------------------------------------------------------------- lists
def hnsw_lists(idx, q, l, f, offs, efmin=0, score="l2"):
    """Top-l distinct documents for each of the 32 query vectors from the HNSW index.
    Returns docs [l, 32] int64, vals [l, 32] float32 (distance, not squared; for score "maxsim" 2 − inner
    product, from an inner-product index), ndis, vectors requested (max)."""
    want = faiss.METRIC_INNER_PRODUCT if score == "maxsim" else faiss.METRIC_L2
    assert idx.metric_type == want, f"index metric {idx.metric_type} does not match score {score!r}"
    docs = np.full((l, 32), -1, dtype=np.int64)
    vals = np.zeros((l, 32), dtype=np.float32)
    todo, kv, ndis, last = list(range(32)), 4 * l, 0, 0
    while todo:                       # ask for 4l vectors once (about 2l distinct documents); a column with fewer than
        idx.hnsw.efSearch = max(kv, efmin, min(f * kv, EFCAP))   # l documents is accepted as is (padded with its last distance). No retries:
                                      # a retry runs one big search per column on one core and was far too slow
        faiss.cvar.hnsw_stats.reset()
        D, I = idx.search(q[todo], kv)
        ndis += int(faiss.cvar.hnsw_stats.ndis)
        last, nxt = kv, []
        for r, j in enumerate(todo):
            ok = I[r] >= 0
            v, d = I[r][ok], D[r][ok]
            dc = np.searchsorted(offs, v, side="right")                 # vector id -> document id
            _, first = np.unique(dc, return_index=True)
            o = np.sort(first)                                          # first (closest) hit of each doc, in order
            if True:
                o = o[:l]
                docs[:len(o), j] = dc[o]
                vals[:len(o), j] = 2 - d[o] if score == "maxsim" else np.sqrt(np.maximum(d[o], 0))
                if len(o) < l:                                          # short column: repeat last value (still a
                    vals[len(o):, j] = vals[len(o) - 1, j]              # valid bound if the list were exact)
            else:
                nxt.append(j)
        todo = nxt
    return docs, vals, ndis, last


def exact_lists(rho, l):
    v, i = torch.topk(rho, min(l, rho.shape[0]), dim=0, largest=False, sorted=True)   # [l, 32]; all n rows if l > n
    return i.cpu().numpy().astype(np.int64), v.cpu().numpy()


# ---------------------------------------------------------------- threshold algorithm on a table
def ta_table(docs, vals, delta, K):
    """docs/vals [l, 32]; delta [n] numpy exact query distances.
    Returns (stopped, t, seen_docs) where seen_docs = documents in rows 1..t (all rows if not stopped)."""
    n = len(delta)
    l = docs.shape[0]
    T = vals.mean(1)                                                    # threshold after row t is T[t-1]
    flat = docs.ravel()                                                 # row-major: index // 32 = row - 1
    ok = flat >= 0
    u, fi = np.unique(flat[ok], return_index=True)
    first = np.nonzero(ok)[0][fi] // 32 + 1
    order = np.argsort(first, kind="stable")
    fs, u = first[order], u[order]
    d_arr = delta[u]

    def stops(t):
        c = int(np.searchsorted(fs, t, side="right"))
        if c == n:                                                      # every document seen
            return True
        return c >= K and np.partition(d_arr[:c], K - 1)[K - 1] <= T[t - 1]

    if not stops(l):
        return False, l, u
    lo, hi = 1, l
    while lo < hi:
        mid = (lo + hi) // 2
        if stops(mid):
            hi = mid
        else:
            lo = mid + 1
    return True, lo, u[:int(np.searchsorted(fs, lo, side="right"))]


# ---------------------------------------------------------------- run
def spec(src):
    """'hnsw_f2' -> (2, 0); 'hnsw_f1m1024' -> (1, 1024): effort factor and minimum efSearch."""
    f, _, e = src[len("hnsw_f"):].partition("m")
    return int(f), int(e or 0)


def run(a):
    os.makedirs(a.out, exist_ok=True)
    log = Log(a.log)
    dlog = Log(a.log.replace('.log', '_detail.log'))   # one line per list table built (fine-grained progress)
    faiss.omp_set_num_threads(a.threads)
    # Python's Ctrl-C hook makes faiss split deep searches into blocks of 1-2 queries -> ~2 cores used.
    # Clearing it lets one call use all threads (measured 10x faster).
    faiss.InterruptCallback.clear_instance()
    meta, V, lens, Q, qids, pids = load(a.emb, DEV)
    corpus = Corpus(V, lens)
    n, N = corpus.n, int(V.shape[0])
    lens_np = lens.cpu().numpy().astype(np.int64)
    offs = np.cumsum(lens_np)
    log(f"STEP load HNSW index {a.index}")
    t0 = time.time()
    idx = faiss.read_index(a.index)
    log(f"index loaded in {time.time() - t0:.0f}s ({idx.ntotal:,} vectors)")
    assert idx.ntotal == N
    fs_list = a.f.split(",")              # e.g. "1", "2", "1m1024" (effort 1, search effort >= 1024)
    sources = ["exact"] + [f"hnsw_f{f}" for f in fs_list]
    qsel = list(range(len(qids)))[:a.n_queries] if a.n_queries else list(range(len(qids)))
    linear = 32 * N
    log(f"STEP hnsw_ta | {a.emb}: n={n:,} docs, {N:,} vectors | {len(qsel)} queries | K {KS} | sources {sources} | "
        f"depth cap {LCAP} | score {a.score}")
    rows, lrows, mism, t0 = [], [], 0, time.time()
    for qn, qi in enumerate(qsel):
        q = Q[qi]
        rho = corpus.min_dist(q, a.score)                               # [n, 32] exact per-vector distances
        delta_t = rho.mean(1)
        delta = delta_t.cpu().numpy()
        true_kth = {K: float(np.partition(delta, K - 1)[K - 1]) for K in KS}
        ref, _ = ta_cost(delta_t, rho, torch.zeros(32, device=DEV), KS)  # stopping row on full exact lists
        qc = q.cpu().numpy().astype(np.float32)
        for src in sources:
            cache = {}

            def table(l):
                if l not in cache:
                    ts = time.time()
                    if src == "exact":
                        d_, v_ = exact_lists(rho, l)
                        nd, kv = 0, 0
                    else:
                        d_, v_, nd, kv = hnsw_lists(idx, qc, l, spec(src)[0], offs, efmin=spec(src)[1],
                                                     score=a.score)
                    cache[l] = (d_, v_, nd)
                    rec = np.nan
                    if src != "exact":
                        ex, _ = exact_lists(rho, l)
                        rec = np.mean([np.intersect1d(ex[:, j], d_[:, j]).size / len(ex) for j in range(32)])
                    lrows.append(dict(qid=int(qids[qi]), source=src, depth=l, list_recall=rec, hnsw_ndis=nd,
                                      max_vectors_requested=kv, seconds=time.time() - ts))
                    dlog(f"query {qn + 1}/{len(qsel)} | {src} | list depth {l:,} built in {time.time() - ts:.1f}s"
                         + ("" if src == "exact" else f" | HNSW distances {nd:,} | list recall {rec:.3f}"))
                return cache[l]

            for K in KS:
                l = 1 << (K - 1).bit_length()
                scored, ndis, rounds, stopped = set(), 0, 0, False
                while l <= LCAP:
                    d_, v_, nd = table(l)
                    ndis += nd
                    rounds += 1
                    stopped, t, seen = ta_table(d_, v_, delta, K)
                    scored.update(seen.tolist())
                    if stopped:
                        break
                    l *= 2
                if stopped:
                    sc = np.fromiter(scored, dtype=np.int64)
                    S, S_final = len(sc), len(seen)
                    got = np.partition(delta[sc], K - 1)[:K] if len(sc) > K else delta[sc]
                    kth = float(got.max())
                    recall = float((got <= true_kth[K] + 1e-6).sum()) / K
                    vec_scored = int(lens_np[sc].sum())
                else:                                                   # fall back to a full scan: exact answer
                    t, l, S, S_final, kth, recall, vec_scored = n, l // 2, n, n, true_kth[K], 1.0, N
                if src == "exact":
                    tr, Sr = ref[K]
                    if stopped and (t != tr or S_final != Sr):
                        mism += 1
                rows.append(dict(qid=int(qids[qi]), source=src, K=K, stopped=stopped, t=t, depth=l, rounds=rounds,
                                 S=S, S_final=S_final, t_frac=t / n, S_frac=S / n, S_final_frac=S_final / n,
                                 hnsw_ndis=ndis, hnsw_frac=ndis / linear, scoring_frac=32 * vec_scored / linear,
                                 work_frac=(ndis + 32 * vec_scored) / linear,
                                 recall=recall, all_correct=recall == 1.0,
                                 kth_ratio=kth / true_kth[K], ref_t=ref[K][0], ref_S=ref[K][1]))
        done = qn + 1
        if True:  # log every query
            el = time.time() - t0
            df = pd.DataFrame(rows)
            pd.DataFrame(lrows).to_csv(f"{a.out}/lists.csv", index=False)
            df.to_csv(f"{a.out}/results.csv", index=False)
            g = df[df.K == 10].groupby("source")
            s = " | ".join(f"{k}: docs {v.S_frac.median():.4f}, recall {v.recall.mean():.3f}" for k, v in g)
            secs = pd.DataFrame(lrows).groupby("source").seconds.sum() / done
            s += " | list-building s/query: " + ", ".join(f"{k} {v:.1f}" for k, v in secs.items())
            log(f"hnsw_ta queries: {done}/{len(qsel)} | {el / done:.1f}s/query | ETA {fmt_eta(el / done * (len(qsel) - done))}"
                f" | exact-list check mismatches {mism} | K=10 medians so far -> {s}")
    json.dump(dict(emb=a.emb, index=a.index, n=n, N=N, queries=len(qsel), KS=KS, LCAP=LCAP, f=fs_list,
                   mismatches=mism, score=a.score), open(f"{a.out}/run_meta.json", "w"), indent=1)
    log(f"DONE hnsw_ta -> {a.out}/results.csv (exact-list check mismatches: {mism})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run"])
    ap.add_argument("--emb", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out")
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--efc", type=int, default=200)
    ap.add_argument("--f", default="1,2,4")
    ap.add_argument("--n_queries", type=int, default=0)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--score", choices=["l2", "maxsim"], default="l2")   # maxsim: METHOD.md §2, "MaxSim variant"
    a = ap.parse_args()
    build(a) if a.cmd == "build" else run(a)
