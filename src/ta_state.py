"""Stage 3a: the saved TA state for the exact top-10 (start of ivf_check.py), and the plain PQ baseline from it.
See METHOD.md, section 4.

  ta    --emb DIR --index FILE --out DIR --log FILE   threshold algorithm (TA) on HNSW lists, K = 10, all queries;
                                                       saves the TA state (resumable, one part file per query)
  merge --out DIR                                      parts -> OUT/ta_state.npz
  check --emb DIR --codes DIR --state FILE --out DIR --log FILE
                                                       PQ 8/16/32/64 check from the saved state (corrected count)

TA state (ta_state.npz), per query i (Q queries):
  qid[i], stopped[i], t[i] (stop row), beta[i, 32] (row-t distance of each column = radius of q_j),
  T[i] = mean(beta[i]) (threshold at the stop), s10[i] (10th best exact score among the scored documents; <= T[i]),
  hnsw_ndis[i] (HNSW distance computations), scored_vecs[i] (vectors in the scored documents),
  scored: doc ids of the scored documents, concatenated; scored_ptr[i]:scored_ptr[i+1] are those of query i,
  true_ids[i, 10], true_dist[i, 10] (true top-10 by Eq. 1, exact GPU pass, not counted as work),
  N (vectors), n (documents).
Work, 1 = one real 128-d distance, linear scan = 32 N:
  HNSW = hnsw_ndis; scoring = 32 * scored_vecs; check = one distance per survivor (vector, query vector) pair;
  found = 32 * vectors of the documents found by the check; codes = 32 N * (B+2)/128 + 32 * 256 (lookup tables).
"""
import argparse, glob, os, sys, time

import faiss
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared.log import Log, fmt_eta
from shared.data import load_emb
from hnsw_ta import hnsw_lists, ta_table, LCAP
from pq_check import PQ, EPS, EFMIN

torch.backends.cuda.matmul.allow_tf32 = False
K = 10
PQ_MS = [8, 16, 32, 64]
ERR_BYTES = 2
DEV = os.environ.get("MVS_DEVICE", "cuda")   # MVS_DEVICE=cpu only for local tests


def doc_chunks(lens_np, step=1 << 20):
    offs0 = np.concatenate([[0], np.cumsum(lens_np.astype(np.int64))])
    n, d0, out = len(lens_np), 0, []
    while d0 < n:
        d1 = max(int(np.searchsorted(offs0, offs0[d0] + step, side="right")) - 1, d0 + 1)
        out.append((d0, d1, int(offs0[d0]), int(offs0[d1])))
        d0 = d1
    return offs0, out


class Vecs:
    """Document vectors on the GPU if they fit, else pinned host memory; squared norms on the GPU."""

    def __init__(self, V, lens_np, log):
        free = torch.cuda.mem_get_info()[0] if DEV == "cuda" else float("inf")
        self.gpu = free > V.nbytes + (12 << 30)
        log(f"load vectors ({V.nbytes / 2**30:.1f} GiB) -> {'GPU' if self.gpu else 'pinned host memory'}")
        t = torch.from_numpy(np.ascontiguousarray(V))
        self.V = t.to(DEV) if self.gpu else t.pin_memory()
        self.offs0, self.dch = doc_chunks(lens_np)
        self.lens = torch.from_numpy(lens_np.astype(np.int64)).to(DEV)
        self.N = V.shape[0]
        self.vn = torch.empty(self.N, device=DEV)
        for _, _, v0, v1 in self.dch:
            self.vn[v0:v1] = (self.chunk(v0, v1) ** 2).sum(1)

    def chunk(self, v0, v1):
        return self.V[v0:v1].to(DEV, non_blocking=True).float()

    def dist(self, v0, v1, q, qsq):                        # [v1-v0, 32] real distances
        return (self.vn[v0:v1, None] + qsq[None] - 2 * (self.chunk(v0, v1) @ q.T)).clamp(min=0).sqrt()

    def delta(self, q, qsq):                               # exact Eq. 1 distance of every document
        n = len(self.lens)
        rho = torch.empty(n, 32, device=DEV)
        for d0, d1, v0, v1 in self.dch:
            D2 = (self.vn[v0:v1, None] + qsq[None] - 2 * (self.chunk(v0, v1) @ q.T))
            rho[d0:d1] = torch.segment_reduce(D2, "min", lengths=self.lens[d0:d1], axis=0)
        return rho.clamp_(min=0).sqrt_().mean(1)


# ---------------------------------------------------------------- TA, K = 10, save the state
def ta(a):
    os.makedirs(f"{a.out}/parts", exist_ok=True)
    log = Log(a.log)
    faiss.omp_set_num_threads(a.threads)
    faiss.InterruptCallback.clear_instance()
    V, lens_np, Q, qids = load_emb(a.emb)
    vec = Vecs(V, lens_np, log)
    offs = vec.offs0[1:]
    log(f"STEP load HNSW index {a.index}")
    t0 = time.time()
    idx = faiss.read_index(a.index)
    assert idx.ntotal == V.shape[0]
    log(f"index loaded in {time.time() - t0:.0f}s")
    qsel = list(range(len(qids)))[:a.n_queries] if a.n_queries else list(range(len(qids)))
    todo = [i for i in qsel if not os.path.exists(f"{a.out}/parts/{i:05d}.npz")]
    log(f"STEP TA top-10 | {len(lens_np):,} docs, {V.shape[0]:,} vectors | {len(qsel)} queries, "
        f"{len(qsel) - len(todo)} done (resuming), {len(todo)} to run")
    t0 = time.time()
    for k, qi in enumerate(todo):
        q = torch.from_numpy(Q[qi].astype(np.float32)).to(DEV)
        delta = vec.delta(q, (q ** 2).sum(1)).cpu().numpy()
        top = np.argsort(delta, kind="stable")[:K]
        qc = Q[qi].astype(np.float32)
        l, ndis, scored = 1 << (K - 1).bit_length(), 0, set()
        while l <= LCAP:
            d_, v_, nd = hnsw_lists(idx, qc, l, 1, offs, efmin=EFMIN)[:3]
            ndis += nd
            stopped, t, seen = ta_table(d_, v_, delta, K)
            scored.update(seen.tolist())
            if stopped:
                break
            l *= 2
        sc = np.fromiter(sorted(scored), dtype=np.int64)
        beta = v_[t - 1].astype(np.float32) if stopped else np.full(32, np.inf, np.float32)
        s10 = float(np.partition(delta[sc], K - 1)[K - 1]) if len(sc) >= K else np.inf
        np.savez(f"{a.out}/parts/{qi:05d}.npz", qid=int(qids[qi]), stopped=bool(stopped), t=int(t), beta=beta,
                 T=float(beta.mean()), s10=s10, hnsw_ndis=int(ndis), scored_vecs=int(lens_np[sc].sum()), scored=sc,
                 true_ids=top.astype(np.int64), true_dist=delta[top].astype(np.float32))
        el = time.time() - t0
        log(f"TA top-10: {k + 1}/{len(todo)} queries | {el / (k + 1):.1f}s/query | ETA "
            f"{fmt_eta(el / (k + 1) * (len(todo) - k - 1))} | stopped {stopped} row {t} | scored {len(sc):,} docs | "
            f"T {beta.mean():.4f} s10 {s10:.4f} | true 10th {delta[top[-1]]:.4f}")
    log("DONE TA")


def merge(a):
    fs = sorted(glob.glob(f"{a.out}/parts/*.npz"))
    P = [np.load(f) for f in fs]
    sc = [p["scored"] for p in P]
    meta = np.load(a.meta) if a.meta else None
    out = dict(qidx=np.array([int(os.path.basename(f)[:5]) for f in fs]),
               scored=np.concatenate(sc), scored_ptr=np.concatenate([[0], np.cumsum([len(s) for s in sc])]))
    for k in ["qid", "stopped", "t", "T", "s10", "hnsw_ndis", "scored_vecs"]:
        out[k] = np.array([p[k] for p in P])
    for k in ["beta", "true_ids", "true_dist"]:
        out[k] = np.stack([p[k] for p in P])
    V, lens_np, _, _ = load_emb(a.emb)
    out["N"], out["n"] = V.shape[0], len(lens_np)
    np.savez(f"{a.out}/ta_state.npz", **out)
    print(f"merged {len(fs)} queries -> {a.out}/ta_state.npz | stopped {out['stopped'].mean():.3f} | "
          f"median T {np.median(out['T']):.4f} s10 {np.median(out['s10']):.4f}")


def load_state(path):
    S = dict(np.load(path))
    S["scored_of"] = lambda i: S["scored"][S["scored_ptr"][i]:S["scored_ptr"][i + 1]]
    return S


# ---------------------------------------------------------------- PQ check from the saved state (baseline)
def check(a):
    os.makedirs(a.out, exist_ok=True)
    log = Log(a.log)
    V, lens_np, Q, qids = load_emb(a.emb)
    N, n = V.shape[0], len(lens_np)
    S = load_state(a.state)
    vec = Vecs(V, lens_np, log)
    doc_of = torch.repeat_interleave(torch.arange(n, device=DEV), vec.lens)
    pqs = [PQ(a.codes, m, DEV) for m in PQ_MS]
    res_f = f"{a.out}/results.csv"
    done_q = set(pd.read_csv(res_f).qid.unique()) if os.path.exists(res_f) else set()
    todo = [i for i in range(len(S["qid"])) if int(S["qid"][i]) not in done_q]
    linear = 32 * N
    log(f"STEP PQ check (baseline) | {N:,} vectors | PQ {PQ_MS} B | {len(S['qid'])} queries, {len(todo)} to run")
    t0 = time.time()
    for k, i in enumerate(todo):
        qi = int(S["qidx"][i])
        q = torch.from_numpy(Q[qi].astype(np.float32)).to(DEV)
        qsq = (q ** 2).sum(1)
        sc = S["scored_of"](i)
        hnsw_f, scor_f = S["hnsw_ndis"][i] / linear, 32 * int(S["scored_vecs"][i]) / linear
        recs = [dict(qid=int(S["qid"][i]), method="plain", stopped=bool(S["stopped"][i]), hnsw_frac=hnsw_f,
                     scoring_frac=scor_f, codes_frac=0.0, check_frac=0.0, found_frac=0.0, real_frac=hnsw_f + scor_f,
                     total_frac=hnsw_f + scor_f, found=0, viol=0, missed=0, recall=np.nan)]
        delta = vec.delta(q, qsq)
        tk = float(S["true_dist"][i][-1])

        def recall_of(cand):
            d = delta[torch.from_numpy(cand).to(DEV)].cpu().numpy()
            got = np.partition(d, K - 1)[:K] if len(d) > K else d
            return float((got <= tk + 1e-6).sum()) / K
        recs[0]["recall"] = recall_of(sc)
        if not S["stopped"][i]:                        # full scan fallback: exact, no check
            for m in PQ_MS:
                recs.append(dict(recs[0], method=f"pq{m}", recall=1.0))
        else:
            beta = torch.from_numpy(S["beta"][i]).to(DEV)
            scm = torch.zeros(n, dtype=torch.bool, device=DEV)
            scm[torch.from_numpy(sc).to(DEV)] = True
            found = torch.zeros(n, dtype=torch.bool, device=DEV)
            surv, viol, missed = {m: 0 for m in PQ_MS}, {m: 0 for m in PQ_MS}, {m: 0 for m in PQ_MS}
            for d0, d1, v0, v1 in vec.dch:
                D = vec.dist(v0, v1, q, qsq)
                uns = ~scm[doc_of[v0:v1]]
                ins = (D < beta[None] + EPS) & uns[:, None]
                found[doc_of[v0:v1][ins.any(1)]] = True
                for p in pqs:
                    lb = p.lb(v0, v1, q, qsq)
                    viol[p.m] += int((lb > D + EPS).sum())
                    sv = (lb < beta[None] + EPS) & uns[:, None]
                    surv[p.m] += int(sv.sum())
                    missed[p.m] += int((ins & ~sv).sum())
            fd = torch.nonzero(found).flatten().cpu().numpy()
            found_f = 32 * int(lens_np[fd].sum()) / linear
            rec = recall_of(np.concatenate([sc, fd]))
            for m in PQ_MS:
                codes_f = (m + ERR_BYTES) / 128 + 32 * 256 / linear
                real = hnsw_f + scor_f + surv[m] / linear + found_f
                recs.append(dict(recs[0], method=f"pq{m}", codes_frac=codes_f, check_frac=surv[m] / linear,
                                 found_frac=found_f, real_frac=real, total_frac=real + codes_f, found=len(fd),
                                 viol=viol[m], missed=missed[m], recall=rec))
        df = pd.DataFrame(recs)
        df.to_csv(res_f, mode="a", header=not os.path.exists(res_f), index=False)
        el = time.time() - t0
        r = df.set_index("method")
        log(f"PQ check: {k + 1}/{len(todo)} queries | {el / (k + 1):.1f}s/query | ETA "
            f"{fmt_eta(el / (k + 1) * (len(todo) - k - 1))} | total work: "
            + ", ".join(f"{mm} {r.loc[mm, 'total_frac']:.3f}" for mm in r.index)
            + f" | recall plain {r.loc['plain', 'recall']:.2f}, pq32 {r.loc['pq32', 'recall']:.2f}"
            + f" | violations {int(df.viol.sum())}, missed {int(df.missed.sum())}")
    log(f"DONE check -> {res_f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ta", "merge", "check"])
    ap.add_argument("--emb", required=True)
    ap.add_argument("--index")
    ap.add_argument("--codes")
    ap.add_argument("--state")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", default="/dev/null")
    ap.add_argument("--meta")
    ap.add_argument("--n_queries", type=int, default=0)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()
    {"ta": ta, "merge": merge, "check": check}[a.cmd](a)
