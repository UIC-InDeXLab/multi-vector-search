"""Stage 2: exact top-K = HNSW threshold algorithm (hnsw_ta.py) + exact check with product-quantization (PQ) copies.
See METHOD.md, section 3. K = 10, 100, 1000; PQ sizes 8/16/32/64 bytes.

  build --emb DIR --codes DIR --log FILE      PQ copies (m bytes per vector, 256 centers per piece) + error per vector
  run   --emb DIR --index FILE --codes DIR --out DIR --log FILE

Per query and K:
  1. Threshold algorithm on HNSW lists (faiss HNSW, effort 1, minimum 1,024 = setting of the paper's HNSW table;
     code from hnsw_ta.py): stops at row t; S = scored documents; beta_j = row-t distance of column j.
  2. Check, for each PQ size: every vector v of an unscored document with lower bound
        lb(v) = | ‖q_j − v̂‖ − e(v) |  (<= ‖q_j − v‖, triangle inequality)
     below beta_j gets one real distance ("survivor"); if ‖q_j − v‖ < beta_j its document is scored ("found").
  3. Answer = top-K of the scored + found documents. Exact: every other document has all its vectors >= beta_j
     from q_j, so its distance is >= mean_j beta_j = threshold >= K-th best.
Recall is measured against the true top-K (full exact pass on the GPU, not counted as work).

Work, in vector-to-vector distances (linear scan = 32 × N):
  real  = HNSW search + scoring S + survivors + scoring the found documents
  total = real + pass over all copies: one code of B bytes costs (B + 2)/128 of a distance (B table reads, the
          2-byte error, one comparison; a real distance is 128 multiply-adds)
          + the per-query-vector lookup tables (256 × 128 numbers = 256 distances per query vector).
"""
import argparse, json, os, sys, time

import faiss
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared.log import Log, fmt_eta
from shared.data import load_emb
from hnsw_ta import hnsw_lists, ta_table, LCAP

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
KS = [10, 100, 1000]
PQ_MS = [8, 16, 32, 64]        # bytes per vector (pieces of 128/m numbers, 256 centers each)
ERR_BYTES = 2                  # stored error e(v) (fp16)
EPS = 1e-3                     # float safety margin: survivor if lb < beta + EPS; found if d < beta + EPS
EFMIN = 1024                   # HNSW search effort floor (setting hnsw_f1m1024 of hnsw_ta.py)
DEV = os.environ.get("MVS_DEVICE", "cuda")   # MVS_DEVICE=cpu only for local tests


def chunks(N, step):
    for s in range(0, N, step):
        yield s, min(s + step, N)


# ---------------------------------------------------------------- build PQ copies
def kmeans(X, m, iters, seed):
    g = torch.Generator(device=X.device).manual_seed(seed)
    C = X[torch.randperm(X.shape[0], generator=g, device=X.device)[:m]].clone()
    for _ in range(iters):
        a = torch.cdist(X, C).argmin(1)
        S = torch.zeros_like(C).index_add_(0, a, X)
        cnt = torch.bincount(a, minlength=m).float()
        empty = cnt == 0
        C = torch.where(empty[:, None], C, S / cnt.clamp(min=1)[:, None])
        if empty.any():
            C[empty] = X[torch.randint(0, X.shape[0], (int(empty.sum()),), device=X.device, generator=g)]
    return C


def build(a):
    os.makedirs(a.codes, exist_ok=True)
    log = Log(a.log)
    V, lens, Q, qids = load_emb(a.emb)
    N = V.shape[0]
    rng = np.random.default_rng(0)
    sidx = np.sort(rng.choice(N, size=min(a.train, N), replace=False))
    X = torch.from_numpy(np.asarray(V[sidx], dtype=np.float32)).to(DEV)
    log(f"STEP build PQ copies | {a.emb}: {N:,} vectors | sizes {PQ_MS} bytes | train sample {len(sidx):,}")
    for m in PQ_MS:
        name = f"pq{m}"
        if os.path.exists(f"{a.codes}/{name}.done"):
            log(f"{name}: already built")
            continue
        ds = 128 // m
        t0 = time.time()
        CB = torch.stack([kmeans(X[:, s * ds:(s + 1) * ds].contiguous(), 256, a.iters, 100 + s) for s in range(m)])
        np.save(f"{a.codes}/{name}_codebook.npy", CB.cpu().numpy())                 # [m, 256, ds]
        log(f"{name}: trained {m} codebooks x 256 centers ({ds} numbers each) in {time.time() - t0:.0f}s")
        out = {k: np.lib.format.open_memmap(f"{a.codes}/{name}_{k}.npy", mode="w+", dtype=dt, shape=sh)
               for k, dt, sh in [("codes", np.uint8, (N, m)), ("err", np.float32, (N,)), ("vhn", np.float32, (N,))]}
        t0, step = time.time(), 1 << 20
        ar = torch.arange(m, device=DEV)
        for s, e in chunks(N, step):
            Xc = torch.from_numpy(np.asarray(V[s:e], dtype=np.float32)).to(DEV)
            Xs = Xc.view(-1, m, ds)
            codes = torch.stack([torch.cdist(Xs[:, p], CB[p]).argmin(1) for p in range(m)], 1)   # [c, m]
            Vh = CB[ar, codes].reshape(-1, 128)
            # stored error rounded UP to fp16 (what a real index would keep in 2 bytes; rounding up keeps the
            # bound valid), then used as fp32
            err = (Xc - Vh).norm(dim=1)
            err16 = (err * (1 + 2 ** -10) + 1e-7).half().float()       # fp16 rounding is < 2^-11 relative
            assert bool((err16 >= err).all())
            out["codes"][s:e] = codes.to(torch.uint8).cpu().numpy()
            out["err"][s:e] = err16.cpu().numpy()
            out["vhn"][s:e] = (Vh ** 2).sum(1).cpu().numpy()
            if (e // step) % 8 == 0 or e == N:
                el = time.time() - t0
                log(f"{name}: encoded {e:,}/{N:,} vectors ({100 * e / N:.0f}%) | ETA {fmt_eta(el / e * (N - e))}")
        for o in out.values():
            o.flush()
        err = np.asarray(out["err"])
        st = dict(mean=float(err.mean()), median=float(np.median(err)), p90=float(np.percentile(err, 90)),
                  max=float(err.max()))
        json.dump(st, open(f"{a.codes}/{name}_errstats.json", "w"))
        log(f"{name}: DONE | error ‖v − v̂‖ mean {st['mean']:.4f} median {st['median']:.4f} p90 {st['p90']:.4f}")
        open(f"{a.codes}/{name}.done", "w").write("ok")
    log("DONE build PQ")


# ---------------------------------------------------------------- HNSW build with checkpoints (spot VMs)
def build_hnsw(a):
    """Same index as hnsw_ta.py build (IndexHNSWSQ fp16, M=32, efC=200), but writes a checkpoint every
    --ckpt vectors and resumes from it after a preemption."""
    log = Log(a.log)
    faiss.omp_set_num_threads(a.threads)
    faiss.InterruptCallback.clear_instance()
    V = np.memmap(f"{a.emb}/doc_emb.f16", dtype=np.float16, mode="r").reshape(-1, 128)
    N = V.shape[0]
    part = a.index + ".partial"
    if os.path.exists(part):
        idx = faiss.read_index(part)
        log(f"STEP build HNSW (resume) | {idx.ntotal:,}/{N:,} vectors already in {part}")
    else:
        idx = faiss.IndexHNSWSQ(128, faiss.ScalarQuantizer.QT_fp16, 32)
        idx.hnsw.efConstruction = 200
        idx.train(np.asarray(V[:10000], dtype=np.float32))
        log(f"STEP build HNSW | {N:,} vectors | M=32 efConstruction=200 fp16 | {faiss.omp_get_max_threads()} threads")
    t0, s0, step = time.time(), idx.ntotal, 1 << 20
    for s in range(s0, N, step):
        idx.add(np.asarray(V[s:s + step], dtype=np.float32))
        done = idx.ntotal
        el = time.time() - t0
        log(f"build: {done:,}/{N:,} vectors ({100 * done / N:.1f}%) | {(done - s0) / el:,.0f} vec/s | "
            f"elapsed {fmt_eta(el)} | ETA {fmt_eta(el / (done - s0) * (N - done))}")
        if done < N and (done // step) % max(1, a.ckpt // step) == 0:
            tw = time.time()
            faiss.write_index(idx, part + ".tmp")
            os.replace(part + ".tmp", part)
            log(f"checkpoint written at {done:,} vectors ({time.time() - tw:.0f}s)")
    faiss.write_index(idx, a.index)
    if os.path.exists(part):
        os.remove(part)
    log(f"DONE build -> {a.index} ({os.path.getsize(a.index) / 2**30:.1f} GiB)")


# ---------------------------------------------------------------- run
class PQ:
    def __init__(self, cdir, m, dev):
        L = lambda k: torch.from_numpy(np.load(f"{cdir}/pq{m}_{k}.npy")).to(dev)
        self.m, self.CB, self.codes, self.err, self.vhn = m, L("codebook").float(), L("codes"), L("err"), L("vhn")
        self.ar = torch.arange(m, device=dev)

    def lb(self, s, e, q, qn):
        Vh = self.CB[self.ar, self.codes[s:e].long()].reshape(-1, 128)
        d = (self.vhn[s:e, None] + qn[None] - 2 * (Vh @ q.T)).clamp(min=0).sqrt()
        return (d - self.err[s:e, None]).abs()


def run(a):
    os.makedirs(a.out, exist_ok=True)
    log = Log(a.log)
    faiss.omp_set_num_threads(a.threads)
    faiss.InterruptCallback.clear_instance()
    V, lens_np, Q, qids = load_emb(a.emb)
    N, n = V.shape[0], len(lens_np)
    lens = torch.from_numpy(lens_np.astype(np.int64)).to(DEV)
    offs0 = np.concatenate([[0], np.cumsum(lens_np.astype(np.int64))])
    offs = offs0[1:]                                                   # for hnsw_lists (vector id -> doc id)
    doc_of = torch.repeat_interleave(torch.arange(n, device=DEV), lens)
    pqs = [PQ(a.codes, m, DEV) for m in PQ_MS]
    free = torch.cuda.mem_get_info()[0] if DEV == "cuda" else float("inf")
    vgpu = a.vgpu if a.vgpu >= 0 else int(free > V.nbytes + (4 << 30))
    log(f"STEP load vectors ({V.nbytes / 2**30:.1f} GiB) -> {'GPU' if vgpu else 'pinned host memory'}")
    Vt = torch.from_numpy(np.ascontiguousarray(V))
    Vt = Vt.to(DEV) if vgpu else Vt.pin_memory()
    dch, d0 = [], 0                                                    # document-aligned chunks, ~2^20 vectors
    while d0 < n:
        d1 = max(int(np.searchsorted(offs0, offs0[d0] + (1 << 20), side="right")) - 1, d0 + 1)
        dch.append((d0, d1, int(offs0[d0]), int(offs0[d1])))
        d0 = d1
    vchunk = lambda v0, v1: Vt[v0:v1].to(DEV, non_blocking=True).float()
    vn = torch.empty(N, device=DEV)
    for _, _, v0, v1 in dch:
        vn[v0:v1] = (vchunk(v0, v1) ** 2).sum(1)
    log(f"STEP load HNSW index {a.index}")
    t0 = time.time()
    idx = faiss.read_index(a.index)
    assert idx.ntotal == N
    log(f"index loaded in {time.time() - t0:.0f}s")

    res_f = f"{a.out}/results.csv"
    done_q = set(pd.read_csv(res_f).qid.unique()) if os.path.exists(res_f) else set()
    qsel = list(range(len(qids)))[:a.n_queries] if a.n_queries else list(range(len(qids)))
    todo = [i for i in qsel if int(qids[i]) not in done_q]
    linear = 32 * N
    log(f"STEP pq_check run | {a.emb}: {n:,} docs, {N:,} vectors | PQ {PQ_MS} bytes | K {KS} | "
        f"{len(qsel)} queries, {len(qsel) - len(todo)} done (resuming), {len(todo)} to run")
    t0 = time.time()
    for qn_, qi in enumerate(todo):
        tq = time.time()
        q = torch.from_numpy(Q[qi].astype(np.float32)).to(DEV)
        qsq = (q ** 2).sum(1)
        # ---- ground truth (not counted as work): exact document distances
        rho = torch.empty(n, 32, device=DEV)
        for d0, d1, v0, v1 in dch:
            D2 = vn[v0:v1, None] + qsq[None] - 2 * (vchunk(v0, v1) @ q.T)
            rho[d0:d1] = torch.segment_reduce(D2, "min", lengths=lens[d0:d1], axis=0)
        delta_t = rho.clamp_(min=0).sqrt_().mean(1)
        delta = delta_t.cpu().numpy()
        true_kth = {K: float(np.partition(delta, K - 1)[K - 1]) for K in KS}
        t_gt = time.time() - tq
        # ---- step 1: threshold algorithm on HNSW lists (lists shared by all K)
        th = time.time()
        qc = Q[qi].astype(np.float32)
        cache = {}

        def table(l):
            if l not in cache:
                cache[l] = hnsw_lists(idx, qc, l, 1, offs, efmin=EFMIN)[:3]
            return cache[l]

        ta = {}
        for K in KS:
            l = 1 << (K - 1).bit_length()
            scored, ndis, stopped = set(), 0, False
            while l <= LCAP:
                d_, v_, nd = table(l)
                ndis += nd
                stopped, t, seen = ta_table(d_, v_, delta, K)
                scored.update(seen.tolist())
                if stopped:
                    break
                l *= 2
            sc = np.fromiter(scored, dtype=np.int64)
            beta = v_[t - 1].astype(np.float32) if stopped else None
            ta[K] = (stopped, t, sc, beta, ndis)
        t_hnsw = time.time() - th
        # ---- step 2: the check (all PQ sizes in one pass over the vectors)
        tc = time.time()
        scm, betas = {}, {}
        for K in KS:
            m_ = torch.zeros(n, dtype=torch.bool, device=DEV)
            m_[torch.from_numpy(ta[K][2]).to(DEV)] = True
            scm[K] = m_
            if ta[K][0]:
                betas[K] = torch.from_numpy(ta[K][3]).to(DEV)
        found = {K: torch.zeros(n, dtype=torch.bool, device=DEV) for K in betas}
        surv = {(m, K): 0 for m in PQ_MS for K in betas}
        viol = {m: 0 for m in PQ_MS}
        missed = {(m, K): 0 for m in PQ_MS for K in betas}            # inside the ball but bound said "skip"
        for d0, d1, v0, v1 in dch:
            D = (vn[v0:v1, None] + qsq[None] - 2 * (vchunk(v0, v1) @ q.T)).clamp(min=0).sqrt()
            dc = doc_of[v0:v1]
            uns = {K: ~scm[K][dc] for K in betas}
            ins = {}
            for K in betas:
                ins[K] = (D < betas[K][None] + EPS) & uns[K][:, None]
                found[K][dc[ins[K].any(1)]] = True
            for p in pqs:
                lb = p.lb(v0, v1, q, qsq)
                viol[p.m] += int((lb > D + EPS).sum())
                for K in betas:
                    sv = (lb < betas[K][None] + EPS) & uns[K][:, None]
                    surv[(p.m, K)] += int(sv.sum())
                    missed[(p.m, K)] += int((ins[K] & ~sv).sum())
        t_chk = time.time() - tc
        # ---- step 3: answers, recall, work
        recs = []
        for K in KS:
            stopped, t, sc, beta, ndis = ta[K]
            vec_sc = int(lens_np[sc].sum()) if stopped else N
            hnsw_f, scor_f = ndis / linear, 32 * vec_sc / linear

            def recall_of(cand):
                got = np.partition(delta[cand], K - 1)[:K] if len(cand) > K else delta[cand]
                return float((got <= true_kth[K] + 1e-6).sum()) / K

            base = dict(qid=int(qids[qi]), K=K, stopped=stopped, t=t, S=len(sc) if stopped else n,
                        S_frac=(len(sc) if stopped else n) / n, hnsw_frac=hnsw_f, scoring_frac=scor_f,
                        beta_median=float(np.median(beta)) if stopped else np.nan)
            rec_plain = recall_of(sc) if stopped else 1.0
            recs.append(dict(base, method="plain", surv=0, surv_frac=0.0, found=0, found_frac=0.0, copy_frac=0.0,
                             real_frac=hnsw_f + scor_f, total_frac=hnsw_f + scor_f, recall=rec_plain,
                             viol=0, missed=0))
            if stopped:
                fd = found[K].cpu().numpy()
                fd_idx = np.nonzero(fd)[0]
                found_f = 32 * int(lens_np[fd_idx].sum()) / linear
                rec = recall_of(np.concatenate([sc, fd_idx]))
            for m in PQ_MS:
                copy_f = (m + ERR_BYTES) / 128 + 256 / N
                if stopped:
                    sv = surv[(m, K)]
                    real = hnsw_f + scor_f + sv / linear + found_f
                    recs.append(dict(base, method=f"pq{m}", surv=sv, surv_frac=sv / linear, found=len(fd_idx),
                                     found_frac=found_f, copy_frac=copy_f, real_frac=real, total_frac=real + copy_f,
                                     recall=rec, viol=viol[m], missed=missed[(m, K)]))
                else:                                                  # fell back to a full scan: exact, no check
                    recs.append(dict(base, method=f"pq{m}", surv=0, surv_frac=0.0, found=0, found_frac=0.0,
                                     copy_frac=0.0, real_frac=hnsw_f + scor_f, total_frac=hnsw_f + scor_f,
                                     recall=1.0, viol=viol[m], missed=0))
        df = pd.DataFrame(recs)
        df.to_csv(res_f, mode="a", header=not os.path.exists(res_f), index=False)
        el = time.time() - t0
        k10 = df[df.K == 10].set_index("method")
        log(f"pq_check queries: {qn_ + 1}/{len(todo)} | {el / (qn_ + 1):.1f}s/query (truth {t_gt:.1f}, HNSW {t_hnsw:.1f}, "
            f"check {t_chk:.1f}) | ETA {fmt_eta(el / (qn_ + 1) * (len(todo) - qn_ - 1))} | K=10 total work: "
            + ", ".join(f"{mm} {k10.loc[mm, 'total_frac']:.3f}" for mm in k10.index)
            + f" | recall plain {k10.loc['plain', 'recall']:.2f}, checked {k10.loc[f'pq{PQ_MS[-1]}', 'recall']:.2f}"
            + f" | bound violations {sum(viol.values())}, missed {sum(missed.values())}")
    log(f"DONE pq_check -> {res_f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "hnsw", "run"])
    ap.add_argument("--emb", required=True)
    ap.add_argument("--codes", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--index")
    ap.add_argument("--out")
    ap.add_argument("--train", type=int, default=1 << 20)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--n_queries", type=int, default=0)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--vgpu", type=int, default=-1)       # -1: keep vectors on the GPU if they fit
    ap.add_argument("--ckpt", type=int, default=8 << 20)  # HNSW checkpoint every this many vectors
    a = ap.parse_args()
    {"build": build, "hnsw": build_hnsw, "run": run}[a.cmd](a)
