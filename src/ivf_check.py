"""Stage 3b: IVF residual codes and tiny groups for the exact top-10, from the saved TA state (ta_state.py).
See METHOD.md, section 4. Best setting: residual 32 B, 2^16 centers, groups of 8, smaller radii.

  build --emb DIR --out DIR --log FILE [--cs 14,16,18] [--nd N]
        coarse k-means centers (sizes 2^cs), IVF residual PQ codes, plain PQ codes, tiny groups (8/16/32 vectors)
  run   --emb DIR --build DIR --state FILE --out DIR --log FILE [--nd N]
        every combination (copy x radius x grouping) for every query; exactness checks; work in distance units
  exact_state --emb DIR --out FILE --nd N --nq Q    (local tests only) TA on EXACT lists of a document subset

IVF residual codes: v = c(v) + r, PQ code of the residual r (B bytes, 256 centers per piece), error
  e(v) = ||v - v_hat|| (fp16, rounded up). ||q - v_hat||^2 = ||q - c||^2 + T(v) - 2 <q, r_hat>, with
  T(v) = ||r_hat||^2 + 2 <c, r_hat> stored per vector (fp16, +2 bytes) and <q, r_hat> from a table of 256 x B entries.
  Cost of one code: (B + 4)/128 of a distance (B lookups, T, error, compare). Distances q -> all C centers counted.
Tiny groups: inside each coarse cluster (2^cs[1] clusters), k-means into groups of ~g vectors. A group
  stores a PQ code (32 B) of its direction u (unit mean, decoded exactly), ||u_hat||, and theta = largest angle
  between u_hat and a vector of the group. Angle bound: angle(q, v) >= angle(q, u_hat) - theta, and
  ||q - v||^2 >= 2 ||q|| ||v|| (1 - cos angle(q, v)) >= 2 ||q|| n_min (1 - cos(max(0, angle(q,u_hat) - theta))).
  A group (or a whole coarse cluster, same bound with its exact center) whose bound is >= r_j + EPS is skipped for
  q_j: its codes are not read. Cost of one group bound: (32 + 6)/128 of a distance.
Radii: "beta" = r_j = beta_j (row-t distance); "small" = beta_j * s10 / mean(beta): still exact, because a
  document with every vector >= r_j from q_j has distance >= mean(r) = s10 >= the 10th best score.
Work (1 = one real 128-d distance; linear scan = 32 N); all are counted, conservatively:
  real  = HNSW + scoring (TA state) + check (one distance per surviving (vector, query vector) pair) + found docs
  total = real + center distances + group bounds + codes read + lookup tables (256 distances per table and q_j)
"""
import argparse, json, math, os, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared.log import Log, fmt_eta
from shared.data import load_emb
from pq_check import EPS
from hnsw_ta import ta_table

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEV = os.environ.get("MVS_DEVICE", "cuda")   # MVS_DEVICE=cpu only for local tests
K = 10
GS = [4, 8, 16, 32]        # group sizes (vectors per group, average)
BG = 32                    # bytes of the PQ code of a group direction
GROUP_COST = (BG + 6) / 128
GCS = ["none", "coarse"] + [f"g{g}" for g in GS]
RVS = ["beta", "small"]


def load_sub(emb, nd):
    V, lens, Q, qids = load_emb(emb)
    if nd:
        lens = lens[:nd]
        V = V[:int(lens.astype(np.int64).sum())]
    return V, lens, Q, qids


def code_cfgs(cs):
    """(name, log2 C (0 = plain PQ), bytes). Plain PQ 16/32 B; the second coarse size gets 8/16/32 B, the others 16/32 B."""
    out = [(f"pq{b}", 0, b) for b in (16, 32)]
    for i, lc in enumerate(cs):
        for b in ((8, 16, 32) if i == 1 else (16, 32)):
            out.append((f"res{lc}_{b}", lc, b))
    return out


def chunks(N, step):
    for s in range(0, N, step):
        yield s, min(s + step, N)


# ---------------------------------------------------------------- k-means
def assign(X, C):
    """Nearest center (fp16 matmul; any assignment is valid for exactness). X: [n, d] tensor (GPU or CPU)."""
    Ch, cn = C.half(), (C.float() ** 2).sum(1)
    out = torch.empty(X.shape[0], dtype=torch.int64, device=DEV)
    bs = max(256, min(1 << 16, (1 << 28) // C.shape[0]))
    for s, e in chunks(X.shape[0], bs):
        x = X[s:e].to(DEV).half()
        out[s:e] = (cn[None] - 2 * (x @ Ch.T).float()).argmin(1)
    return out


def kmeans(X, k, iters, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    C = X[torch.randperm(X.shape[0], generator=g, device=DEV)[:k]].float().clone()
    for _ in range(iters):
        a = assign(X, C)
        S = torch.zeros_like(C)
        for s, e in chunks(X.shape[0], 1 << 22):
            S.index_add_(0, a[s:e], X[s:e].float())
        cnt = torch.bincount(a, minlength=k).float()
        empty = cnt == 0
        C = torch.where(empty[:, None], C, S / cnt.clamp(min=1)[:, None])
        if empty.any():
            C[empty] = X[torch.randint(0, X.shape[0], (int(empty.sum()),), device=DEV, generator=g)].float()
    return C


def pq_train(R, B, iters, seed):
    ds = 128 // B
    return torch.stack([kmeans(R[:, p * ds:(p + 1) * ds].contiguous(), 256, iters, seed + p) for p in range(B)])


def pq_encode(R, CB):
    B, ds = CB.shape[0], 128 // CB.shape[0]
    return torch.stack([torch.cdist(R[:, p * ds:(p + 1) * ds], CB[p]).argmin(1) for p in range(B)], 1)


def pq_decode(codes, CB):
    B = CB.shape[0]
    return CB[torch.arange(B, device=DEV), codes.long()].reshape(codes.shape[0], 128)


def round_up16(x):
    x16 = (x * (1 + 2 ** -10) + 1e-7).half()
    assert bool((x16.float() >= x).all())
    return x16


def angles(X, U, xn=None, un=None):
    """angle between rows of X and U (same shape), float64 for accuracy."""
    X, U = X.double(), U.double()
    xn = X.norm(dim=1) if xn is None else xn.double()
    un = U.norm(dim=1) if un is None else un.double()
    return torch.arccos(((X * U).sum(1) / (xn * un)).clamp(-1, 1))


# ---------------------------------------------------------------- build
def build(a):
    os.makedirs(a.out, exist_ok=True)
    log = Log(a.log)
    V, lens, Q, qids = load_sub(a.emb, a.nd)
    N = V.shape[0]
    cs = [int(x) for x in a.cs.split(",")]
    log(f"STEP build | {a.emb}: {N:,} vectors, {len(lens):,} docs | coarse sizes 2^{cs} | groups {GS} in 2^{cs[1]} "
        f"clusters | copies {[c[0] for c in code_cfgs(cs)]}")
    Vg = torch.empty((N, 128), dtype=torch.float16, device=DEV)
    for s, e in chunks(N, 1 << 22):
        Vg[s:e] = torch.from_numpy(np.ascontiguousarray(V[s:e])).to(DEV)
    vnorm = torch.cat([Vg[s:e].float().norm(dim=1) for s, e in chunks(N, 1 << 22)])
    meta = dict(N=N, n=len(lens), nmin=float(vnorm.min()) * (1 - 1e-6), cs=cs, gc=cs[1], gs=GS, bg=BG)
    json.dump(meta, open(f"{a.out}/meta.json", "w"))
    gen = torch.Generator(device=DEV).manual_seed(0)
    # ---- coarse centers
    for lc in cs:
        f = f"{a.out}/coarse{lc}"
        if os.path.exists(f + ".done"):
            log(f"coarse 2^{lc}: already built")
            continue
        C, t0 = 1 << lc, time.time()
        ns = min(N, max(1 << 20, 32 * C), 1 << 23)
        X = Vg[torch.randperm(N, generator=gen, device=DEV)[:ns]].float()
        cent = kmeans(X, C, a.iters, 1 + lc)
        del X
        log(f"coarse 2^{lc}: trained on {ns:,} vectors in {time.time() - t0:.0f}s; assigning")
        cid = assign(Vg, cent)
        th = torch.zeros(C, dtype=torch.float64, device=DEV)
        for s, e in chunks(N, 1 << 22):
            th.scatter_reduce_(0, cid[s:e], angles(Vg[s:e], cent[cid[s:e]]), "amax")
        sizes = torch.bincount(cid, minlength=C)
        np.save(f"{f}_cent.npy", cent.cpu().numpy())
        np.save(f"{f}_cid.npy", cid.int().cpu().numpy())
        np.save(f"{f}_theta.npy", (th + 1e-6).float().cpu().numpy())
        np.save(f"{f}_size.npy", sizes.int().cpu().numpy())
        open(f + ".done", "w").write("ok")
        log(f"coarse 2^{lc}: DONE in {time.time() - t0:.0f}s | cluster size median {sizes.float().median():.0f} "
            f"max {int(sizes.max())} empty {int((sizes == 0).sum())} | angle radius median {th.median():.3f} rad")
    # ---- copies: plain PQ and IVF residual PQ
    stats = json.load(open(f"{a.out}/errstats.json")) if os.path.exists(f"{a.out}/errstats.json") else {}
    for name, lc, B in code_cfgs(cs):
        f = f"{a.out}/{name}"
        if os.path.exists(f + ".done"):
            log(f"{name}: already built")
            continue
        t0 = time.time()
        if lc:
            cent = torch.from_numpy(np.load(f"{a.out}/coarse{lc}_cent.npy")).to(DEV)
            cid = torch.from_numpy(np.load(f"{a.out}/coarse{lc}_cid.npy")).to(DEV).long()
        sidx = torch.randperm(N, generator=gen, device=DEV)[:min(N, 1 << 20)]
        R = Vg[sidx].float() - (cent[cid[sidx]] if lc else 0)
        CB = pq_train(R, B, a.iters, 100 + B)
        del R
        codes = torch.empty((N, B), dtype=torch.uint8, device=DEV)
        err = torch.empty(N, dtype=torch.float16, device=DEV)
        T = torch.empty(N, dtype=torch.float16 if lc else torch.float32, device=DEV)
        for s, e in chunks(N, 1 << 20):
            X = Vg[s:e].float()
            c = cent[cid[s:e]] if lc else torch.zeros_like(X)
            R = X - c
            cd = pq_encode(R, CB)
            Rh = pq_decode(cd, CB)
            codes[s:e] = cd.to(torch.uint8)
            err[s:e] = round_up16((R - Rh).norm(dim=1))
            T[s:e] = ((Rh ** 2).sum(1) + 2 * (c * Rh).sum(1)) if lc else (Rh ** 2).sum(1)
        ef = err.float()
        stats[name] = dict(B=B, coarse=(1 << lc) if lc else 0, mean=float(ef.mean()), median=float(ef.median()),
                           p90=float(torch.quantile(ef[torch.randperm(N, device=DEV)[:1 << 20]], 0.9)))
        np.save(f"{f}_cb.npy", CB.cpu().numpy())
        np.save(f"{f}_codes.npy", codes.cpu().numpy())
        np.save(f"{f}_err.npy", err.cpu().numpy())
        np.save(f"{f}_T.npy", T.cpu().numpy())
        json.dump(stats, open(f"{a.out}/errstats.json", "w"), indent=1)
        open(f + ".done", "w").write("ok")
        log(f"{name}: DONE in {time.time() - t0:.0f}s | error ||v - v_hat|| mean {stats[name]['mean']:.4f} "
            f"median {stats[name]['median']:.4f} p90 {stats[name]['p90']:.4f}")
        del codes, err, T
    # ---- tiny groups inside the coarse clusters of size 2^cs[1]
    gcl = cs[1]
    cid_np = np.load(f"{a.out}/coarse{gcl}_cid.npy").astype(np.int64)
    for g in GS:
        f = f"{a.out}/grp{g}"
        if os.path.exists(f + ".done"):
            log(f"groups of {g}: already built")
            continue
        build_groups(Vg, vnorm, cid_np, 1 << gcl, g, a.giters, 7 + g, f, log)
    log("DONE build")


def build_groups(Vg, vnorm, cid_np, C, g, iters, seed, f, log):
    t0 = time.time()
    N = Vg.shape[0]
    rs = np.random.default_rng(seed)
    order = np.lexsort((rs.random(N), cid_np))                       # by cluster, random inside a cluster
    counts = np.bincount(cid_np, minlength=C).astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)])[:-1]
    kc = -(-counts // g)
    goff = np.concatenate([[0], np.cumsum(kc)])
    order_t = torch.from_numpy(order).to(DEV)
    gid = torch.full((N,), -1, dtype=torch.int64, device=DEV)
    cl = np.argsort(-counts, kind="stable")
    cl = cl[counts[cl] > 0]
    i, nb = 0, 0
    while i < len(cl):
        smax, kmax = int(counts[cl[i]]), int(kc[cl[i]])
        b = max(1, min((1 << 28) // (smax * kmax), (1 << 27) // (smax * 128), len(cl) - i))
        bc = cl[i:i + b]
        i += b
        ar = np.arange(smax)
        valid = ar[None] < counts[bc][:, None]
        idx = np.where(valid, starts[bc][:, None] + ar[None], 0)
        vid = order_t[torch.from_numpy(idx).to(DEV)]
        X = Vg[vid].float()                                            # [b, smax, 128]
        vt = torch.from_numpy(valid).to(DEV)
        cmask = torch.arange(kmax, device=DEV)[None] < torch.from_numpy(kc[bc]).to(DEV)[:, None]
        Cc = X[:, :kmax].clone()
        base = (kmax + 1) * torch.arange(len(bc), device=DEV)[:, None]
        for it in range(iters + 1):
            d = (Cc ** 2).sum(-1)[:, None, :] - 2 * torch.bmm(X, Cc.transpose(1, 2))
            d.masked_fill_(~cmask[:, None, :], float("inf"))
            asg = d.argmin(-1)
            del d
            if it == iters:
                break
            slot = torch.where(vt, asg + base, base + kmax).reshape(-1)
            S = torch.zeros(len(bc) * (kmax + 1), 128, device=DEV).index_add_(0, slot, X.reshape(-1, 128))
            cnt = torch.bincount(slot, minlength=len(bc) * (kmax + 1)).float()
            S, cnt = S.view(len(bc), kmax + 1, 128)[:, :kmax], cnt.view(len(bc), kmax + 1)[:, :kmax]
            Cc = torch.where(cnt[..., None] > 0, S / cnt.clamp(min=1)[..., None], Cc)
        gl = torch.from_numpy(goff[bc]).to(DEV)[:, None] + asg
        gid[vid[vt]] = gl[vt]
        nb += 1
        if nb % 50 == 0:
            log(f"groups of {g}: clusters {i:,}/{len(cl):,} | {time.time() - t0:.0f}s")
    assert bool((gid >= 0).all())
    _, gid = torch.unique(gid, return_inverse=True)
    G = int(gid.max()) + 1
    cid_t = torch.from_numpy(cid_np).to(DEV)
    gco = torch.zeros(G, dtype=torch.int64, device=DEV).scatter_(0, gid, cid_t)
    gsize = torch.bincount(gid, minlength=G)
    del order_t, cid_t
    torch.cuda.empty_cache()
    U = torch.zeros(G, 128, device=DEV)                                # group sums -> unit directions, in place
    for s, e in chunks(N, 1 << 22):
        U.index_add_(0, gid[s:e], Vg[s:e].float())
    for s, e in chunks(G, 1 << 22):
        U[s:e] /= U[s:e].norm(dim=1, keepdim=True).clamp(min=1e-12)
    CB = pq_train(U[torch.randperm(G, device=DEV)[:min(G, 1 << 20)]], BG, 20, 300 + g)
    gcodes = torch.cat([pq_encode(U[s:e], CB).to(torch.uint8) for s, e in chunks(G, 1 << 20)])
    del U
    torch.cuda.empty_cache()
    unorm = torch.cat([pq_decode(gcodes[s:e], CB).norm(dim=1) for s, e in chunks(G, 1 << 20)])
    th = torch.zeros(G, dtype=torch.float64, device=DEV)
    for s, e in chunks(N, 1 << 21):
        gg = gid[s:e]
        th.scatter_reduce_(0, gg, angles(Vg[s:e], pq_decode(gcodes[gg], CB), vnorm[s:e], unorm[gg]), "amax")
    np.save(f"{f}_gid.npy", gid.int().cpu().numpy())
    np.save(f"{f}_coarse.npy", gco.int().cpu().numpy())
    np.save(f"{f}_size.npy", gsize.int().cpu().numpy())
    np.save(f"{f}_codes.npy", gcodes.cpu().numpy())
    np.save(f"{f}_cb.npy", CB.cpu().numpy())
    np.save(f"{f}_unorm.npy", unorm.cpu().numpy())
    np.save(f"{f}_theta.npy", (th + 1e-6).float().cpu().numpy())
    open(f + ".done", "w").write("ok")
    log(f"groups of {g}: DONE in {time.time() - t0:.0f}s | {G:,} groups (mean size {N / G:.1f}) | "
        f"angle radius median {th.median():.3f} rad, p90 {torch.quantile(th[:1 << 20].float(), .9):.3f}")


# ---------------------------------------------------------------- run
def angle_lb(ip, unorm, theta, qn, nmin):
    """[G, 32] lower bound on ||q_j - v|| for every v of the group (angle bound, see module doc)."""
    cosq = (ip / (unorm[:, None] * qn[None])).clamp(-1, 1)
    ang = (torch.arccos(cosq) - theta[:, None]).clamp(min=0)
    return (2 * qn[None] * nmin * (1 - torch.cos(ang))).clamp(min=0).sqrt()


def run(a):
    os.makedirs(a.out, exist_ok=True)
    log = Log(a.log)
    from ta_state import Vecs, load_state
    meta = json.load(open(f"{a.build}/meta.json"))
    cs, gcl, nmin = meta["cs"], meta["gc"], meta["nmin"]
    V, lens_np, Q, qids = load_sub(a.emb, a.nd)
    N, n = V.shape[0], len(lens_np)
    assert N == meta["N"]
    S = load_state(a.state)
    assert int(S["N"]) == N, (int(S["N"]), N)
    L = lambda nm, dt=None: torch.from_numpy(np.load(f"{a.build}/{nm}.npy")).to(DEV)
    log(f"STEP load copies and groups from {a.build}")
    coarse = {}
    for lc in cs:
        cent = L(f"coarse{lc}_cent")
        coarse[lc] = dict(cent=cent, cn=cent.norm(dim=1), cid=L(f"coarse{lc}_cid"), theta=L(f"coarse{lc}_theta"),
                          size=L(f"coarse{lc}_size").float())
    cfgs = code_cfgs(cs)
    copies = {}
    for name, lc, B in cfgs:
        copies[name] = dict(lc=lc, B=B, cb=L(f"{name}_cb"), codes=L(f"{name}_codes"), err=L(f"{name}_err"),
                            T=L(f"{name}_T"), ar=torch.arange(B, device=DEV),
                            cost=(B + 4) / 128 if lc else (B + 2) / 128)
    groups = {}
    for g in GS:
        gco = L(f"grp{g}_coarse").long()
        groups[f"g{g}"] = dict(gid=L(f"grp{g}_gid"), gco=gco, size=L(f"grp{g}_size").float(), codes=L(f"grp{g}_codes"),
                               cb=L(f"grp{g}_cb"), unorm=L(f"grp{g}_unorm"), theta=L(f"grp{g}_theta"),
                               ngc=torch.bincount(gco, minlength=1 << gcl).float())
    log(f"copies on GPU: {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    vec = Vecs(V, lens_np, log)
    lens = vec.lens
    doc_of = torch.repeat_interleave(torch.arange(n, device=DEV, dtype=torch.int32), lens)
    lin = 32.0 * N

    part = a.part or (open(f"{a.out}/PART").read().strip() if os.path.exists(f"{a.out}/PART") else "")
    pi, pk = (int(x) for x in part.split("/")) if part else (0, 1)
    res_f = f"{a.out}/results.csv" if pk == 1 else f"{a.out}/results_p{pi}of{pk}.csv"
    done_q = set(pd.read_csv(res_f).qid.unique()) if os.path.exists(res_f) else set()
    rows_i = [i for i in range(len(S["qid"])) if i % pk == pi and int(S["qid"][i]) not in done_q]
    if a.n_queries:
        rows_i = rows_i[:a.n_queries]
    log(f"STEP ivf_check run | {n:,} docs, {N:,} vectors | {len(cfgs)} copies x {len(RVS)} radii x {len(GCS)} groupings "
        f"| {len(S['qid'])} queries in state, part {pi}/{pk}, {len(done_q)} done (resuming), {len(rows_i)} to run")
    t0 = time.time()
    for k_, i in enumerate(rows_i):
        tq = time.time()
        qi, qid = int(S["qidx"][i]), int(S["qid"][i])
        q = torch.from_numpy(Q[qi].astype(np.float32)).to(DEV)
        qsq = (q ** 2).sum(1)
        qn = qsq.sqrt()
        beta = S["beta"][i].astype(np.float64)
        s10 = float(S["s10"][i])
        if not bool(S["stopped"][i]):
            log(f"query {qid}: TA did not stop; skipped")
            continue
        rad = {"beta": torch.tensor(beta, dtype=torch.float32, device=DEV),
               "small": torch.tensor(beta * s10 / beta.mean(), dtype=torch.float32, device=DEV)}
        scored = S["scored_of"](i)
        uns_doc = torch.ones(n, dtype=torch.bool, device=DEV)
        uns_doc[torch.from_numpy(scored).to(DEV)] = False
        # ---- per center: ||q - c||^2 (for residual codes) and the coarse angle bound
        qc2, lbc = {}, None
        for lc in cs:
            c = coarse[lc]
            ip = c["cent"] @ q.T
            qc2[lc] = ((c["cn"] ** 2)[:, None] + qsq[None] - 2 * ip).clamp(min=0)
            if lc == gcl:
                lbc = angle_lb(ip, c["cn"], c["theta"], qn, nmin)
        # ---- skip masks and the per-query-vector counts of what is read (group bounds in chunks: low memory)
        skip, nread, ngb = {}, {}, {}
        csize = coarse[gcl]["size"]
        cskips = {}
        for rv, r in rad.items():
            cskip = lbc >= r[None] + EPS                                   # [C, 32]
            cskips[rv] = cskip
            skip[("coarse", rv)] = (cskip, coarse[gcl]["cid"])
            nread[("coarse", rv)] = float(((~cskip).float() * csize[:, None]).sum())
            ngb[("coarse", rv)] = 0.0
            nread[("none", rv)], ngb[("none", rv)] = 32.0 * N, 0.0
        for gname, G in groups.items():
            nG = len(G["size"])
            gsk = {rv: torch.empty((nG, 32), dtype=torch.bool, device=DEV) for rv in RVS}
            for s, e in chunks(nG, 1 << 20):
                lb_ = angle_lb(pq_decode(G["codes"][s:e], G["cb"]) @ q.T, G["unorm"][s:e], G["theta"][s:e], qn, nmin)
                gc_ = G["gco"][s:e]
                for rv, r in rad.items():
                    gsk[rv][s:e] = (lb_ >= r[None] + EPS) | cskips[rv][gc_]
            for rv in RVS:
                skip[(gname, rv)] = (gsk[rv], G["gid"])
                ngb[(gname, rv)] = float(((~cskips[rv]).float() * G["ngc"][:, None]).sum())
                nread[(gname, rv)] = float(((~gsk[rv]).float() * G["size"][:, None]).sum())
        # ---- one pass over the vectors: exact distances (checks only), bounds, survivors.
        # Per (vector, query vector) a code: bits 0..4 = skipped by grouping GCS[1..5], bit 5 = candidate (bound below
        # the radius, unscored document), bit 6 = inside the ball (unscored), bit 7 = closer than r - EPS (any document).
        # One histogram per (copy, radius) gives survivors / missed / group-bound violations for every grouping.
        NB = len(GCS) - 1
        hist = {(cc, rv): torch.zeros(1 << (NB + 3), dtype=torch.int64, device=DEV) for cc, _, _ in cfgs for rv in RVS}
        vviol = {cc: torch.zeros((), dtype=torch.int64, device=DEV) for cc, _, _ in cfgs}
        found = {rv: torch.zeros(n, dtype=torch.bool, device=DEV) for rv in RVS}
        for d0, d1, v0, v1 in vec.dch:
            D = vec.dist(v0, v1, q, qsq)
            dc = doc_of[v0:v1].long()
            uns = uns_doc[dc][:, None]
            pre = {}
            for rv, r in rad.items():
                ins = (D < r[None] + EPS) & uns
                found[rv][dc[ins.any(1)]] = True
                P = ins.to(torch.int64) << (NB + 1) | (D < r[None] - EPS).to(torch.int64) << (NB + 2)
                for k, gc in enumerate(GCS[1:]):
                    m, ids = skip[(gc, rv)]
                    P |= m[ids[v0:v1].long()].to(torch.int64) << k
                pre[rv] = P
            for cc, lc, B in cfgs:
                c = copies[cc]
                Vh = c["cb"][c["ar"], c["codes"][v0:v1].long()].reshape(-1, 128)
                ip = Vh @ q.T
                e = c["err"][v0:v1].float()[:, None]
                if lc:
                    T = c["T"][v0:v1].float()
                    d2 = qc2[lc][coarse[lc]["cid"][v0:v1].long()] + T[:, None] - 2 * ip
                    sl = (T.abs() * 2 ** -10 + 1e-6)[:, None]
                    lb = torch.maximum((d2 - sl).clamp(min=0).sqrt() - e, e - (d2 + sl).clamp(min=0).sqrt()).clamp(min=0)
                else:
                    d = (c["T"][v0:v1][:, None] + qsq[None] - 2 * ip).clamp(min=0).sqrt()
                    lb = (d - e).abs()
                vviol[cc] += (lb > D + EPS).sum()
                for rv, r in rad.items():
                    cand = ((lb < r[None] + EPS) & uns).to(torch.int64) << NB
                    hist[(cc, rv)] += torch.bincount((pre[rv] | cand).reshape(-1), minlength=1 << (NB + 3))
        codes_ = torch.arange(1 << (NB + 3))
        bit = lambda k: (codes_ >> k) & 1
        surv, missed, gviol = {}, {}, {}
        for (cc, rv), h in hist.items():
            h = h.cpu()
            cand, ins, close = bit(NB) == 1, bit(NB + 1) == 1, bit(NB + 2) == 1
            for k, gc in enumerate(GCS):
                sk = torch.zeros_like(cand) if gc == "none" else bit(k - 1) == 1
                sv = cand & ~sk
                surv[(cc, rv, gc)] = int(h[sv].sum())
                missed[(cc, rv, gc)] = int(h[ins & ~sv].sum())
                gviol[(gc, rv)] = int(h[sk & close].sum())
        # ---- answers and recall (exact scores; not counted as work)
        delta = vec.delta(q, qsq)
        true10 = float(S["true_dist"][i][K - 1])
        my10 = float(torch.kthvalue(delta, K).values)
        sc_t = torch.from_numpy(scored).to(DEV)
        s10_chk = float(torch.kthvalue(delta[sc_t], K).values)
        rec, fvec = {}, {}
        for rv in RVS:
            cand = (~uns_doc) | found[rv]
            got = torch.topk(delta[cand], K, largest=False).values
            rec[rv] = float((got <= true10 + 1e-6).float().mean())
            fvec[rv] = float(lens[found[rv]].sum())
        # ---- rows
        base_real = (float(S["hnsw_ndis"][i]) + 32.0 * float(S["scored_vecs"][i])) / lin
        recs = []
        for cc, lc, B in cfgs:
            c = copies[cc]
            for rv in RVS:
                for gc in GCS:
                    centers = (1 << lc) if lc else 0
                    if gc != "none" and lc != gcl:
                        centers += 1 << gcl
                    tables = 256 * 32 * (2 if gc.startswith("g") else 1)
                    sv = float(surv[(cc, rv, gc)])
                    real = base_real + sv / lin + 32 * fvec[rv] / lin
                    codes_f = nread[(gc, rv)] * c["cost"] / lin
                    gb_f = ngb[(gc, rv)] * GROUP_COST / lin
                    cen_f = 32.0 * centers / lin
                    tab_f = tables / lin
                    recs.append(dict(qid=qid, code=cc, B=B, coarse=(1 << lc) if lc else 0, radius=rv, group=gc,
                                     base_frac=base_real, check_frac=sv / lin, found_frac=32 * fvec[rv] / lin,
                                     centers_frac=cen_f, groupbound_frac=gb_f, codes_frac=codes_f, tables_frac=tab_f,
                                     read_frac=nread[(gc, rv)] / lin, real_frac=real,
                                     total_frac=real + cen_f + gb_f + codes_f + tab_f, recall=rec[rv],
                                     missed=int(missed[(cc, rv, gc)]), vviol=int(vviol[cc]),
                                     gviol=int(gviol[(gc, rv)]) if gc != "none" else 0,
                                     r_mean=float(rad[rv].mean()), s10=s10, s10_chk=s10_chk, true10=true10, my10=my10))
        df = pd.DataFrame(recs)
        df.to_csv(res_f, mode="a", header=not os.path.exists(res_f), index=False)
        el = time.time() - t0
        best = df.loc[df.total_frac.idxmin()]
        bl = df[(df.code == "pq32") & (df.radius == "beta") & (df.group == "none")].iloc[0]
        log(f"ivf_check queries: {k_ + 1}/{len(rows_i)} | {el / (k_ + 1):.1f}s/query (this {time.time() - tq:.1f}s) | ETA "
            f"{fmt_eta(el / (k_ + 1) * (len(rows_i) - k_ - 1))} | baseline pq32 total {bl.total_frac:.3f} | best "
            f"{best.code}/{best.radius}/{best.group} {best.total_frac:.3f} (real {best.real_frac:.3f}) | recall min "
            f"{df.recall.min():.2f} | missed {int(df.missed.sum())} viol {int(df.vviol.sum())}/{int(df.gviol.sum())} | "
            f"s10 {s10:.4f}/{s10_chk:.4f}")
    log("DONE ivf_check run")


# ---------------------------------------------------------------- local test state (exact lists, document subset)
def exact_state(a):
    from ta_state import Vecs
    V, lens_np, Q, qids = load_sub(a.emb, a.nd)
    log = Log(a.out + ".log")
    vec = Vecs(V, lens_np, log)
    n = len(lens_np)
    P = []
    for qi in range(a.nq):
        q = torch.from_numpy(Q[qi].astype(np.float32)).to(DEV)
        qsq = (q ** 2).sum(1)
        rho = torch.empty(n, 32, device=DEV)
        for d0, d1, v0, v1 in vec.dch:
            D2 = vec.vn[v0:v1, None] + qsq[None] - 2 * (vec.chunk(v0, v1) @ q.T)
            rho[d0:d1] = torch.segment_reduce(D2, "min", lengths=vec.lens[d0:d1], axis=0)
        rho = rho.clamp_(min=0).sqrt_()
        delta = rho.mean(1).cpu().numpy()
        vals, docs = torch.sort(rho, dim=0)
        docs, vals = docs.cpu().numpy(), vals.cpu().numpy()
        stopped, t, seen = ta_table(docs, vals, delta, K)
        sc = np.sort(seen)
        top = np.argsort(delta, kind="stable")[:K]
        P.append(dict(qidx=qi, qid=int(qids[qi]), stopped=stopped, t=t, beta=vals[t - 1], T=float(vals[t - 1].mean()),
                      s10=float(np.partition(delta[sc], K - 1)[K - 1]), hnsw_ndis=0,
                      scored_vecs=int(lens_np[sc].sum()), scored=sc, true_ids=top, true_dist=delta[top]))
        log(f"exact state {qi + 1}/{a.nq}: row {t}, scored {len(sc)} docs, T {P[-1]['T']:.4f} s10 {P[-1]['s10']:.4f}")
    out = dict(qidx=np.array([p["qidx"] for p in P]), scored=np.concatenate([p["scored"] for p in P]),
               scored_ptr=np.concatenate([[0], np.cumsum([len(p["scored"]) for p in P])]))
    for k in ["qid", "stopped", "t", "T", "s10", "hnsw_ndis", "scored_vecs"]:
        out[k] = np.array([p[k] for p in P])
    for k in ["beta", "true_ids", "true_dist"]:
        out[k] = np.stack([p[k] for p in P])
    out["N"], out["n"] = V.shape[0], n
    np.savez(a.out, **out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "exact_state"])
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log")
    ap.add_argument("--build")
    ap.add_argument("--state")
    ap.add_argument("--cs", default="14,16,18,20")
    ap.add_argument("--nd", type=int, default=0)
    ap.add_argument("--nq", type=int, default=10)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--giters", type=int, default=8)
    ap.add_argument("--n_queries", type=int, default=0)
    ap.add_argument("--part", default="")      # "i/k": every k-th query starting at i (or a PART file in --out)
    a = ap.parse_args()
    {"build": build, "run": run, "exact_state": exact_state}[a.cmd](a)
