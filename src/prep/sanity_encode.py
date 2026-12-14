"""Sanity check of the ColBERTv2 encoder on MS MARCO dev.small.

Encodes the first N dev.small queries, their qrels-positive passages, and R random passages, then
ranks with ColBERT MaxSim (the model's own score). A correct encoder gives MRR@10 roughly in the
high 0.6-0.8 range against this small distractor pool (full-corpus MRR@10 of ColBERTv2 is ~0.397).
"""
import argparse, os, random, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from encode import ColBERTv2, read_tsv
from shared.log import Log

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--log", required=True)
ap.add_argument("--n_queries", type=int, default=200)
ap.add_argument("--n_random", type=int, default=20000)
a = ap.parse_args()
log = Log(a.log)
log("STEP sanity_encode | start")
qrels = {}
for line in open(f"{a.raw}/qrels.dev.small.tsv"):
    q, _, p, _ = line.split()
    qrels.setdefault(int(q), set()).add(int(p))
queries = read_tsv(f"{a.raw}/queries.dev.small.tsv")
qids = sorted(queries)[: a.n_queries]
pos = set().union(*[qrels[q] for q in qids])
rng = random.Random(0)
rand = set(rng.sample(range(8841823), a.n_random))
pids = sorted(pos | rand)
docs = read_tsv(f"{a.raw}/collection.tsv", set(pids), log)
m = ColBERTv2("cuda")
t0 = time.time()
Q = m.queries([queries[q] for q in qids]).cuda().float()
D, L = [], []
for i in range(0, len(pids), 512):
    d, l = m.docs([docs[p] for p in pids[i:i + 512]], 180)
    D.append(d); L.append(l)
    if i % (512 * 10) == 0:
        log(f"sanity encode docs: {min(i + 512, len(pids))}/{len(pids)}")
D = torch.cat(D).cuda().float(); L = torch.cat(L)
log(f"encoded {len(qids)} queries, {len(pids)} docs, {D.shape[0]} vectors in {time.time() - t0:.1f}s "
    f"({len(pids) / (time.time() - t0):.0f} docs/s); query norms {Q.norm(dim=-1).mean():.4f}, doc norms {D.norm(dim=-1).mean():.4f}")
seg = torch.repeat_interleave(torch.arange(len(pids), device="cuda"), L.cuda())
mrr = []
for qi, q in enumerate(qids):
    s = Q[qi] @ D.T  # [32, V]
    mx = torch.full((32, len(pids)), -1e9, device="cuda").scatter_reduce(1, seg.expand(32, -1), s, "amax")
    score = mx.sum(0)
    top = torch.topk(score, 10).indices.tolist()
    rr = 0.0
    for r, i in enumerate(top):
        if pids[i] in qrels[q]:
            rr = 1.0 / (r + 1); break
    mrr.append(rr)
log(f"RESULT sanity MaxSim MRR@10 = {np.mean(mrr):.4f} over {len(qids)} queries vs {len(pids)} docs")
if np.mean(mrr) < 0.5:
    log("FAILED sanity_encode: MRR@10 too low, encoder is likely wrong")
    raise SystemExit(1)
log("DONE sanity_encode")
