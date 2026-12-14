"""Tables for stage 2, the PQ check (results/pq_check/<ds>/results.csv) -> reports/pq_check.md.
Work: median over queries, % of a linear scan (32 x N distances). Recall: mean share of the true top-K returned.
Extra space: PQ codes (m bytes) + error (2 bytes) per vector + codebooks (256 x 128 floats), vs the dataset (256 B/vector).
Usage: .venv/bin/python src/report/pq_check.py
"""
import os
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
RES = f"{ROOT}/results/pq_check"
DS = {"lotte_lifestyle_dev": ("LoTTE", 40756586), "msmarco_1M": ("MS MARCO", 67484671)}
METH = ["plain", "pq8", "pq16", "pq32", "pq64"]
NAME = {"plain": "plain HNSW (not exact)", **{f"pq{m}": f"HNSW + PQ check, {m} B" for m in (8, 16, 32, 64)}}


def space(m, N):
    b = (m + 2) * N + 256 * 128 * 4
    return b / 1e9, 100 * b / (256 * N)


md = ["# Stage 2: exact top-K with HNSW + PQ check (end to end)\n"]
for ds, (label, N) in DS.items():
    p = f"{RES}/{ds}/results.csv"
    if not os.path.exists(p):
        continue
    d = pd.read_csv(p)
    nq = d.qid.nunique()
    g = d.groupby(["method", "K"])
    real = g.real_frac.median() * 100
    tot = g.total_frac.median() * 100
    rec = g.recall.mean() * 100
    exact = g.recall.apply(lambda r: (r == 1).mean() * 100)
    viol, missed = int(d.viol.max()), int(d.missed.sum())
    md.append(f"## {label} ({N:,} vectors, {nq} queries) | bound violations {viol}, missed {missed}\n")
    md.append("| method | extra space | K | real distances vs linear scan | total work vs linear scan | recall | queries exact |")
    md.append("|---|---|---|---|---|---|---|")
    for K in (10, 100, 1000):
        for m in METH:
            if (m, K) not in real.index:
                continue
            sp = "--" if m == "plain" else "{:.1f} GB ({:.1f}%)".format(*space(int(m[2:]), N))
            md.append(f"| {NAME[m]} | {sp} | {K} | {real[m, K]:.2f}% | {tot[m, K]:.2f}% | {rec[m, K]:.2f}% | "
                      f"{exact[m, K]:.1f}% |")
    md.append("")
    # breakdown for each PQ size, K=10
    md.append(f"Breakdown (median, % of linear scan), {label}:\n")
    md.append("| method | K | HNSW | scoring | check real distances | scoring found docs | copies pass | found docs (median) |")
    md.append("|---|---|---|---|---|---|---|---|")
    for K in (10, 100, 1000):
        for m in METH[1:]:
            x = d[(d.method == m) & (d.K == K)]
            if len(x):
                md.append(f"| {m} | {K} | {100 * x.hnsw_frac.median():.2f} | {100 * x.scoring_frac.median():.2f} | "
                          f"{100 * x.surv_frac.median():.2f} | {100 * x.found_frac.median():.3f} | "
                          f"{100 * x.copy_frac.median():.2f} | {x.found.median():.0f} |")
    md.append("")
os.makedirs(f"{ROOT}/reports", exist_ok=True)
open(f"{ROOT}/reports/pq_check.md", "w").write("\n".join(md))
print("\n".join(md))
