"""Phase 0 summary for one dataset: stage 1 under both scores, stage 2 and stage 3, as Markdown on stdout.

  python src/report/phase0.py --l2 WORK_A --maxsim WORK_B

WORK_A: work folder of scripts/run_local.sh (every stage, default score l2). WORK_B: work folder whose
results/hnsw_ta/ holds `hnsw_ta.py run --score maxsim`. The other report scripts list only their two datasets by
name, so this one takes folders. Same quantities as theirs: work is the median over queries, as a % of a linear
scan; recall is the mean share of the true top-K; "queries exact" is the share with recall 1. Writes nothing.
"""
import argparse, glob, json, os, sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hnsw_ta import pct      # src/report/hnsw_ta.py
from ivf_check import name   # src/report/ivf_check.py

KEY = ["code", "radius", "group"]


def stage1(works):
    d = pd.concat([pd.read_csv(f"{w}/results/hnsw_ta/results.csv").assign(score=s) for s, w in works.items()])
    out = ["## Stage 1: threshold algorithm on HNSW lists", ""]
    for s, w in works.items():
        m = json.load(open(f"{w}/results/hnsw_ta/run_meta.json"))
        out.append(f"- {s}: {m['queries']} queries, {m['n']:,} docs, {m['N']:,} vectors | exact-list check "
                   f"mismatches {m['mismatches']}")
    out += ["", "| K | list source | score | docs scored | work | recall | queries exact | stop row t |",
            "|---|---|---|---|---|---|---|---|"]
    for (K, src, s), g in d.groupby(["K", "source", "score"]):
        w = "—" if src == "exact" else pct(g.work_frac.median())
        out.append(f"| {K} | {src} | {s} | {pct(g.S_frac.median())} | {w} | {100 * g.recall.mean():.2f}% | "
                   f"{100 * g.all_correct.mean():.1f}% | {g.t.median():.0f} |")
    return out + ["", "docs scored, work and stop row t: medians. Work is not shown for exact lists (an ideal).", ""]


def stage2(w):
    d = pd.read_csv(f"{w}/results/pq_check/results.csv")
    out = [f"## Stage 2: HNSW + PQ check, l2 ({d.qid.nunique()} queries)", "",
           "| method | K | real | total | recall | queries exact | missed | violations |", "|---|---|---|---|---|---|---|---|"]
    for K in (10, 100, 1000):
        for m in ["plain", "pq8", "pq16", "pq32", "pq64"]:
            x = d[(d.method == m) & (d.K == K)]
            if len(x):
                out.append(f"| {m} | {K} | {100 * x.real_frac.median():.2f}% | {100 * x.total_frac.median():.2f}% | "
                           f"{100 * x.recall.mean():.2f}% | {100 * (x.recall == 1).mean():.1f}% | {int(x.missed.sum())} | "
                           f"{int(x.viol.sum())} |")
    base = 100 * d[(d.method == "pq32") & (d.K == 10)].total_frac.median()
    return out + ["", "plain = stage 1 alone (not exact). missed and violations: sums over queries.", ""], base


def stage3(w, base):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{w}/results/ivf_check/results*.csv"))])
    d = d.drop_duplicates(["qid"] + KEY)
    cs = json.load(open(f"{w}/ivf_build/meta.json"))["cs"]
    med = d.groupby(KEY)[["total_frac", "real_frac"]].median() * 100
    rec = d.groupby(KEY).recall.mean() * 100
    common = med.total_frac.sort_values()
    rows = [("pq32", "beta", "none"), common.index[0]]            # as the main table of src/report/ivf_check.py
    for keep in (lambda k: k[0].startswith("res") and k[2] == "none" and k[1] == "beta",
                 lambda k: k[0] == "pq32" and k[2] != "none" and k[1] == "beta",
                 lambda k: k[0].startswith("res") and k[2] != "none" and k[1] == "beta"):
        rows += [k for k in common.index if keep(k)][:1]
    rows.append(common.index[0])
    out = [f"## Stage 3: IVF residual codes and tiny groups, top-10, l2 (coarse sizes 2^{cs})", "",
           f"- {d.qid.nunique()} queries, {len(d):,} rows | missed {int(d.missed.sum())}, vector-bound violations "
           f"{int(d.vviol.sum())}, group-bound violations {int(d.gviol.sum())} | min recall {d.recall.min():.3f}", "",
           "| method | real | total (stage 2 PQ 32 B → this) | recall |", "|---|---|---|---|"]
    for r in dict.fromkeys(rows):
        m = med.loc[r]
        out.append(f"| {name(*r)} | {m.real_frac:.1f}% | {base:.1f}% → {m.total_frac:.1f}% | {rec.loc[r]:.0f}% |")
    return out + [""]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--l2", required=True)
    ap.add_argument("--maxsim", required=True)
    a = ap.parse_args()
    md = stage1({"l2": a.l2, "maxsim": a.maxsim})
    s2, base = stage2(a.l2)
    print("\n".join(md + s2 + stage3(a.l2, base)))
