"""Stage 3a report: the exact top-10 baseline (TA + plain PQ check) from the saved TA state -> reports/ta_state.md.
Usage: .venv/bin/python src/report/ta_state.py
"""
import argparse, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
R = f"{ROOT}/results/ta_state"
DS = [("lotte_lifestyle_dev", "LoTTE", 30.4, 3.8), ("msmarco_1M", "MS MARCO", 28.6, 2.0)]
METH = [("plain", "plain HNSW, not exact"), ("pq8", "TA+PQ, 8 B"), ("pq16", "TA+PQ, 16 B"),
        ("pq32", "TA+PQ, 32 B"), ("pq64", "TA+PQ, 64 B")]


def p(x):
    return f"{x:.1f}%" if x >= 1 else f"{x:.2f}%"


def load():
    out = {}
    for ds, *_ in DS:
        f = f"{R}/{ds}/results.csv"
        if os.path.exists(f):
            d = pd.read_csv(f)
            st = np.load(f"{R}/{ds}/ta_state.npz") if os.path.exists(f"{R}/{ds}/ta_state.npz") else None
            out[ds] = (d, st)
    return out


def main(a):
    D = load()
    md = ["# Stage 3a: TA + plain PQ check, top-10, from the saved TA state", "",
          "Work vs linear scan (median over queries); real = HNSW + scoring + check distances + found documents; "
          "total = real + codes pass ((B+2)/128 per code). Old = stage 2 run (same method, earlier HNSW build).", ""]
    info = {}
    for ds, label, old_t, old_r in DS:
        if ds not in D:
            continue
        d, st = D[ds]
        g = d.groupby("method")
        med, mean = g[["real_frac", "total_frac"]].median() * 100, g.mean(numeric_only=True) * 100
        nq = d.qid.nunique()
        rec = g.recall.mean() * 100
        ex = d.assign(ex=d.recall >= 1 - 1e-9).groupby("method").ex.mean() * 100
        info[ds] = dict(nq=nq, viol=int(d.viol.sum()), missed=int(d.missed.sum()),
                        T=float(np.median(st["T"])) if st is not None else np.nan,
                        s10=float(np.median(st["s10"])) if st is not None else np.nan,
                        stopped=float(st["stopped"].mean()) if st is not None else np.nan)
        md += [f"## {label} ({nq} queries) | bound violations {info[ds]['viol']}, missed {info[ds]['missed']} | "
               f"median threshold T {info[ds]['T']:.4f}, median s10 {info[ds]['s10']:.4f}", "",
               "| method | real | total | recall | queries exact |", "|---|---|---|---|---|"]
        for m, name in METH:
            md.append(f"| {name} | {p(med.real_frac[m])} | {p(med.total_frac[m])} | {rec[m]:.2f}% | {ex[m]:.1f}% |")
        md += ["", f"PQ 32 B vs the stage 2 run: total {old_t}% → {med.total_frac['pq32']:.1f}%, real {old_r}% → "
               f"{med.real_frac['pq32']:.1f}%", "",
               "Mean breakdown (PQ 32 B): " + ", ".join(f"{k} {mean.loc['pq32', k + '_frac']:.2f}%" for k in
                                                     ["hnsw", "scoring", "codes", "check", "found", "total"]), ""]
    os.makedirs(f"{ROOT}/reports", exist_ok=True)
    open(f"{ROOT}/reports/ta_state.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    main(ap.parse_args())
