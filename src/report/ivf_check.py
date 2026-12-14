"""Stage 3b report: tables from results/ivf_check/<ds>/results*.csv -> reports/ivf_check.md.
Usage: .venv/bin/python src/report/ivf_check.py [RESULTS_DIR] [OUT_MD]
"""
import glob, json, os, sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
R = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/results/ivf_check"
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{ROOT}/reports/ivf_check.md"
DS = [("lotte_lifestyle_dev", "LoTTE"), ("msmarco_1M", "MS MARCO")]
BEST_SO_FAR = {"LoTTE": 30.4, "MS MARCO": 28.6}
K = ["code", "radius", "group"]


def load():
    out = {}
    for ds, lab in DS:
        fs = sorted(glob.glob(f"{R}/{ds}/results*.csv"))
        if fs:
            out[lab] = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(["qid"] + K)
    return out


def name(code, radius, group):
    if code.startswith("pq"):
        c = f"PQ {code[2:]} B"
    else:
        lc, b = code[3:].split("_")
        c = f"IVF residual {b} B (2^{lc} centers)"
    g = {"none": "", "coarse": " + skip clusters"}.get(group, f" + groups of {group[1:]}")
    return c + g + (" + smaller radii" if radius == "small" else "")


def main():
    D = load()
    L = ["# Stage 3b: IVF residual codes and tiny groups (top-10, exact)", ""]
    if not D:
        print("no results yet")
        return
    med = {lab: d.groupby(K)[["total_frac", "real_frac"]].median() * 100 for lab, d in D.items()}
    rec = {lab: d.groupby(K).recall.mean() * 100 for lab, d in D.items()}
    for lab, d in D.items():
        L += [f"- {lab}: {d.qid.nunique()} queries, {len(d):,} rows | missed {int(d.missed.sum())}, vector-bound "
              f"violations {int(d.vviol.sum())}, group-bound violations {int(d.gviol.sum())} | min recall "
              f"{d.recall.min():.3f}"]
    L.append("")
    # error of the copies
    for ds, lab in DS:
        p = f"{R}/build_{ds}/errstats.json"
        if os.path.exists(p):
            st = json.load(open(p))
            L += [f"## Copy error ||v - v_hat||, {lab}", "", "| copy | bytes | median error | p90 |", "|---|---|---|---|"]
            for k, v in sorted(st.items(), key=lambda kv: (kv[1]["B"], kv[1]["coarse"])):
                L.append(f"| {name(k, 'beta', 'none')} | {v['B']} | {v['median']:.3f} | {v['p90']:.3f} |")
            L.append("")
    # best per dataset, and the common best
    labs = list(D)
    common = sum(med[l].total_frac for l in labs).sort_values()
    rows = [("pq32", "beta", "none")]
    for key in common.index[:1]:
        rows.append(key)
    # idea 1 alone: best residual with no grouping; idea 2 alone: plain 32 B + best grouping
    r1 = common[[k for k in common.index if k[0].startswith("res") and k[2] == "none" and k[1] == "beta"]]
    r2 = common[[k for k in common.index if k[0] == "pq32" and k[2] != "none" and k[1] == "beta"]]
    r12 = common[[k for k in common.index if k[0].startswith("res") and k[2] != "none" and k[1] == "beta"]]
    for s in (r1, r2, r12):
        if len(s):
            rows.append(s.index[0])
    rows.append(common.index[0])
    seen, rows_u = set(), []
    for r in rows:
        if r not in seen:
            seen.add(r)
            rows_u.append(r)
    L += ["## Main table (median over queries; % of a linear scan; best so far = TA+PQ 32 B, 30.4% / 28.6%)", "",
          "| method | " + " | ".join(f"{l} real | {l} total | {l} recall" for l in labs) + " |",
          "|---|" + "---|---|---|" * len(labs)]
    for r in rows_u:
        cells = []
        for l in labs:
            m = med[l].loc[r]
            cells += [f"{m.real_frac:.1f}%", f"{BEST_SO_FAR[l]:.1f}% → {m.total_frac:.1f}%", f"{rec[l].loc[r]:.0f}%"]
        L.append(f"| {name(*r)} | " + " | ".join(cells) + " |")
    L.append("")
    # full ranking
    L += ["## All combinations, ranked by the sum of the two medians", "",
          "| method | " + " | ".join(f"{l} total" for l in labs) + " |", "|---|" + "---|" * len(labs)]
    for r in common.index[:40]:
        L.append(f"| {name(*r)} | " + " | ".join(f"{med[l].loc[r].total_frac:.1f}%" for l in labs) + " |")
    L.append("")
    # breakdown of the best (mean over queries)
    b = common.index[0]
    L += [f"## Where the work goes, {name(*b)} (mean over queries, % of a linear scan)", "",
          "| dataset | HNSW+scoring | centers | group bounds | codes | tables | check | found docs | total | codes read |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for l, d in D.items():
        x = d[(d.code == b[0]) & (d.radius == b[1]) & (d.group == b[2])].mean(numeric_only=True) * 100
        L.append(f"| {l} | {x.base_frac:.2f}% | {x.centers_frac:.2f}% | {x.groupbound_frac:.2f}% | {x.codes_frac:.2f}% | "
                 f"{x.tables_frac:.3f}% | {x.check_frac:.2f}% | {x.found_frac:.3f}% | {x.total_frac:.1f}% | "
                 f"{x.read_frac:.1f}% |")
    L.append("")
    # radii
    for l, d in D.items():
        r = d[(d.code == "pq32") & (d.group == "none")].groupby("radius").r_mean.median()
        L.append(f"- {l}: median mean radius beta {r.get('beta', float('nan')):.4f}, smaller {r.get('small', float('nan')):.4f}")
    open(OUT, "w").write("\n".join(L) + "\n")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
