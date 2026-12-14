"""Summary: exact top-10, work vs a linear scan (median over queries), the best IVF setting vs the PQ 32 B baseline.

Reads results/ta_state/<ds>/results.csv (baseline) and results/ivf_check/<ds>/results*.csv (IVF; MS MARCO was run
in two parts, results_p0of2.csv and results_p1of2.csv). The IVF setting is fixed by name (chosen on LoTTE), so both
datasets use the same setting.
Usage: .venv/bin/python src/report/summary.py   -> prints a markdown table and writes reports/summary.md
"""
import glob, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
DS = [("lotte_lifestyle_dev", "LoTTE"), ("msmarco_1M", "MS MARCO")]
IVF_BEST = dict(code="res16_32", coarse=65536, radius="small", group="g8")   # residual 32 B, 2^16 centers


def load(pattern):
    fs = sorted(glob.glob(pattern))
    return pd.concat([pd.read_csv(f) for f in fs]) if fs else None


def stats(d, n_all):
    if d is None or len(d) == 0:
        return None
    return dict(real=100 * d.real_frac.median(), total=100 * d.total_frac.median(), recall=d.recall.min(),
                n=d.qid.nunique(), n_all=n_all, bad=int(d.filter(regex="missed|viol").sum().sum()))


rows = {}
for ds, name in DS:
    b = load(f"{ROOT}/results/ta_state/{ds}/results.csv")
    if b is None:
        continue
    n_all = b.qid.nunique()
    base = b[b.method == "pq32"]
    i = load(f"{ROOT}/results/ivf_check/{ds}/results*.csv")
    if i is not None:
        i = i.copy()
        i["coarse"] = i["coarse"].fillna(-1)
        i = i[(i.code == IVF_BEST["code"]) & (i.coarse == IVF_BEST["coarse"]) & (i.radius == IVF_BEST["radius"])
              & (i.group == IVF_BEST["group"])]
    # baseline on the same queries as the IVF run (fair when a run is not finished)
    rows[name] = {"baseline": stats(base, n_all), "ivf": stats(i, n_all),
                  "ivf_base": stats(base[base.qid.isin(i.qid)], n_all) if i is not None else None}


def cell(s, sb):
    if s is None:
        return "--"
    part = "" if s["n"] == s["n_all"] else f" ({s['n']}/{s['n_all']} queries)"
    return f"{sb['total']:.1f}% → **{s['total']:.1f}%** (÷{sb['total'] / s['total']:.1f}){part}"


names = [n for _, n in DS if n in rows]
out = ["| exact top-10, total work vs. linear scan (median) | " + " | ".join(names) + " |",
       "|---|" + "---|" * len(names),
       "| TA + PQ 32 B (baseline) | " + " | ".join(f"{rows[n]['baseline']['total']:.1f}%" for n in names) + " |",
       "| TA + IVF residual 32 B (2^16 centers) + groups of 8 | "
       + " | ".join(cell(rows[n]["ivf"], rows[n]["ivf_base"]) for n in names) + " |", "",
       "Recall (min over queries) / missed + violations: " + "; ".join(
           f"{n} {k}: {rows[n][k]['recall']:.2f}/{rows[n][k]['bad']}" for n in names for k in ("baseline", "ivf")
           if rows[n][k]),
       "Real distances (median): " + "; ".join(
           f"{n} {k}: {rows[n][k]['real']:.2f}%" for n in names for k in ("baseline", "ivf") if rows[n][k])]
txt = "\n".join(out)
print(txt)
os.makedirs(f"{ROOT}/reports", exist_ok=True)
open(f"{ROOT}/reports/summary.md", "w").write("# Summary: exact top-10 (src/report/summary.py)\n\n" + txt + "\n")
