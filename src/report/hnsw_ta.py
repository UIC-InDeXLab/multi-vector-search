"""Stage 1 report (HNSW threshold algorithm): results/hnsw_ta/<dataset>/{results,lists}.csv -> reports/hnsw_ta.md.

Usage: src/report/hnsw_ta.py [dataset ...]   (default: every finished dataset folder)
Writes reports/hnsw_ta.md and reports/figs/hnsw_ta_*.png.
"""
import glob, os, sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
NAMES = {"lotte_lifestyle_dev": "LoTTE lifestyle (268,893 docs)", "msmarco_1M": "MS MARCO 1M sample (1,000,000 docs)"}
SRC = {"exact": ("exact lists (ideal)", "#2a78d6"), "hnsw_f1": ("HNSW, effort 1", "#eb6834"),
       "hnsw_f2": ("HNSW, effort 2", "#1baf7a"),
       "hnsw_f1m1024": ("HNSW, effort 1, min 1,024", "#eda100"), "hnsw_f4": ("HNSW, effort 4", "#6250d6")}
SHORT = {"lotte_lifestyle_dev": "LoTTE lifestyle", "msmarco_1M": "MS MARCO 1M"}
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "figure.facecolor": BG, "axes.facecolor": BG, "axes.spines.top": False,
                     "axes.spines.right": False})


def pct(x):
    return f"{100 * x:.2f}%" if x < 0.1 else f"{100 * x:.1f}%"


def table(d):
    out = ["| K | list source | rows read (median / 90th pct) | documents scored (median / 90th pct) | "
           "total work vs linear scan (median / 90th pct) | share of true top-K returned (mean) | "
           "queries with exactly the right top-K | queries that hit the depth cap (full scan) |",
           "|---|---|---|---|---|---|---|---|"]
    for (K, s), g in d.groupby(["K", "source"]):
        w = "—" if s == "exact" else f"{pct(g.work_frac.median())} / {pct(g.work_frac.quantile(.9))}"
        out.append(f"| {K} | {SRC[s][0]} | {pct(g.t_frac.median())} / {pct(g.t_frac.quantile(.9))} | "
                   f"{pct(g.S_frac.median())} / {pct(g.S_frac.quantile(.9))} | {w} | {100 * g.recall.mean():.2f}% | "
                   f"{100 * g.all_correct.mean():.1f}% | {100 * (~g.stopped).mean():.1f}% |")
    return "\n".join(out)


def split_table(d):
    out = ["| K | list source | finding the lists (HNSW search) | scoring documents | total |", "|---|---|---|---|---|"]
    for (K, s), g in d[d.source != "exact"].groupby(["K", "source"]):
        out.append(f"| {K} | {SRC[s][0]} | {pct(g.hnsw_frac.mean())} | {pct(g.scoring_frac.mean())} | "
                   f"{pct(g.work_frac.mean())} |")
    return "\n".join(out)


def fig_cdf(d, ds, path):
    Ks = sorted(d.K.unique())
    fig, axs = plt.subplots(1, len(Ks), figsize=(4.6 * len(Ks), 3.9), sharey=True)
    for ax, K in zip(np.atleast_1d(axs), Ks):
        for s in [x for x in SRC if x in d.source.unique()]:
            v = np.sort(d[(d.K == K) & (d.source == s)].S_frac.values)
            ax.step(100 * v, 100 * np.arange(1, len(v) + 1) / len(v), where="post", color=SRC[s][1], lw=2,
                    label=SRC[s][0])
        ax.set_xscale("log")
        lo, hi = ax.get_xlim()
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5) if np.log10(hi / lo) < 2.5 else (1,)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"K = {K}", color=INK)
        ax.set_xlabel("documents scored (% of corpus, log scale)")
        ax.set_ylim(0, 102)
        ax.grid(True, color=GRID, lw=0.8)
    np.atleast_1d(axs)[0].set_ylabel("% of queries scoring at most this much")
    np.atleast_1d(axs)[0].legend(frameon=False, loc="lower right")
    fig.suptitle(f"{NAMES.get(ds, ds)}: documents scored per query", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_list_recall(l, ds, path):
    fig, ax = plt.subplots(figsize=(6, 3.9))
    for s in [x for x in SRC if x != "exact" and x in l.source.unique()]:
        g = l[l.source == s].groupby("depth").list_recall.mean()
        ax.plot(g.index, 100 * g.values, color=SRC[s][1], lw=2, marker="o", ms=5, label=SRC[s][0])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("list depth (documents per query vector, log scale)")
    ax.set_ylabel("% of the true top documents in the list")
    ax.set_title(f"{SHORT.get(ds, ds)}: how good the HNSW lists are", color=INK)
    ax.grid(True, color=GRID, lw=0.8)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    dss = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob(f"{R}/results/hnsw_ta/*")
                                 if "_test" not in p and "_minef" not in p and os.path.exists(f"{p}/run_meta.json"))
    os.makedirs(f"{R}/reports/figs", exist_ok=True)
    md = ["# Stage 1: threshold algorithm on per-query-vector HNSW lists", "",
          "Setup: see METHOD.md, section 2. Each of the 32 query vectors gets its own list of closest documents (exact, or from an",
          "HNSW search); the threshold algorithm reads the 32 lists row by row and stops when no unseen document can",
          "beat the current K-th best. Lists start at the smallest power of 2 ≥ K and double until it stops.", "",
          "How to read the columns:",
          "- **rows read**: stopping row ÷ number of documents.",
          "- **documents scored**: documents whose exact query distance was computed ÷ number of documents.",
          "- **total work vs linear scan**: (distance computations inside HNSW + distance computations to score the",
          "  documents) ÷ (distance computations of a linear scan). Not shown for exact lists, which are an ideal.",
          "- **share of true top-K returned**: how many of the true K nearest documents are in the answer.", ""]
    for ds in dss:
        d = pd.read_csv(f"{R}/results/hnsw_ta/{ds}/results.csv")
        l = pd.read_csv(f"{R}/results/hnsw_ta/{ds}/lists.csv")
        extra = f"{R}/results/hnsw_ta/{ds}_minef"          # separate run of the "minimum effort" setting
        if os.path.exists(f"{extra}/run_meta.json"):
            e = pd.read_csv(f"{extra}/results.csv")
            d = pd.concat([d, e[e.source != "exact"]])
            le = pd.read_csv(f"{extra}/lists.csv")
            l = pd.concat([l, le[le.source != "exact"]])
        nq = d.qid.nunique()
        fig_cdf(d, ds, f"{R}/reports/figs/hnsw_ta_{ds}_docs_scored.png")
        fig_list_recall(l, ds, f"{R}/reports/figs/hnsw_ta_{ds}_list_recall.png")
        md += [f"## {NAMES.get(ds, ds)} — {nq} queries", "", table(d), "",
               "Where the total work goes (mean over queries, % of a linear scan):", "", split_table(d), "",
               f"![documents scored](figs/hnsw_ta_{ds}_docs_scored.png)", "", f"![list quality](figs/hnsw_ta_{ds}_list_recall.png)", ""]
    open(f"{R}/reports/hnsw_ta.md", "w").write("\n".join(md))
    print(f"wrote {R}/reports/hnsw_ta.md for {dss}")


if __name__ == "__main__":
    main()
