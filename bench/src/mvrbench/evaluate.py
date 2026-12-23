"""Accuracy evaluation of one run.

Each method is run separately at k = 10, 100 and 1000; each metric is reported
only from the run with the matching k. G1 metrics use relevance labels, ExactR@c
uses the exact-MaxSim top c (G2). Metrics are computed by ir_measures.

    mvrbench-eval --run RUN --k 10 --qrels QRELS.tsv [--exact-run EXACT] \\
                  [--remove-self] [--queries IDS.txt] [--out DIR] [--strict]
"""

import argparse
import json
import os
import sys

import ir_measures

from .io import read_qrels, read_run, remove_self_hits, sort_ranking

LABEL_METRICS = {
    10: ["RR@10", "nDCG@10", "R@10", "Success@5"],
    100: ["nDCG@100", "R@100", "Success@100"],
    1000: ["R@1000"],
}
EXACT_CUTOFFS = {10: [10], 100: [100], 1000: [1000]}


def _mean_per_metric(measure_names, qrels, run):
    """Per-query values from ir_measures (a query missing from the run scores 0)."""
    # ir_measures computes RR@k with a backend whose tie order differs from
    # pytrec_eval's (R@k, nDCG@k, Success@k). Tie-free scores that follow our
    # canonical order make every metric see the same ranking.
    scores = {q: {d: float(len(r) - i) for i, (d, _) in enumerate(r)} for q, r in run.items()}
    measures = [ir_measures.parse_measure(m) for m in measure_names]
    rows = [(m.query_id, str(m.measure), m.value) for m in ir_measures.iter_calc(measures, qrels, scores)]
    summary = {}
    for name in measure_names:
        values = [v for _, n, v in rows if n == name]
        summary[name] = sum(values) / len(values)
    return summary, rows


def evaluate(run, k, qrels=None, exact_run=None, remove_self=False, query_ids=None):
    """Return (summary, per_query rows, report) for a run produced with depth k."""
    run = {q: sort_ranking(r) for q, r in run.items()}
    removed = 0
    if remove_self:
        run, removed = remove_self_hits(run)
    run = {q: r[:k] for q, r in run.items()}
    wanted = set(query_ids) if query_ids is not None else None

    summary, per_query, report = {}, [], {"k": k, "self_hits_removed": removed}

    if qrels is not None:
        # G1 evaluation set: queries with at least one relevant document.
        g1 = {q: j for q, j in qrels.items()
              if (wanted is None or q in wanted) and any(g >= 1 for g in j.values())}
        report["n_queries_labels"] = len(g1)
        report["missing"] = sorted(set(g1) - set(run))
        report["short"] = {q: len(run[q]) for q in sorted(g1) if q in run and len(run[q]) < k}
        s, rows = _mean_per_metric(LABEL_METRICS[k], g1, run)
        summary.update(s)
        per_query += rows

    if exact_run is not None and EXACT_CUTOFFS[k]:
        if remove_self:
            exact_run, _ = remove_self_hits(exact_run)
        for c in EXACT_CUTOFFS[k]:
            g2 = {}
            for q, r in exact_run.items():
                if wanted is None or q in wanted:
                    top = sort_ranking(r)[:c]
                    if len(top) < c:
                        raise ValueError(f"exact run has {len(top)} results for query {q}, need {c}")
                    g2[q] = {d: 1 for d, _ in top}
            report["n_queries_exact"] = len(g2)
            s, rows = _mean_per_metric([f"R@{c}"], g2, run)
            summary[f"ExactR@{c}"] = s[f"R@{c}"]
            per_query += [(q, f"ExactR@{c}", v) for q, _, v in rows]

    return summary, per_query, report


def main(argv=None):
    p = argparse.ArgumentParser(prog="mvrbench-eval", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--k", type=int, required=True, choices=sorted(LABEL_METRICS))
    p.add_argument("--qrels", help="BEIR qrels TSV (G1)")
    p.add_argument("--exact-run", help="exact-MaxSim run file (G2)")
    p.add_argument("--remove-self", action="store_true", help="drop doc ID == query ID (Quora, ArguAna)")
    p.add_argument("--queries", help="evaluation query IDs, one per line (default: all)")
    p.add_argument("--out", help="directory for metrics.json and per_query.tsv")
    p.add_argument("--strict", action="store_true", help="exit 1 if the run has problems")
    a = p.parse_args(argv)
    if not (a.qrels or a.exact_run):
        p.error("need --qrels, --exact-run, or both")

    run, problems = read_run(a.run)
    query_ids = None
    if a.queries:
        with open(a.queries, encoding="utf-8") as f:
            query_ids = [line.strip() for line in f if line.strip()]
    summary, per_query, report = evaluate(
        run, a.k,
        qrels=read_qrels(a.qrels) if a.qrels else None,
        exact_run=read_run(a.exact_run)[0] if a.exact_run else None,
        remove_self=a.remove_self, query_ids=query_ids,
    )
    report.update(problems)

    for name, value in summary.items():
        print(f"{name}\t{value:.4f}")
    found = {key: len(report[key]) for key in ("missing", "short", "duplicates", "nonfinite") if report.get(key)}
    if found:
        print(f"problems (number of queries): {found}", file=sys.stderr)

    if a.out:
        os.makedirs(a.out, exist_ok=True)
        meta = {"run": os.path.abspath(a.run), "qrels": a.qrels, "exact_run": a.exact_run,
                "remove_self": a.remove_self, "ir_measures": ir_measures.__version__}
        with open(os.path.join(a.out, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "report": report, "meta": meta}, f, indent=2)
        with open(os.path.join(a.out, "per_query.tsv"), "w", encoding="utf-8") as f:
            f.write("query_id\tmetric\tvalue\n")
            f.writelines(f"{q}\t{n}\t{v!r}\n" for q, n, v in per_query)
    return 1 if (a.strict and found) else 0


if __name__ == "__main__":
    sys.exit(main())
