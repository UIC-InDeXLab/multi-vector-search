"""HNSW-TA's counters, untimed, and a run file: one pass over the queries with the search's own core (run).

    python -m hnsw_ta.stats --config C --index I --queries Q --k K --out DIR [--remove-self]

Writes DIR/stats.csv (one row per query), DIR/run.trec (k results, or k + 1 with --remove-self, as the
harness asks for) and DIR/meta.json, and prints medians. work = (HNSW distances + 32 x vectors scored)
/ (32 x N), in 128-d distances: a linear scan is 1. For checking ExactR untimed (mvrbench-eval
--exact-run on run.trec) and for reporting work next to latency.
"""

import argparse
import csv
import json
import os
import time

import faiss
import numpy as np

from mvrbench.harness import _read_ids, environment, make_method
from mvrbench.io import write_run

FIELDS = ["qid", "docs_scored", "vectors_scored", "hnsw_ndis", "searches", "stop_row", "depth", "seconds", "stopped", "work"]


def main(argv=None):
    p = argparse.ArgumentParser(description="HNSW-TA counters per query (untimed) and a run file.")
    p.add_argument("--config", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--k", type=int, required=True, choices=[10, 100, 1000])
    p.add_argument("--out", required=True)
    p.add_argument("--remove-self", action="store_true")
    a = p.parse_args(argv)
    if os.path.exists(a.out):
        raise FileExistsError(a.out)
    k_req = a.k + 1 if a.remove_self else a.k

    with open(a.config, encoding="utf-8") as f:
        config = json.load(f)
    with open(os.path.join(a.index, "build.json"), encoding="utf-8") as f:
        built = json.load(f)
    if built["method"] != config["method"]:
        raise ValueError(f"index built with {built['method']}, config is {config['method']}")
    qids = _read_ids(a.queries)
    Q = np.load(os.path.join(a.queries, "emb.npy"))
    doc_ids = _read_ids(built["docs_dir"])
    method = make_method(config)
    t0 = time.perf_counter()
    method.load(a.index)
    print(f"loaded the index in {time.perf_counter() - t0:.0f} s", flush=True)

    rows, run = [], {}
    for qid, q in zip(qids, Q):
        q = np.ascontiguousarray(q, dtype=np.float32)
        t0 = time.perf_counter()
        pos, scores, c = method.run(q, k_req)
        c["seconds"] = time.perf_counter() - t0
        del c["scored"]
        c["work"] = (c["hnsw_ndis"] + len(q) * c["vectors_scored"]) / (len(q) * method.N)
        rows.append({"qid": qid, **c})
        if len(rows) % 20 == 0 or len(rows) == len(qids):
            spent = sum(r["seconds"] for r in rows)
            print(f"{len(rows)}/{len(qids)} queries, {spent / len(rows):.2f} s per query, "
                  f"ETA {spent / len(rows) * (len(qids) - len(rows)) / 60:.0f} min", flush=True)
        run[qid] = [(doc_ids[i], float(s)) for i, s in zip(pos, scores)]

    os.makedirs(a.out)
    with open(os.path.join(a.out, "stats.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    write_run(os.path.join(a.out, "run.trec"), run, type(method).__name__)

    med = {f: float(np.median([r[f] for r in rows])) for f in FIELDS[1:-2] + ["work"]}
    fell_back = sum(not r["stopped"] for r in rows)
    meta = {"config": config, "index_dir": os.path.abspath(a.index), "build_params": built["params"],
            "queries_dir": os.path.abspath(a.queries), "k": a.k, "k_requested": k_req, "n_queries": len(qids),
            "n_docs": method.n, "n_vectors": method.N, "fell_back": fell_back, "medians": med,
            "faiss": faiss.__version__, "faiss_compile_options": faiss.get_compile_options(),
            "environment": environment()}
    with open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"{len(qids)} queries, k {k_req}; medians:")
    print(f"  documents scored  {med['docs_scored']:,.0f} ({100 * med['docs_scored'] / method.n:.2f}% of {method.n:,})")
    print(f"  vectors scored    {med['vectors_scored']:,.0f}")
    print(f"  HNSW distances    {med['hnsw_ndis']:,.0f}")
    print(f"  HNSW searches     {med['searches']:g}")
    print(f"  stop row          {med['stop_row']:g}")
    print(f"  seconds per query {med['seconds']:.3f} (mean {np.mean([r['seconds'] for r in rows]):.3f})")
    print(f"  final depth       {med['depth']:g}")
    print(f"  work              {med['work']:.4f} (of a linear scan)")
    print(f"  fell back to a full scan: {fell_back} queries")


if __name__ == "__main__":
    main()
