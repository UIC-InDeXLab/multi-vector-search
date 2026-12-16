"""Exact top-k of every query as a TREC run file, for mvr-bench's evaluator.

  python src/exact_run.py --emb DIR --score l2|maxsim --depth 1001 --out RUN.trec

For every query: the exact distance δ of every document with Corpus.min_dist, the function stage 1 uses
("l2" = Eq. 1 of METHOD.md; "maxsim" = 2 − MaxSim/32, METHOD.md §2, "MaxSim variant"), then the min(depth, n)
smallest. DIR must come from src/prep/from_mvrbench.py: the run uses the string IDs of its doc_ids.txt and
query_ids.txt. The format is that of mvr-bench's write_run (src/mvrbench/io.py), copied below so that this repo
does not depend on mvr-bench:
  query_id Q0 doc_id rank score tag    score = −δ (higher is better), written with repr() (17 digits);
                                       rows by score, ties by doc ID, both descending; queries by ID
Ground truth only: nothing here is counted as work.
"""
import argparse, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared.log import fmt_eta
from shared.data import Corpus, load

torch.backends.cuda.matmul.allow_tf32 = False
DEV = os.environ.get("MVS_DEVICE", "cuda")   # MVS_DEVICE=cpu only for local tests


def sort_ranking(pairs):                     # as mvr-bench's io.sort_ranking
    return sorted(((str(d), float(s)) for d, s in pairs), key=lambda x: (x[1], x[0]), reverse=True)


def write_run(path, run, tag, k=None):       # as mvr-bench's io.write_run
    with open(path, "w", encoding="utf-8") as f:
        for qid in sorted(run):
            for rank, (did, score) in enumerate(sort_ranking(run[qid])[:k], start=1):
                f.write(f"{qid} Q0 {did} {rank} {score!r} {tag}\n")


def main(a):
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; not overwriting")
    meta, V, lens, Q, qids, pids = load(a.emb, DEV)
    doc_ids = open(f"{a.emb}/doc_ids.txt", encoding="utf-8").read().splitlines()
    query_ids = open(f"{a.emb}/query_ids.txt", encoding="utf-8").read().splitlines()
    assert len(doc_ids) == lens.numel() and len(query_ids) == len(Q), "ID files and embeddings disagree in length"
    assert (pids == np.arange(len(pids))).all() and (qids == np.arange(len(qids))).all(), "pids/qids must be positions"
    corpus = Corpus(V, lens)
    m = min(a.depth, corpus.n)
    print(f"exact_run | {a.emb}: {corpus.n:,} docs, {V.shape[0]:,} vectors | {len(Q)} queries | score {a.score} | "
          f"depth {m} | {DEV} -> {a.out}", flush=True)
    run, t0, tlog = {}, time.time(), 0.0
    for qi in range(len(Q)):
        d, p = torch.topk(corpus.min_dist(Q[qi], a.score).mean(1), m, largest=False)
        run[query_ids[qi]] = [(doc_ids[j], -x) for j, x in zip(p.tolist(), d.tolist())]
        el = time.time() - t0
        if el - tlog > 10 or qi == len(Q) - 1:
            tlog = el
            print(f"queries {qi + 1}/{len(Q)} | {(qi + 1) / el:.1f} queries/s | ETA "
                  f"{fmt_eta(el / (qi + 1) * (len(Q) - qi - 1))}", flush=True)
    write_run(a.out, run, tag=f"exact_{a.score}")
    print(f"DONE exact_run -> {a.out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--score", choices=["l2", "maxsim"], required=True)
    ap.add_argument("--depth", type=int, default=1001)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
