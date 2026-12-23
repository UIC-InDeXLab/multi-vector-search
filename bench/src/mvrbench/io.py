"""Run files (TREC format) and qrels (BEIR format).

Run file, one line per retrieved document::

    query_id Q0 doc_id rank score tag

Order is defined by score: descending, ties broken by doc ID descending (as in
trec_eval). Scores are written with repr(), never rounded, so no artificial ties.

Qrels file (BEIR TSV), with a header line::

    query-id<TAB>corpus-id<TAB>score

Python >= 3.8, no dependencies: methods' environments import this module.
"""

import math

# A run maps query_id -> [(doc_id, score), ...] in evaluation order.


def sort_ranking(pairs):
    return sorted(((str(d), float(s)) for d, s in pairs), key=lambda x: (x[1], x[0]), reverse=True)


def write_run(path, run, tag, k=None):
    with open(path, "w", encoding="utf-8") as f:
        for qid in sorted(run):
            for rank, (did, score) in enumerate(sort_ranking(run[qid])[:k], start=1):
                f.write(f"{qid} Q0 {did} {rank} {score!r} {tag}\n")


def read_run(path):
    """Return (run, problems). Duplicate docs keep their best rank; NaN/inf scores are dropped."""
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                qid, _, did, rank, score, _ = line.split()
                rows.setdefault(qid, []).append((int(rank), did, float(score)))
    run, problems = {}, {"duplicates": {}, "nonfinite": {}}
    for qid, entries in rows.items():
        seen, kept = set(), []
        for _, did, score in sorted(entries):
            if not math.isfinite(score):
                problems["nonfinite"].setdefault(qid, []).append(did)
            elif did in seen:
                problems["duplicates"].setdefault(qid, []).append(did)
            else:
                seen.add(did)
                kept.append((did, score))
        run[qid] = sort_ranking(kept)
    return run, problems


def remove_self_hits(run):
    """Drop documents whose ID equals the query ID (BEIR rule for Quora and ArguAna)."""
    out = {q: [(d, s) for d, s in r if d != q] for q, r in run.items()}
    removed = sum(len(run[q]) - len(out[q]) for q in run)
    return out, removed


def read_qrels(path):
    """Read BEIR qrels TSV into {query_id: {doc_id: grade}}."""
    qrels = {}
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        if header[:2] != ["query-id", "corpus-id"]:
            raise ValueError(f"{path}: unexpected header {header}")
        for line in f:
            if line.strip():
                qid, did, grade = line.rstrip("\n").split("\t")
                qrels.setdefault(qid, {})[did] = int(float(grade))
    return qrels
