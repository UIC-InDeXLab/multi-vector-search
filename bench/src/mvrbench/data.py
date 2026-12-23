"""Dataset reading (BEIR layout) and LoTTE -> BEIR conversion.

BEIR layout: corpus.jsonl, queries.jsonl, qrels/<split>.tsv.

    python -m mvrbench.data lotte <lotte_split_dir> <out_dir>

Python >= 3.8, no dependencies.
"""

import argparse
import json
import os

from .io import read_qrels


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_corpus(path):
    """Return (ids, texts) in file order; text is "title | text" if the title is non-empty.

    Same join as ColBERT's own collection loader (colbert/evaluation/loaders.py:170).
    """
    ids, texts = [], []
    for rec in _read_jsonl(path):
        title = rec.get("title") or ""
        ids.append(str(rec["_id"]))
        texts.append(title + " | " + rec["text"] if title.strip() else rec["text"])
    return ids, texts


def read_queries(path, qrels):
    """Return (ids, texts) of the queries with at least one qrels score >= 1, in file order.

    `qrels` is the path of a BEIR qrels TSV. Fails if a qrels query is not in `path`.
    """
    judged = read_qrels(qrels)
    recs = _read_jsonl(path)
    missing = set(judged) - {str(r["_id"]) for r in recs}
    if missing:
        raise ValueError(f"{len(missing)} qrels queries missing from {path}, e.g. {sorted(missing)[:5]}")
    keep = {q for q, docs in judged.items() if any(g >= 1 for g in docs.values())}
    ids, texts = [], []
    for rec in recs:
        if str(rec["_id"]) in keep:
            ids.append(str(rec["_id"]))
            texts.append(rec["text"])
    return ids, texts


def count_dataset(dataset_dir, split):
    """Return (n_docs, n_queries) of a BEIR-layout folder: corpus docs, and judged queries of `split`."""
    n_docs = len(read_corpus(os.path.join(dataset_dir, "corpus.jsonl"))[0])
    n_queries = len(read_queries(os.path.join(dataset_dir, "queries.jsonl"),
                                 os.path.join(dataset_dir, "qrels", split + ".tsv"))[0])
    return n_docs, n_queries


def _read_tsv(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").split("\t", 1) for line in f if line.strip()]


def _write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def lotte_to_beir(lotte_split_dir, out_dir):
    """Convert a LoTTE split folder (e.g. lotte/pooled/dev, search queries) to BEIR layout."""
    collection = _read_tsv(os.path.join(lotte_split_dir, "collection.tsv"))
    questions = _read_tsv(os.path.join(lotte_split_dir, "questions.search.tsv"))
    qas = _read_jsonl(os.path.join(lotte_split_dir, "qas.search.jsonl"))

    if {q for q, _ in questions} != {str(r["qid"]) for r in qas}:
        raise ValueError("qids differ between questions.search.tsv and qas.search.jsonl")
    pids = {p for p, _ in collection}
    qrels = []
    for r in qas:
        for pid in dict.fromkeys(str(p) for p in r["answer_pids"]):
            if pid not in pids:
                raise ValueError(f"answer pid {pid} of query {r['qid']} not in collection.tsv")
            qrels.append((str(r["qid"]), pid))

    os.makedirs(os.path.join(out_dir, "qrels"))
    _write_jsonl(os.path.join(out_dir, "corpus.jsonl"),
                 ({"_id": p, "title": "", "text": t} for p, t in collection))
    _write_jsonl(os.path.join(out_dir, "queries.jsonl"), ({"_id": q, "text": t} for q, t in questions))
    with open(os.path.join(out_dir, "qrels", "dev.tsv"), "w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for q, p in qrels:
            f.write(f"{q}\t{p}\t1\n")
    return len(collection), len(questions), len(qrels)


def main(argv=None):
    p = argparse.ArgumentParser(description="Convert a dataset to BEIR layout.")
    p.add_argument("source", choices=["lotte"])
    p.add_argument("lotte_split_dir")
    p.add_argument("out_dir")
    a = p.parse_args(argv)
    n_docs, n_queries, n_qrels = lotte_to_beir(a.lotte_split_dir, a.out_dir)
    print(f"{a.out_dir}: {n_docs} docs, {n_queries} queries, {n_qrels} qrels")


if __name__ == "__main__":
    main()
