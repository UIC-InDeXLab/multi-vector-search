"""ColBERTv2 encoding of a BEIR-layout dataset into the shared embedding files.

    mvrbench-encode docs    --dataset-dir D --out O [--doc-maxlen 180] [--bsize 64] [--shard-size 100000]
    mvrbench-encode queries --dataset-dir D --split S --out O [--query-maxlen 32] [--bsize 64]

Docs:    O/emb_NNNNN.npy (fp16, tokens x 128, corpus order), doclens.npy (int32), ids.txt, meta.json
Queries: O/emb.npy (fp16, n x query_maxlen x 128), ids.txt, meta.json
meta.json is written last: a folder without it is an incomplete run.
"""

import argparse
import datetime
import importlib.metadata
import json
import os
import platform

import numpy as np
import torch
import transformers
from colbert.infra import ColBERTConfig
from colbert.modeling.checkpoint import Checkpoint
from huggingface_hub import snapshot_download

from .data import read_corpus, read_queries

CHECKPOINT_REPO = "colbert-ir/colbertv2.0"
CHECKPOINT_REVISION = "c1e84128e85ef755c096a95bdb06b47793b13acf"


def load_checkpoint(**maxlen):
    """Checkpoint with its own settings, except the given doc_maxlen / query_maxlen."""
    path = snapshot_download(CHECKPOINT_REPO, revision=CHECKPOINT_REVISION)
    ckpt = Checkpoint(path, colbert_config=ColBERTConfig(**maxlen))
    return ckpt.cuda() if torch.cuda.is_available() else ckpt


def count_truncated(tokenizer, texts, maxlen):
    """Texts longer than maxlen - 1 tokens (with special tokens); ColBERT cuts there, then adds its marker."""
    return sum(len(ids) > maxlen - 1 for ids in tokenizer(texts)["input_ids"])


def provenance():
    colbert_url = importlib.metadata.distribution("colbert-ai").read_text("direct_url.json")
    return {
        "checkpoint": CHECKPOINT_REPO,
        "checkpoint_revision": CHECKPOINT_REVISION,
        "colbert_direct_url": json.loads(colbert_url) if colbert_url else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }


def _write_ids(path, ids):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(i + "\n" for i in ids)


def encode_docs(dataset_dir, out, doc_maxlen=180, bsize=64, shard_size=100_000):
    os.makedirs(out)
    ids, texts = read_corpus(os.path.join(dataset_dir, "corpus.jsonl"))
    _write_ids(os.path.join(out, "ids.txt"), ids)
    ckpt = load_checkpoint(doc_maxlen=doc_maxlen)

    doclens, n_truncated = [], 0
    for shard, start in enumerate(range(0, len(texts), shard_size)):
        chunk = texts[start:start + shard_size]
        D, lens = ckpt.docFromText(chunk, bsize=bsize, keep_dims="flatten")
        np.save(os.path.join(out, f"emb_{shard:05d}.npy"), D.cpu().half().numpy())
        doclens += lens
        n_truncated += count_truncated(ckpt.doc_tokenizer.tok, chunk, doc_maxlen)
        print(f"shard {shard}: {start + len(chunk)}/{len(texts)} docs", flush=True)

    doclens = np.array(doclens, dtype=np.int32)
    np.save(os.path.join(out, "doclens.npy"), doclens)
    return {"kind": "docs", "dataset_dir": os.path.abspath(dataset_dir), "split": None,
            "n": len(ids), "n_embeddings": int(doclens.sum()), "n_truncated": n_truncated,
            "doc_maxlen": doc_maxlen, "bsize": bsize, "shard_size": shard_size, "title_join": True}


def encode_queries(dataset_dir, split, out, query_maxlen=32, bsize=64):
    os.makedirs(out)
    ids, texts = read_queries(os.path.join(dataset_dir, "queries.jsonl"),
                              os.path.join(dataset_dir, "qrels", f"{split}.tsv"))
    _write_ids(os.path.join(out, "ids.txt"), ids)
    ckpt = load_checkpoint(query_maxlen=query_maxlen)

    Q = ckpt.queryFromText(texts, bsize=bsize, to_cpu=True)
    np.save(os.path.join(out, "emb.npy"), Q.half().numpy())
    return {"kind": "queries", "dataset_dir": os.path.abspath(dataset_dir), "split": split,
            "n": len(ids), "n_truncated": count_truncated(ckpt.query_tokenizer.tok, texts, query_maxlen),
            "query_maxlen": query_maxlen, "bsize": bsize}


def main(argv=None):
    p = argparse.ArgumentParser(description="Encode a BEIR-layout dataset with ColBERTv2.")
    sub = p.add_subparsers(dest="kind", required=True)
    d = sub.add_parser("docs")
    d.add_argument("--doc-maxlen", type=int, default=180)
    d.add_argument("--shard-size", type=int, default=100_000)
    q = sub.add_parser("queries")
    q.add_argument("--split", required=True)
    q.add_argument("--query-maxlen", type=int, default=32)
    for s in (d, q):
        s.add_argument("--dataset-dir", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--bsize", type=int, default=64)
    a = p.parse_args(argv)

    if a.kind == "docs":
        meta = encode_docs(a.dataset_dir, a.out, a.doc_maxlen, a.bsize, a.shard_size)
    else:
        meta = encode_queries(a.dataset_dir, a.split, a.out, a.query_maxlen, a.bsize)
    meta.update(provenance())
    with open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
