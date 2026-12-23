"""Exact ground truth (G2): the exact-MaxSim top documents of every query, on one GPU.

    mvrbench-exact --docs DOCS_DIR --queries QUERIES_DIR --out OUT_DIR [--ks 10 100 1000]
                   [--query-batch 512] [--chunk-vectors 262144]

One pass computes the top max(ks) + 1 per query; OUT_DIR/k<k>/run.trec holds its first k + 1
(the evaluator removes self-hits, then cuts to k), then OUT_DIR/k<k>/summary.json. float32
throughout, TF32 off. torch is imported inside the functions (it is in the encode extra).
"""

import argparse
import datetime
import glob
import json
import os
import platform
import sys
import time

import numpy as np

from .harness import _read_ids, environment
from .io import write_run


def exact_topk(Q, docs_dir, depth, query_batch, chunk_vectors, device):
    """Q: (n, query_len, dim) array. Returns (scores float32, positions int64), each (n, min(depth, n_docs)),
    best first. Each document vector is read from disk and moved to the device once."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    n, qlen, dim = Q.shape
    doclens = np.load(os.path.join(docs_dir, "doclens.npy")).astype(np.int64)
    offsets = np.concatenate([[0], np.cumsum(doclens)])
    Qd = torch.from_numpy(np.ascontiguousarray(Q).reshape(n * qlen, dim)).to(device).float()
    top_s = torch.full((n, depth), -float("inf"), dtype=torch.float32, device=device)
    top_p = torch.full((n, depth), -1, dtype=torch.int64, device=device)

    t0, doc = time.perf_counter(), 0
    for path in sorted(glob.glob(os.path.join(docs_dir, "emb_*.npy"))):
        E = np.load(path)
        base = offsets[doc]
        shard_end = int(np.searchsorted(offsets, base + len(E)))
        if shard_end >= len(offsets) or offsets[shard_end] != base + len(E):
            raise ValueError(f"{path}: {len(E)} vectors do not end at a document boundary (doclens.npy)")
        d0 = doc
        while d0 < shard_end:
            # Whole documents, at most chunk_vectors vectors (at least one document).
            d1 = min(shard_end, max(d0 + 1, int(np.searchsorted(offsets, offsets[d0] + chunk_vectors, "right")) - 1))
            nd = d1 - d0
            Dc = torch.from_numpy(E[offsets[d0] - base:offsets[d1] - base]).to(device).float()
            index = torch.repeat_interleave(torch.arange(nd, device=device),
                                            torch.from_numpy(doclens[d0:d1]).to(device))
            positions = torch.arange(d0, d1, device=device)
            for b0 in range(0, n, query_batch):
                b1 = min(n, b0 + query_batch)
                S = Qd[b0 * qlen:b1 * qlen] @ Dc.T
                M = torch.full((S.shape[0], nd), -float("inf"), dtype=torch.float32, device=device)
                M.scatter_reduce_(1, index.expand_as(S), S, "amax")
                del S
                s = torch.cat([top_s[b0:b1], M.view(b1 - b0, qlen, nd).sum(1)], 1)
                p = torch.cat([top_p[b0:b1], positions.expand(b1 - b0, nd)], 1)
                top_s[b0:b1], i = s.topk(depth, dim=1)
                top_p[b0:b1] = p.gather(1, i)
            d0 = d1
        doc = shard_end
        if device != "cpu":
            torch.cuda.synchronize()
        print(f"{os.path.basename(path)}: {doc}/{len(doclens)} documents, {time.perf_counter() - t0:.1f} s",
              flush=True)
    if doc != len(doclens):
        raise ValueError(f"{docs_dir}: shards hold {doc} documents, doclens.npy {len(doclens)}")
    m = min(depth, len(doclens))
    return top_s[:, :m].cpu().numpy(), top_p[:, :m].cpu().numpy()


def _checkpoint_revision(docs_dir, queries_dir):
    revs = []
    for d in (docs_dir, queries_dir):
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
            revs.append(json.load(f).get("checkpoint_revision"))
    if revs[0] != revs[1]:
        raise ValueError(f"checkpoint_revision differs: docs {revs[0]}, queries {revs[1]}")
    return revs[0]


def run_exact(docs_dir, queries_dir, out_dir, ks=(10, 100, 1000), query_batch=512, chunk_vectors=262144,
              device="cuda"):
    """Compute the top max(ks) + 1 once and write OUT_DIR/k<k>/{run.trec, summary.json} for every k."""
    import torch

    docs_dir, queries_dir = os.path.abspath(docs_dir), os.path.abspath(queries_dir)
    ks = sorted(set(ks))
    existing = [os.path.join(out_dir, f"k{k}") for k in ks if os.path.exists(os.path.join(out_dir, f"k{k}"))]
    if existing:
        raise FileExistsError(f"output exists: {', '.join(existing)}")
    revision = _checkpoint_revision(docs_dir, queries_dir)
    doc_ids, query_ids = _read_ids(docs_dir), _read_ids(queries_dir)
    Q = np.load(os.path.join(queries_dir, "emb.npy"))
    doclens = np.load(os.path.join(docs_dir, "doclens.npy"))
    if len(doc_ids) != len(doclens) or len(query_ids) != len(Q):
        raise ValueError("ids.txt and embeddings disagree in length")

    depth = ks[-1] + 1
    t = time.perf_counter()
    scores, positions = exact_topk(Q, docs_dir, depth, query_batch, chunk_vectors, device)
    seconds = time.perf_counter() - t
    print(f"total: {seconds:.1f} s", flush=True)

    run = {qid: [(doc_ids[p], s) for p, s in zip(positions[i].tolist(), scores[i].tolist())]
           for i, qid in enumerate(query_ids)}
    common = {
        "n_queries": len(query_ids),
        "docs_dir": docs_dir, "queries_dir": queries_dir, "n_docs": len(doc_ids), "n_vectors": int(doclens.sum()),
        "query_vectors": int(Q.shape[1]), "depth": depth, "query_batch": query_batch, "chunk_vectors": chunk_vectors,
        "dtype": "float32", "tf32": False,
        "device": torch.cuda.get_device_name() if device != "cpu" else "cpu",
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "seconds": seconds, "checkpoint_revision": revision, "environment": environment(),
    }
    for k in ks:
        k_dir = os.path.join(out_dir, f"k{k}")
        os.makedirs(k_dir)
        write_run(os.path.join(k_dir, "run.trec"), run, tag="exact", k=k + 1)
        with open(os.path.join(k_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump({"method": "mvrbench.exact", "k": k, "k_requested": k + 1, **common}, f, indent=2)


def main(argv=None):
    p = argparse.ArgumentParser(prog="mvrbench-exact", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--docs", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ks", type=int, nargs="+", default=[10, 100, 1000])
    p.add_argument("--query-batch", type=int, default=512)
    p.add_argument("--chunk-vectors", type=int, default=262144)
    a = p.parse_args(argv)
    import torch

    if not torch.cuda.is_available():
        sys.exit("mvrbench-exact: CUDA is not available")
    run_exact(a.docs, a.queries, a.out, a.ks, a.query_batch, a.chunk_vectors, device="cuda")


if __name__ == "__main__":
    main()
