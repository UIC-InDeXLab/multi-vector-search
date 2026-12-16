"""Convert embedding folders written by mvr-bench's encoder into an embedding folder of this repo (DATASETS.md).

  python src/prep/from_mvrbench.py --docs DOCS --queries QUERIES --out OUT

mvr-bench folders: DOCS/emb_NNNNN.npy (fp16 [vectors, 128] shards, split at document boundaries), DOCS/doclens.npy,
DOCS/ids.txt, DOCS/meta.json; QUERIES/emb.npy (fp16 [Q, 32, 128]), QUERIES/ids.txt, QUERIES/meta.json.
Document and query IDs there are strings; here they must be integers. So pids.i64 and qids.i64 hold the positions
0 … n−1 and 0 … Q−1, and the string IDs are copied to OUT/doc_ids.txt and OUT/query_ids.txt (line i = position i).
The shards are appended one at a time, in slices, so the corpus is never held in memory.
"""
import argparse, glob, json, os, shutil, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.log import fmt_eta

ap = argparse.ArgumentParser()
ap.add_argument("--docs", required=True)
ap.add_argument("--queries", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
docs, queries = os.path.abspath(a.docs), os.path.abspath(a.queries)
if os.path.exists(a.out):
    sys.exit(f"{a.out} exists; not overwriting")


def lines(path):
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)


# ---- checks that need no writing
revs = [json.load(open(f"{d}/meta.json")).get("checkpoint_revision") for d in (docs, queries)]
assert revs[0] == revs[1], f"checkpoint_revision differs: docs {revs[0]}, queries {revs[1]}"
lens = np.load(f"{docs}/doclens.npy")
assert lens.ndim == 1 and len(lens) > 0 and int(lens.min()) >= 1, "every document needs at least one vector"
assert int(lens.max()) < 2 ** 31
n, nv = len(lens), int(lens.astype(np.int64).sum())
Q = np.load(f"{queries}/emb.npy", mmap_mode="r")
assert Q.ndim == 3 and Q.shape[1:] == (32, 128) and Q.dtype == np.float16, f"queries: {Q.shape} {Q.dtype}"
assert lines(f"{docs}/ids.txt") == n, f"{docs}/ids.txt: {lines(f'{docs}/ids.txt')} lines, {n} documents"
assert lines(f"{queries}/ids.txt") == len(Q), f"{queries}/ids.txt: {lines(f'{queries}/ids.txt')} lines, {len(Q)} queries"
shards = sorted(glob.glob(f"{docs}/emb_*.npy"))
assert shards, f"no emb_*.npy in {docs}"

# ---- write
os.makedirs(a.out)
rows, t0, tlog = 0, time.time(), 0.0
with open(f"{a.out}/doc_emb.f16", "wb") as f:
    for k, p in enumerate(shards):
        E = np.load(p, mmap_mode="r")
        assert E.ndim == 2 and E.shape[1] == 128 and E.dtype == np.float16, f"{p}: {E.shape} {E.dtype}"
        for s in range(0, len(E), 1 << 20):
            np.ascontiguousarray(E[s:s + (1 << 20)]).tofile(f)
        rows += len(E)
        el = time.time() - t0
        if el - tlog > 10 or k == len(shards) - 1:
            tlog = el
            print(f"shards {k + 1}/{len(shards)} | {rows:,}/{nv:,} vectors ({100 * rows / nv:.1f}%) | "
                  f"ETA {fmt_eta(el / rows * max(nv - rows, 0))}", flush=True)
assert rows == nv, f"doclens.npy sums to {nv:,} vectors, the shards hold {rows:,}"
lens.astype(np.int32).tofile(f"{a.out}/doclens.i32")
np.arange(n, dtype=np.int64).tofile(f"{a.out}/pids.i64")
np.ascontiguousarray(Q).tofile(f"{a.out}/query_emb.f16")
np.arange(len(Q), dtype=np.int64).tofile(f"{a.out}/qids.i64")
shutil.copyfile(f"{docs}/ids.txt", f"{a.out}/doc_ids.txt")
shutil.copyfile(f"{queries}/ids.txt", f"{a.out}/query_ids.txt")
json.dump(dict(from_mvrbench=dict(docs=docs, queries=queries), n_docs=n, n_vectors=nv, n_queries=len(Q),
               checkpoint_revision=revs[0]), open(f"{a.out}/meta.json", "w"), indent=1)
print(f"{a.out}: {n:,} documents, {nv:,} vectors, {len(Q)} queries")
