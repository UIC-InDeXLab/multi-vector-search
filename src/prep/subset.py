"""Cut a small embedding folder (first N documents, first Q queries) out of a full one, for quick tests.

  python src/prep/subset.py --emb data/emb/lotte_lifestyle_dev --out data/emb/lotte_small --docs 20000 --queries 5

The output has the same files as src/prep/encode.py writes, so every stage runs on it unchanged.
"""
import argparse, json, os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--emb", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--docs", type=int, default=20000)
ap.add_argument("--queries", type=int, default=5)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
lens = np.fromfile(f"{a.emb}/doclens.i32", dtype=np.int32)[:a.docs]
nv = int(lens.astype(np.int64).sum())
V = np.memmap(f"{a.emb}/doc_emb.f16", dtype=np.float16, mode="r").reshape(-1, 128)[:nv]
Q = np.fromfile(f"{a.emb}/query_emb.f16", dtype=np.float16).reshape(-1, 32, 128)[:a.queries]
np.asarray(V).tofile(f"{a.out}/doc_emb.f16")
lens.tofile(f"{a.out}/doclens.i32")
Q.tofile(f"{a.out}/query_emb.f16")
np.fromfile(f"{a.emb}/qids.i64", dtype=np.int64)[:a.queries].tofile(f"{a.out}/qids.i64")
np.fromfile(f"{a.emb}/pids.i64", dtype=np.int64)[:a.docs].tofile(f"{a.out}/pids.i64")
meta = json.load(open(f"{a.emb}/meta.json"))
meta.update(subset_of=os.path.abspath(a.emb), n_docs=len(lens), n_vectors=nv, n_queries=len(Q))
json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
print(f"{a.out}: {len(lens):,} documents, {nv:,} vectors, {len(Q)} queries")
