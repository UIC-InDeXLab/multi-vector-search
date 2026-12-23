"""Two methods that validate the harness: Null (the harness's own cost) and Exact (brute-force MaxSim)."""

import glob
import os

import numpy as np

from .harness import Method


class Null(Method):
    def build(self, docs_dir, index_dir, threads):
        pass

    def load(self, index_dir):
        pass

    def search(self, q, k):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)


class Exact(Method):
    def build(self, docs_dir, index_dir, threads):
        for path in sorted(glob.glob(os.path.join(docs_dir, "emb_*.npy"))) + [os.path.join(docs_dir, "doclens.npy")]:
            os.symlink(os.path.abspath(path), os.path.join(index_dir, os.path.basename(path)))

    def load(self, index_dir):
        shards = sorted(glob.glob(os.path.join(index_dir, "emb_*.npy")))
        self.D = np.concatenate([np.load(s) for s in shards]).astype(np.float32)
        doclens = np.load(os.path.join(index_dir, "doclens.npy"))
        self.offsets = np.concatenate([[0], np.cumsum(doclens)[:-1]]).astype(np.int64)

    def search(self, q, k):
        scores = np.maximum.reduceat(q @ self.D.T, self.offsets, axis=1).sum(axis=0)
        top = np.argpartition(-scores, k - 1)[:k] if k < len(scores) else np.arange(len(scores))
        top = top[np.argsort(-scores[top], kind="stable")]
        return top.astype(np.int64), scores[top].astype(np.float32)
