"""HNSW-TA: one HNSW index over every document vector, per-query-vector lists, Fagin's threshold algorithm.

Our own engine on faiss and NumPy; no upstream code. The reference is src/hnsw_ta.py of
iraklis07/multi-vector-search (branch phase0, e44e580), stage 1 with --score maxsim. See NOTES.md.

Per query: each query vector's HNSW hits become a list of documents sorted by that vector's best inner
product with the document (one column of a table). Read row by row, every newly seen document is scored
exactly (MaxSim); stop when the k-th best score is >= U(t), U(t) = sum of row t's values. The lists,
the stop row, the documents scored and the answer are the reference's.
"""

import glob
import os
import shutil
import time

import faiss
import numpy as np

from mvrbench.harness import Method

SLICE = 1 << 20  # vectors converted to float32 per index.add call
FALLBACK_DOCS = 8192  # documents per scoring batch in the full-scan fallback


def drop_cache(path):
    """Drop a file's pages from the page cache (POSIX_FADV_DONTNEED)."""
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def topk_merge(top, s, k):
    """The k largest of top and s (unordered)."""
    x = np.concatenate([top, s])
    return x if len(x) <= k else np.partition(x, len(x) - k)[len(x) - k:]


class HnswTA(Method):
    def build(self, docs_dir, index_dir, threads):
        p = self.params
        faiss.omp_set_num_threads(threads)
        # With Python's Ctrl-C hook, faiss splits work into tiny blocks and runs ~10x slower (reference, :48).
        faiss.InterruptCallback.clear_instance()
        paths = sorted(glob.glob(os.path.join(docs_dir, "emb_*.npy")))
        doclens = np.load(os.path.join(docs_dir, "doclens.npy"))
        dim = np.load(paths[0], mmap_mode="r").shape[1]
        index = faiss.IndexHNSWSQ(dim, faiss.ScalarQuantizer.QT_fp16, p.get("M", 32), faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = p.get("ef_construction", 200)

        train, need = [], p.get("train_size", 10000)
        for path in paths:
            if need <= 0:
                break
            train.append(np.asarray(np.load(path, mmap_mode="r")[:need], dtype=np.float32))
            need -= len(train[-1])
        index.train(np.concatenate(train))
        del train

        t = time.perf_counter()
        for path in paths:  # vector id = position in the concatenated shards
            s = np.load(path, mmap_mode="r")
            for i in range(0, len(s), SLICE):
                index.add(np.asarray(s[i:i + SLICE], dtype=np.float32))
            del s
            drop_cache(path)
            print(f"add: {index.ntotal:,} vectors, {time.perf_counter() - t:.0f} s", flush=True)
        if index.ntotal != int(doclens.sum()):
            raise ValueError(f"{index.ntotal} vectors in the shards, {int(doclens.sum())} in doclens.npy")
        faiss.write_index(index, os.path.join(index_dir, "hnsw.faiss"))
        shutil.copyfile(os.path.join(docs_dir, "doclens.npy"), os.path.join(index_dir, "doclens.npy"))

    def load(self, index_dir):
        p = self.params
        self.ef_min = p.get("ef_min", 1024)
        self.depth_cap = p.get("depth_cap", 65536)
        path = os.path.join(index_dir, "hnsw.faiss")
        self.index = faiss.read_index(path)
        drop_cache(path)  # the file is as large as the index
        faiss.InterruptCallback.clear_instance()

        # For QT_fp16 a vector's code is the vector in fp16: a view of the index's own storage, no copy.
        sq = faiss.downcast_index(self.index.storage)
        N, d = self.index.ntotal, self.index.d
        if sq.sq.qtype != faiss.ScalarQuantizer.QT_fp16 or sq.code_size != 2 * d or sq.codes.size() != N * 2 * d:
            raise ValueError("index storage is not fp16 scalar-quantizer codes")
        self.V = faiss.rev_swig_ptr(sq.codes.data(), N * 2 * d).view(np.float16).reshape(N, d)
        self.V.flags.writeable = False

        self.lens = np.load(os.path.join(index_dir, "doclens.npy")).astype(np.int64)
        self.offs = np.cumsum(self.lens) - self.lens  # offs[i] = first vector of document i
        self.n, self.N = len(self.lens), N
        if int(self.lens.sum()) != N:
            raise ValueError(f"{N} vectors in the index, {int(self.lens.sum())} in doclens.npy")
        self.score = np.full(self.n, np.nan, dtype=np.float32)  # exact scores of one query; NaN = not scored

    def maxsim(self, q, docs):
        """Exact MaxSim of q with each of docs (as Exact, src/mvrbench/testmethods.py)."""
        ln = self.lens[docs]
        starts = np.cumsum(ln) - ln
        rows = np.repeat(self.offs[docs] - starts, ln) + np.arange(int(starts[-1] + ln[-1]))
        S = q @ self.V[rows].astype(np.float32).T
        return np.maximum.reduceat(S, starts, axis=1).sum(axis=0)

    def hnsw(self, q, e):
        """One HNSW search of width e for every query vector, asking for e hits: (D, I, distances computed)."""
        self.index.hnsw.efSearch = e
        faiss.cvar.hnsw_stats.reset()
        D, I = self.index.search(q, e)
        return D, I, int(faiss.cvar.hnsw_stats.ndis)

    def table(self, D, I, l):
        """The depth-l table from the first 4 l hits of each query vector, as the reference (hnsw_lists).

        Column j: each document's first (best) hit among query vector j's first 4 l hits, in order, the
        first l of them; docs [l, 32] (-1 past a short column), vals [l, 32] inner products (a short column
        is padded with its last value).
        """
        docs = np.full((l, len(I)), -1, dtype=np.int64)
        vals = np.empty((l, len(I)), dtype=np.float32)
        for j in range(len(I)):
            ij, dj = I[j, :4 * l], D[j, :4 * l]
            ok = ij >= 0
            dc = np.searchsorted(self.offs, ij[ok], side="right") - 1
            first = np.sort(np.unique(dc, return_index=True)[1])[:l]
            m = len(first)
            docs[:m, j], vals[:m, j] = dc[first], dj[ok][first]
            vals[m:, j] = vals[m - 1, j]
        return docs, vals

    def run(self, q, k):
        """(positions int64, MaxSim float32, counters) for one query; best first, at most k.

        counters["scored"] is the array of every document scored, in the order scored.
        """
        score = self.score
        c = dict(docs_scored=0, vectors_scored=0, hnsw_ndis=0, searches=0, stop_row=0, depth=0, stopped=False)
        scored = []  # arrays of the documents scored, in order

        def score_docs(docs):
            score[docs] = self.maxsim(q, docs)
            scored.append(docs)
            c["docs_scored"] += len(docs)
            c["vectors_scored"] += int(self.lens[docs].sum())

        l, width = 1 << (k - 1).bit_length(), 0
        while l <= self.depth_cap:
            # One search of width e = max(4 l, ef_min), asking for e hits, serves every depth with 4 l <= e:
            # its first 4 l hits are those of a search asking for 4 l (the candidates explored don't depend
            # on the number asked for).
            if 4 * l > width:
                width = max(4 * l, self.ef_min)
                D, I, ndis = self.hnsw(q, width)
                c["hnsw_ndis"] += ndis
                c["searches"] += 1
            docs, vals = self.table(D, I, l)
            U = vals.sum(axis=1)  # a document not seen by row t has MaxSim <= U[t]
            c["depth"] = l

            # Documents in order of first appearance (row-major); bound[t] = number first seen in rows < t.
            flat = docs.ravel()
            at = np.nonzero(flat >= 0)[0]
            u, fi = np.unique(flat[at], return_index=True)
            first = at[fi]
            order = np.argsort(first)
            u = u[order]
            bound = np.searchsorted(first[order] // len(q), np.arange(l + 1))

            # Threshold algorithm, row by row: score the documents first seen in row t (scores are kept
            # across rounds), stop when the k-th best score of the table's documents so far is >= U[t].
            top = np.empty(0, dtype=np.float32)
            for t in range(l):
                new = u[bound[t]:bound[t + 1]]
                if len(new):
                    todo = new[np.isnan(score[new])]
                    if len(todo):
                        score_docs(todo)
                    top = topk_merge(top, score[new], k)
                if bound[t + 1] == self.n or (len(top) == k and top.min() >= U[t]):
                    c["stopped"], c["stop_row"] = True, t + 1
                    break
            if c["stopped"]:
                break
            l *= 2

        if not c["stopped"]:  # past depth_cap: score every document, exact answer
            rest = np.nonzero(np.isnan(score))[0]
            for i in range(0, len(rest), FALLBACK_DOCS):
                score_docs(rest[i:i + FALLBACK_DOCS])

        cand = np.concatenate(scored)
        c["scored"] = cand
        s = score[cand]
        score[cand] = np.nan  # ready for the next query
        if len(cand) > k:
            sel = np.argpartition(-s, k - 1)[:k]
            cand, s = cand[sel], s[sel]
        o = np.argsort(-s, kind="stable")
        return cand[o].astype(np.int64), s[o], c

    def search(self, q, k):
        pos, s, _ = self.run(q, k)
        return pos, s
