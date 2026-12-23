"""HNSW-TA against a port of the reference code and against brute force. Run: pytest"""

import faiss
import numpy as np
import pytest

from hnsw_ta.adapter import HnswTA

# 50 documents of mixed lengths, five of length 1; shards of 8 documents, so training (300 vectors) spans shards.
DOCLENS = [1, 9, 4, 17, 1, 6, 12, 3, 20, 1, 7, 5, 14, 2, 9, 1, 11, 8, 3, 16, 6, 1, 10, 4, 13,
           5, 18, 2, 7, 9, 3, 15, 6, 11, 4, 8, 19, 2, 5, 10, 7, 3, 12, 6, 9, 4, 14, 2, 8, 5]
BUILD = {"M": 8, "ef_construction": 40, "train_size": 300}
SEARCH = {"ef_min": 1024, "depth_cap": 65536}


def unit(rng, n, dim=128):
    X = rng.standard_normal((n, dim)).astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def write_docs(folder, doclens, dim, shard_docs, seed=0):
    """Unit fp16 vectors in shards of shard_docs documents. Each
    document's vectors scatter around a centre of its own, as token vectors do, so a query vector's hits
    bunch in few documents and some depth-l columns of 4 l hits are short (padded)."""
    rng = np.random.default_rng(seed)
    centres = np.repeat(unit(rng, len(doclens), dim), doclens, axis=0)
    X = centres + rng.standard_normal(centres.shape).astype(np.float32) / np.sqrt(dim)
    D = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float16)
    starts = np.concatenate([[0], np.cumsum(doclens)])
    for s, first in enumerate(range(0, len(doclens), shard_docs)):
        last = min(first + shard_docs, len(doclens))
        np.save(folder / f"emb_{s:05d}.npy", D[starts[first]:starts[last]])
    np.save(folder / "doclens.npy", np.array(doclens, dtype=np.int32))
    return D, starts


# Port of the reference, src/hnsw_ta.py of iraklis07/multi-vector-search at e44e580, --score maxsim, effort f 1:
# hnsw_lists (:74), ta_table (:114) and run's loop over depths with its union of scored documents (:153).
EFCAP = 1 << 18
LCAP = 65536


def ref_hnsw_lists(idx, q, l, f, offs, efmin=0):
    """Top-l distinct documents of each query vector from one search asking for 4 l vectors; vals = 2 - ip."""
    docs = np.full((l, len(q)), -1, dtype=np.int64)
    vals = np.zeros((l, len(q)), dtype=np.float32)
    kv = 4 * l
    idx.hnsw.efSearch = max(kv, efmin, min(f * kv, EFCAP))
    D, I = idx.search(q, kv)
    for j in range(len(q)):
        ok = I[j] >= 0
        v, d = I[j][ok], D[j][ok]
        dc = np.searchsorted(offs, v, side="right")  # offs = cumsum(doclens): vector id -> document id
        _, first = np.unique(dc, return_index=True)
        o = np.sort(first)[:l]
        docs[:len(o), j] = dc[o]
        vals[:len(o), j] = 2 - d[o]
        if len(o) < l:
            vals[len(o):, j] = vals[len(o) - 1, j]
    return docs, vals


def ref_ta_table(docs, vals, delta, K):
    n = len(delta)
    l = docs.shape[0]
    T = vals.mean(1)
    flat = docs.ravel()
    ok = flat >= 0
    u, fi = np.unique(flat[ok], return_index=True)
    first = np.nonzero(ok)[0][fi] // docs.shape[1] + 1
    order = np.argsort(first, kind="stable")
    fs, u = first[order], u[order]
    d_arr = delta[u]

    def stops(t):
        c = int(np.searchsorted(fs, t, side="right"))
        if c == n:
            return True
        return c >= K and np.partition(d_arr[:c], K - 1)[K - 1] <= T[t - 1]

    if not stops(l):
        return False, l, u
    lo, hi = 1, l
    while lo < hi:
        mid = (lo + hi) // 2
        if stops(mid):
            hi = mid
        else:
            lo = mid + 1
    return True, lo, u[:int(np.searchsorted(fs, lo, side="right"))]


def ref_run(idx, q, K, offs, efmin, delta):
    """(stopped, stop row, final depth, set of scored documents) of one query."""
    l, scored = 1 << (K - 1).bit_length(), set()
    while l <= LCAP:
        docs, vals = ref_hnsw_lists(idx, q, l, 1, offs, efmin=efmin)
        stopped, t, seen = ref_ta_table(docs, vals, delta, K)
        scored.update(seen.tolist())
        if stopped:
            return True, t, l, scored
        l *= 2
    return False, None, l // 2, scored


def check_against_reference(m, q, k):
    """m.run(q, k) vs the port on the same index, with exact distances by brute force (on the index's fp16
    vectors, as the reference: rho = 2 - best inner product per query vector, delta = mean of rho)."""
    M = np.maximum.reduceat(q @ m.V.astype(np.float32).T, m.offs, axis=1)  # [32, n]
    stopped, t, l, scored = ref_run(m.index, q, k, np.cumsum(m.lens), m.ef_min, (2 - M.T).mean(axis=1))
    pos, s, c = m.run(q, k)
    assert c["stopped"] == stopped and c["stop_row"] == t and c["depth"] == l
    assert len(c["scored"]) == len(scored) and set(c["scored"].tolist()) == scored
    full = M.sum(axis=0)
    cand = np.fromiter(scored, dtype=np.int64)
    top = cand[np.argsort(-full[cand], kind="stable")][:k]
    assert np.array_equal(pos, top)
    np.testing.assert_allclose(s, full[top], rtol=1e-5, atol=1e-5)
    return c


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    docs, index = tmp_path_factory.mktemp("docs"), tmp_path_factory.mktemp("index")
    D, starts = write_docs(docs, DOCLENS, 128, shard_docs=8)
    HnswTA(BUILD).build(str(docs), str(index), threads=1)
    return D, starts, str(index)


def loaded(built, **search):
    m = HnswTA({**SEARCH, **search})
    m.load(built[2])
    return m


def queries(n=6):
    """n queries of 32 unit vectors, each near the centre of one of 4 documents (write_docs' centres)."""
    centres = unit(np.random.default_rng(0), len(DOCLENS))
    out = []
    for i in range(n):
        rng = np.random.default_rng(100 + i)
        X = centres[np.resize(rng.choice(len(DOCLENS), 4, replace=False), 32)]
        X = X + rng.standard_normal(X.shape).astype(np.float32) / np.sqrt(X.shape[1])
        out.append(np.ascontiguousarray(X / np.linalg.norm(X, axis=1, keepdims=True), dtype=np.float32))
    return out


def brute(q, D, starts):
    """MaxSim of q with every document, on the fp16 vectors."""
    return np.maximum.reduceat(q @ D.astype(np.float32).T, starts[:-1], axis=1).sum(axis=0)


def assert_exact_top(pos, scores, q, D, starts, k):
    s = brute(q, D, starts)
    top = np.argsort(-s, kind="stable")[:k]
    assert pos.dtype == np.int64 and scores.dtype == np.float32
    assert np.array_equal(pos, top)  # random vectors: no exact ties
    np.testing.assert_allclose(scores, s[top], rtol=1e-5, atol=1e-5)


def test_fp16_view_is_the_input_vectors_without_copy(built):
    D, _, _ = built
    m = loaded(built)
    assert m.V.dtype == np.float16 and m.V.shape == D.shape
    assert np.array_equal(m.V.view(np.uint16), D.view(np.uint16))
    assert m.V.ctypes.data == int(faiss.downcast_index(m.index.storage).codes.data())


def test_exact_when_the_search_sees_every_vector(built):
    D, starts, _ = built
    m = loaded(built, ef_min=len(D))
    for k in (1, 5, 10):
        for q in queries():
            pos, scores = m.search(q, k)
            assert_exact_top(pos, scores, q, D, starts, k)
    assert np.isnan(m.score).all()  # the scratch scores are reset after each query


def test_depth_cap_falls_back_to_the_exact_top_k(built):
    D, starts, _ = built
    m = loaded(built, depth_cap=8)  # k 10 needs depth 16
    for q in queries():
        pos, scores, c = m.run(q, 10)
        assert not c["stopped"] and c["docs_scored"] == len(DOCLENS) and c["vectors_scored"] == len(D)
        assert_exact_top(pos, scores, q, D, starts, 10)


def test_k_larger_than_the_corpus_returns_every_document_once(built):
    D, starts, _ = built
    m = loaded(built)
    for q in queries():
        pos, scores = m.search(q, 100)
        assert sorted(pos.tolist()) == list(range(len(DOCLENS)))
        np.testing.assert_allclose(scores, brute(q, D, starts)[pos], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("ef_min", [16, 1024])
def test_lists_equal_the_references_repeated_searches(built, ef_min):
    """One search per width (kept hits) gives the lists of the reference's one search per depth."""
    m = loaded(built, ef_min=ef_min)
    searches = short = 0
    for q in queries():
        width = 0
        for l in (1, 2, 4, 8, 16, 32, 64, 128):  # 4 l up to 512, past the 378 vectors
            if 4 * l > width:
                width = max(4 * l, ef_min)
                D, I, _ = m.hnsw(q, width)
                searches += 1
            docs, vals = m.table(D, I, l)
            ref_docs, ref_vals = ref_hnsw_lists(m.index, q, l, 1, np.cumsum(m.lens), efmin=ef_min)
            assert np.array_equal(docs, ref_docs) and np.array_equal(2 - vals, ref_vals)
            short += int((docs == -1).any())
    # ef_min 16: widths 16 (l 1-4), 32, 64, 128, 256, 512; ef_min 1024: one width serves every depth.
    assert searches == len(queries()) * (6 if ef_min == 16 else 1)
    assert short  # the fixture has short (padded) columns


@pytest.mark.parametrize("ef_min", [16, 1024])
def test_run_equals_the_reference(built, ef_min):
    """Stop row, documents scored and answer equal the reference's, for k needing one or more rounds."""
    m = loaded(built, ef_min=ef_min)
    rounds = []
    for q in queries():
        for k in (1, 3, 10):
            c = check_against_reference(m, q, k)
            rounds.append(c["depth"] > 1 << (k - 1).bit_length())
    assert any(rounds)  # some queries needed a second round
