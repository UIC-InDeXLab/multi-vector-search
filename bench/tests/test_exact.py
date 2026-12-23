import json

import numpy as np
import pytest

pytest.importorskip("torch")

from mvrbench.exact import exact_topk, run_exact  # noqa: E402

# Two shards (8 + 12 documents), many of length 1.
DOCLENS = [3, 1, 1, 5, 2, 1, 4, 1, 1, 2, 1, 6, 1, 3, 1, 2, 1, 1, 4, 1]
N_QUERIES, QLEN, DIM = 20, 4, 8


@pytest.fixture
def data(tmp_path):
    rng = np.random.default_rng(0)
    docs, queries = tmp_path / "docs", tmp_path / "queries"
    docs.mkdir()
    queries.mkdir()
    D = rng.standard_normal((sum(DOCLENS), DIM)).astype(np.float16)
    split = sum(DOCLENS[:8])
    np.save(docs / "emb_00000.npy", D[:split])
    np.save(docs / "emb_00001.npy", D[split:])
    np.save(docs / "doclens.npy", np.array(DOCLENS, dtype=np.int32))
    Q = rng.standard_normal((N_QUERIES, QLEN, DIM)).astype(np.float16)
    np.save(queries / "emb.npy", Q)
    (docs / "ids.txt").write_text("".join(f"d{i:03d}\n" for i in range(len(DOCLENS))))
    (queries / "ids.txt").write_text("".join(f"q{i}\n" for i in range(N_QUERIES)))
    for folder in (docs, queries):
        (folder / "meta.json").write_text(json.dumps({"checkpoint_revision": "rev"}))
    return tmp_path, D, Q


def brute_force(D, Q):
    """(n_queries, n_docs) exact MaxSim, as testmethods.Exact.search."""
    offsets = np.concatenate([[0], np.cumsum(DOCLENS)[:-1]])
    return np.stack([np.maximum.reduceat(q.astype(np.float32) @ D.astype(np.float32).T, offsets, axis=1).sum(0)
                     for q in Q])


def test_exact_topk_matches_brute_force(data):
    tmp, D, Q = data
    depth = 12  # more than one chunk of documents (chunk_vectors 5) and one query batch (3)
    scores, positions = exact_topk(Q, str(tmp / "docs"), depth, query_batch=3, chunk_vectors=5, device="cpu")
    bf = brute_force(D, Q)
    expected = np.argsort(-bf, axis=1, kind="stable")[:, :depth]
    rows = np.arange(N_QUERIES)[:, None]
    assert positions.shape == scores.shape == (N_QUERIES, depth)
    assert np.all((positions == expected) | np.isclose(bf[rows, positions], bf[rows, expected], atol=1e-5))
    np.testing.assert_allclose(scores, bf[rows, expected], atol=1e-5)
    np.testing.assert_allclose(scores, bf[rows, positions], atol=1e-5)


def test_depth_beyond_corpus_returns_every_document_once(data):
    tmp, _, Q = data
    scores, positions = exact_topk(Q, str(tmp / "docs"), 100, query_batch=7, chunk_vectors=4, device="cpu")
    assert positions.shape == (N_QUERIES, len(DOCLENS))
    assert all(sorted(p) == list(range(len(DOCLENS))) for p in positions.tolist())
    assert np.all(np.isfinite(scores))


def read_lines(path):
    by_query = {}
    for line in path.read_text().splitlines():
        by_query.setdefault(line.split()[0], []).append(line)
    return by_query


def test_writer_prefix_and_refuses_existing(data):
    tmp, _, _ = data
    out = tmp / "exact" / "tiny"
    run_exact(tmp / "docs", tmp / "queries", out, ks=[2, 5], query_batch=3, chunk_vectors=5, device="cpu")
    k2, k5 = read_lines(out / "k2" / "run.trec"), read_lines(out / "k5" / "run.trec")
    assert sorted(k2) == sorted(k5) == sorted(f"q{i}" for i in range(N_QUERIES))
    for q in k2:
        assert len(k2[q]) == 3 and len(k5[q]) == 6
        assert k2[q] == k5[q][:3]
    summary = json.loads((out / "k2" / "summary.json").read_text())
    assert (summary["method"], summary["k"], summary["k_requested"], summary["depth"]) == ("mvrbench.exact", 2, 3, 6)

    out2 = tmp / "exact" / "other"
    (out2 / "k5").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        run_exact(tmp / "docs", tmp / "queries", out2, ks=[2, 5], device="cpu")
    assert sorted(p.name for p in out2.iterdir()) == ["k5"]
