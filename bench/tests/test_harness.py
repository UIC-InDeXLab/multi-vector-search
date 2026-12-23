import json
import os

import numpy as np
import pytest

from mvrbench import harness
from mvrbench.io import read_run
from mvrbench.testmethods import Null

EXACT = {"method": "mvrbench.testmethods:Exact", "params": {}}
NULL = {"method": "mvrbench.testmethods:Null", "params": {}}
DOCLENS = [3, 1, 5, 2, 4, 2]  # shard 0: docs 0-2, shard 1: docs 3-5
SUMMARY_KEYS = {"method", "params", "index_dir", "queries_dir", "k", "k_requested", "n_queries", "latency_ms", "p50_ms",
                "p95_ms", "p99_ms", "load_time_s", "peak_rss_bytes", "deterministic", "threads_seen",
                "environment"}


class Bad(Null):
    """Returns params["positions"] for every query."""

    def search(self, q, k):
        pos = np.array(self.params["positions"], dtype=np.int64)
        return pos, np.zeros(len(pos), dtype=np.float32)


def write_ids(folder, ids):
    with open(os.path.join(folder, "ids.txt"), "w", encoding="utf-8") as f:
        f.writelines(i + "\n" for i in ids)


@pytest.fixture
def data(tmp_path):
    rng = np.random.default_rng(0)
    docs, queries = tmp_path / "docs", tmp_path / "queries"
    docs.mkdir()
    queries.mkdir()
    D = rng.standard_normal((sum(DOCLENS), 8)).astype(np.float16)
    np.save(docs / "emb_00000.npy", D[:9])
    np.save(docs / "emb_00001.npy", D[9:])
    np.save(docs / "doclens.npy", np.array(DOCLENS, dtype=np.int32))
    doc_ids = ["d007", "d003", "d010", "d001", "d042", "d005"]
    write_ids(docs, doc_ids)
    Q = rng.standard_normal((3, 4, 8)).astype(np.float16)
    np.save(queries / "emb.npy", Q)
    write_ids(queries, ["q2", "q10", "q1"])
    return tmp_path, D, Q, doc_ids


def test_exact_matches_brute_force(data):
    tmp, D, Q, doc_ids = data
    harness.build(EXACT, tmp / "docs", tmp / "index", 1)
    summary = harness.search(EXACT, tmp / "index", tmp / "queries", 3, tmp / "out")

    run, _ = read_run(tmp / "out" / "run.trec")
    starts = np.concatenate([[0], np.cumsum(DOCLENS)])
    for qid, q in zip(["q2", "q10", "q1"], Q.astype(np.float64)):
        S = q @ D.astype(np.float64).T
        scores = [S[:, starts[j]:starts[j + 1]].max(axis=1).sum() for j in range(len(DOCLENS))]
        top = np.argsort(scores)[::-1][:3]
        assert [d for d, _ in run[qid]] == [doc_ids[j] for j in top]
        np.testing.assert_allclose([s for _, s in run[qid]], [scores[j] for j in top], rtol=1e-5)

    assert np.load(tmp / "out" / "timings.npy").shape == (3, 3)
    assert set(json.loads((tmp / "out" / "summary.json").read_text())) == SUMMARY_KEYS
    assert summary["deterministic"] is True


def test_remove_self_requests_k_plus_one(data):
    tmp = data[0]
    harness.build(EXACT, tmp / "docs", tmp / "index", 1)
    harness.search(EXACT, tmp / "index", tmp / "queries", 3, tmp / "out", remove_self=True)
    run, _ = read_run(tmp / "out" / "run.trec")
    assert {qid: len(r) for qid, r in run.items()} == {"q2": 4, "q10": 4, "q1": 4}
    summary = json.loads((tmp / "out" / "summary.json").read_text())
    assert summary["k"] == 3 and summary["k_requested"] == 4

def test_index_bytes_counts_symlinks(data):
    tmp = data[0]
    info = harness.build(EXACT, tmp / "docs", tmp / "index", 1)
    shards = sum(os.path.getsize(tmp / "docs" / f) for f in ("emb_00000.npy", "emb_00001.npy"))
    assert info["index_bytes"] >= shards
    assert json.loads((tmp / "index" / "build.json").read_text())["index_bytes"] == info["index_bytes"]


def test_build_records_docs_origin(data, monkeypatch):
    tmp = data[0]
    monkeypatch.setenv("MVR_DOCS_ORIGIN", "/scratch/emb/arguana/docs")
    info = harness.build(NULL, tmp / "docs", tmp / "index", 1)
    assert info["docs_dir"] == "/scratch/emb/arguana/docs"
    assert info["environment"]["env"]["MVR_DOCS_ORIGIN"] == "/scratch/emb/arguana/docs"


def test_null(data):
    tmp = data[0]
    harness.build(NULL, tmp / "docs", tmp / "index", 1)
    harness.search(NULL, tmp / "index", tmp / "queries", 10, tmp / "out")
    assert (tmp / "out" / "run.trec").read_text() == ""
    assert set(json.loads((tmp / "out" / "summary.json").read_text())) == SUMMARY_KEYS


def test_existing_index_dir_fails(data):
    tmp = data[0]
    (tmp / "index").mkdir()
    with pytest.raises(FileExistsError):
        harness.build(NULL, tmp / "docs", tmp / "index", 1)


def test_existing_out_dir_fails(data):
    tmp = data[0]
    harness.build(NULL, tmp / "docs", tmp / "index", 1)
    (tmp / "out").mkdir()
    with pytest.raises(FileExistsError):
        harness.search(NULL, tmp / "index", tmp / "queries", 10, tmp / "out")


def test_method_mismatch_fails(data):
    tmp = data[0]
    harness.build(NULL, tmp / "docs", tmp / "index", 1)
    with pytest.raises(ValueError, match="built with"):
        harness.search(EXACT, tmp / "index", tmp / "queries", 10, tmp / "out")


@pytest.mark.parametrize("positions", [[0, 6], [-1], [2, 2]])  # 6 docs: out of range, negative, duplicate
def test_invalid_positions_raise(data, positions):
    tmp = data[0]
    config = {"method": f"{__name__}:Bad", "params": {"positions": positions}}
    harness.build(config, tmp / "docs", tmp / "index", 1)
    with pytest.raises(ValueError, match="query q2"):
        harness.search(config, tmp / "index", tmp / "queries", 3, tmp / "out")
    assert not (tmp / "out").exists()
