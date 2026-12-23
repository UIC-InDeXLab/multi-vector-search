"""Hand-computed cases for every rule of the evaluator."""

import json
import math

import pytest

pytest.importorskip("ir_measures")

from mvrbench.evaluate import evaluate, main  # noqa: E402
from mvrbench.io import write_run  # noqa: E402


def ranked(*docs):
    return [(d, 100.0 - i) for i, d in enumerate(docs)]


def test_missing_query_scores_zero():
    summary, _, report = evaluate({"q1": ranked("d1")}, 10, qrels={"q1": {"d1": 1}, "q2": {"d2": 1}})
    assert summary["RR@10"] == pytest.approx(0.5)
    assert report["missing"] == ["q2"]


def test_queries_without_relevant_docs_excluded():
    summary, _, report = evaluate({"q1": ranked("d1")}, 10, qrels={"q1": {"d1": 1}, "q2": {"d2": 0}})
    assert report["n_queries_labels"] == 1 and summary["RR@10"] == 1.0


def test_cutoffs():
    docs = [f"n{i}" for i in range(20)]
    docs[2], docs[11] = "r1", "r2"  # relevant at ranks 3 and 12
    qrels = {"q": {"r1": 1, "r2": 1}}
    s10, _, _ = evaluate({"q": ranked(*docs)}, 10, qrels=qrels)
    assert s10["RR@10"] == pytest.approx(1 / 3)
    assert s10["R@10"] == pytest.approx(0.5)
    assert s10["Success@5"] == 1.0
    assert s10["nDCG@10"] == pytest.approx((1 / math.log2(4)) / (1 + 1 / math.log2(3)))
    s100, _, _ = evaluate({"q": ranked(*docs)}, 100, qrels=qrels)
    assert s100["R@100"] == 1.0


def test_same_tie_order_for_all_metrics():
    run = {"q": [("a", 5.0), ("z", 5.0)]}  # tie: 'z' ranks first
    summary, _, _ = evaluate(run, 10, qrels={"q": {"a": 1}})
    assert summary["RR@10"] == pytest.approx(0.5)
    assert summary["nDCG@10"] == pytest.approx(1 / math.log2(3))


def test_self_hits_removed_before_truncation():
    run = {"q": ranked("q", *[f"n{i}" for i in range(9)], "r")}  # k+1 results, self at rank 1
    summary, _, report = evaluate(run, 10, qrels={"q": {"r": 1}}, remove_self=True)
    assert summary["R@10"] == 1.0 and report["self_hits_removed"] == 1


def test_exact_recall():
    exact = {"q": ranked(*[f"e{i}" for i in range(12)])}
    run = {"q": ranked("e0", "e1", "x", "e2", "e3", "e4", "y", "e5", "e6", "e7", "e8")}
    summary, _, _ = evaluate(run, 10, exact_run=exact)
    assert summary == {"ExactR@10": pytest.approx(0.8)}
    with pytest.raises(ValueError):
        evaluate(run, 10, exact_run={"q": ranked("e0")})


def test_cli(tmp_path):
    write_run(str(tmp_path / "run"), {"q1": ranked("d1"), "q2": ranked("x", "d2")}, tag="t")
    (tmp_path / "qrels.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\nq2\td2\t1\n")
    args = ["--run", str(tmp_path / "run"), "--k", "10", "--qrels", str(tmp_path / "qrels.tsv"),
            "--out", str(tmp_path / "out")]
    assert main(args) == 0
    assert main(args + ["--strict"]) == 1  # fewer than k results per query
    out = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert out["summary"]["RR@10"] == pytest.approx(0.75)
    assert out["report"]["short"] == {"q1": 1, "q2": 2}
