from mvrbench.io import read_qrels, read_run, remove_self_hits, sort_ranking, write_run


def test_ties_broken_by_doc_id_descending():
    assert sort_ranking([("a", 5.0), ("z", 5.0), ("m", 1.0)]) == [("z", 5.0), ("a", 5.0), ("m", 1.0)]


def test_run_roundtrip_full_precision_and_truncation(tmp_path):
    s1, s2 = 30.123456954956055, 30.123456954956052  # equal to 6 decimals
    path = tmp_path / "run.trec"
    write_run(str(path), {"q": [("d1", s2), ("d2", s1), ("d3", 1.0)]}, tag="t", k=2)
    run, problems = read_run(str(path))
    assert run == {"q": [("d2", s1), ("d1", s2)]}
    assert problems == {"duplicates": {}, "nonfinite": {}}


def test_read_run_reports_duplicates_and_nonfinite(tmp_path):
    path = tmp_path / "run.trec"
    path.write_text("q Q0 d1 1 3.0 t\nq Q0 d1 2 2.0 t\nq Q0 d2 3 nan t\n")
    run, problems = read_run(str(path))
    assert run == {"q": [("d1", 3.0)]}
    assert problems == {"duplicates": {"q": ["d1"]}, "nonfinite": {"q": ["d2"]}}


def test_remove_self_hits():
    assert remove_self_hits({"q": [("q", 9.0), ("d", 8.0)]}) == ({"q": [("d", 8.0)]}, 1)


def test_read_qrels(tmp_path):
    path = tmp_path / "test.tsv"
    path.write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td2\t0\nq2\td3\t1\n")
    assert read_qrels(str(path)) == {"q1": {"d1": 1, "d2": 0}, "q2": {"d3": 1}}
