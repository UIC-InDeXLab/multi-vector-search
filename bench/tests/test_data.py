import json

import pytest

from mvrbench.data import count_dataset, lotte_to_beir, read_corpus, read_queries


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_read_corpus_joins_non_empty_titles_and_keeps_string_ids(tmp_path):
    path = tmp_path / "corpus.jsonl"
    write_jsonl(path, [{"_id": "007", "title": "T", "text": "a"},
                       {"_id": "10", "title": "  ", "text": "b"},
                       {"_id": "2", "title": "", "text": "c"}])
    assert read_corpus(str(path)) == (["007", "10", "2"], ["T | a", "b", "c"])


def test_read_queries_keeps_file_order_and_drops_score_zero(tmp_path):
    queries, qrels = tmp_path / "queries.jsonl", tmp_path / "test.tsv"
    write_jsonl(queries, [{"_id": "q3", "text": "c"}, {"_id": "007", "text": "a"},
                          {"_id": "q0", "text": "zero"}, {"_id": "q9", "text": "unjudged"}])
    qrels.write_text("query-id\tcorpus-id\tscore\n007\td1\t1\nq0\td1\t0\nq3\td2\t2\nq3\td3\t0\n")
    assert read_queries(str(queries), str(qrels)) == (["q3", "007"], ["c", "a"])


def test_read_queries_fails_on_missing_query(tmp_path):
    queries, qrels = tmp_path / "queries.jsonl", tmp_path / "test.tsv"
    write_jsonl(queries, [{"_id": "q1", "text": "a"}])
    qrels.write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\nq2\td1\t1\n")
    with pytest.raises(ValueError):
        read_queries(str(queries), str(qrels))


def test_count_dataset(tmp_path):
    (tmp_path / "qrels").mkdir()
    write_jsonl(tmp_path / "corpus.jsonl", [{"_id": "d1", "title": "", "text": "a"},
                                            {"_id": "d2", "title": "", "text": "b"}])
    write_jsonl(tmp_path / "queries.jsonl", [{"_id": "q1", "text": "x"}, {"_id": "q2", "text": "y"},
                                             {"_id": "q3", "text": "z"}])
    (tmp_path / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\nq2\td2\t0\n")
    assert count_dataset(str(tmp_path), "test") == (2, 1)


def write_lotte(d, answer_pids):
    d.mkdir()
    (d / "collection.tsv").write_text("0\tfirst doc\n1\tsecond doc\n2\tthird doc\n")
    (d / "questions.search.tsv").write_text("5\twhat is b\n3\twhat is a\n")
    write_jsonl(d / "qas.search.jsonl", [{"qid": 3, "query": "what is a", "answer_pids": [0]},
                                         {"qid": 5, "query": "what is b", "answer_pids": answer_pids}])


def test_lotte_to_beir(tmp_path):
    write_lotte(tmp_path / "lotte", [2, 1])
    out = tmp_path / "beir"
    assert lotte_to_beir(str(tmp_path / "lotte"), str(out)) == (3, 2, 3)
    assert (out / "corpus.jsonl").read_text().splitlines()[1] == '{"_id": "1", "title": "", "text": "second doc"}'
    assert [json.loads(line) for line in (out / "queries.jsonl").read_text().splitlines()] == [
        {"_id": "5", "text": "what is b"}, {"_id": "3", "text": "what is a"}]
    assert (out / "qrels" / "dev.tsv").read_text() == "query-id\tcorpus-id\tscore\n3\t0\t1\n5\t2\t1\n5\t1\t1\n"
    assert read_corpus(str(out / "corpus.jsonl"))[1] == ["first doc", "second doc", "third doc"]


def test_lotte_to_beir_fails_on_unknown_answer_pid(tmp_path):
    write_lotte(tmp_path / "lotte", [9])
    with pytest.raises(ValueError):
        lotte_to_beir(str(tmp_path / "lotte"), str(tmp_path / "beir"))
