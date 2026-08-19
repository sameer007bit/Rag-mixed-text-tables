from src.evaluation.metrics import (answer_correct, covered,
                                    evidence_recall_at_k,
                                    table_retrieval_acc, citation_correct,
                                    latency_stats)


def test_answer_correct_numeric():
    assert answer_correct("150", "150")
    assert answer_correct("150.0", "150")
    assert answer_correct("4.5", "4.5")
    assert not answer_correct("151", "150")
    assert not answer_correct(None, "150")


def test_answer_correct_string():
    assert answer_correct(" Solar ", "solar")
    assert not answer_correct("Wind", "Solar")


def test_evidence_recall():
    ret = [{"source_blocks": ["b1"]}, {"source_blocks": ["b2", "b3"]}]
    assert evidence_recall_at_k(["b1", "b2"], ret, 2) == 1.0
    assert evidence_recall_at_k(["b1", "b2"], ret, 1) == 0.0  # strict coverage
    assert evidence_recall_at_k(["b4"], ret, 2) == 0.0


def test_table_retrieval_acc():
    ret = [{"source_blocks": ["t1"]}]
    assert table_retrieval_acc(["t1"], ret, 1) == 1.0
    assert table_retrieval_acc(["t2"], ret, 1) == 0.0
    assert table_retrieval_acc([], ret, 1) is None


def test_citation():
    cited = [{"source_blocks": ["p1", "t1"]}]
    assert citation_correct("x", ["p1", "t1"], cited)
    assert not citation_correct("x", ["p1", "t2"], cited)
    assert not citation_correct(None, ["p1"], cited)


def test_latency_stats():
    s = latency_stats([0.001, 0.002, 0.003])
    assert abs(s["mean_ms"] - 2.0) < 1e-9
    assert covered(["a"], [{"source_blocks": ["a", "b"]}])
