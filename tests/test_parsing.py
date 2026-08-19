from pathlib import Path
from src.ingestion.parser import load_documents, load_questions, iter_blocks, get_table

ROOT = Path(__file__).resolve().parents[1]


def test_load_documents():
    docs = load_documents(ROOT / "data/raw/documents.json")
    assert len(docs) == 12
    for d in docs:
        assert d["blocks"], d["doc_id"]


def test_table_extraction():
    docs = load_documents(ROOT / "data/raw/documents.json")
    n_tables = 0
    for d in docs:
        for t in iter_blocks(d, "table"):
            n_tables += 1
            assert t["headers"] and t["rows"]
            assert all(len(r) == len(t["headers"]) for r in t["rows"])
            assert t["key_col"] in t["headers"]
    assert n_tables == 18


def test_get_table():
    docs = load_documents(ROOT / "data/raw/documents.json")
    d = docs[0]
    tid = next(iter_blocks(d, "table"))["table_id"]
    assert get_table(d, tid)["table_id"] == tid


def test_question_loading_schema():
    qs = load_questions(ROOT / "data/questions/questions.jsonl")
    assert len(qs) == 90
    for q in qs:
        for field in ("question_id", "document_id", "question", "category",
                      "gold_answer", "gold_evidence", "logical_form",
                      "relevant_table_ids"):
            assert field in q, (q.get("question_id"), field)
        assert q["gold_evidence"], q["question_id"]
