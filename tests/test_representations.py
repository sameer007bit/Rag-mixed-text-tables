from pathlib import Path
from src.ingestion.parser import load_documents, iter_blocks
from src.representations.reps import (build_chunks, table_raw_text,
                                      table_markdown, table_row_serial,
                                      table_nl_summary, METHODS)
from src.generation.reader import parse_chunk

ROOT = Path(__file__).resolve().parents[1]
DOCS = load_documents(ROOT / "data/raw/documents.json")


def test_prose_identical_across_methods():
    d = DOCS[0]
    prose = {m: [c["text"] for c in build_chunks(d, m)
                 if c["kind"] == "prose"] for m in METHODS}
    ref = prose[METHODS[0]]
    assert all(prose[m] == ref for m in METHODS)


def _records_match_table(tbl, records):
    key_i = tbl["headers"].index(tbl["key_col"])
    by_key = {str(r[key_i]): r for r in tbl["rows"]}
    assert len(records) == len(tbl["rows"])
    for rec in records:
        row = by_key[str(rec[tbl["key_col"]])]
        for h, v in zip(tbl["headers"], row):
            got = rec[h]
            if isinstance(v, (int, float)):
                assert abs(float(got) - float(v)) < 1e-9
            else:
                assert str(got) == str(v)


def test_raw_and_markdown_round_trip():
    """Structured content must be recoverable from raw/markdown chunks."""
    for d in DOCS:
        for t in iter_blocks(d, "table"):
            for text in (table_raw_text(t), table_markdown(t)):
                p = parse_chunk({"text": text})
                assert p["caption"] == t["caption"]
                _records_match_table(t, p["records"])


def test_row_serialization_round_trip():
    for d in DOCS:
        for t in iter_blocks(d, "table"):
            recs = []
            for line in table_row_serial(t):
                p = parse_chunk({"text": line})
                assert p["caption"] == t["caption"]
                recs.extend(p["records"])
            _records_match_table(t, recs)


def test_summary_contains_aggregates():
    for d in DOCS:
        for t in iter_blocks(d, "table"):
            p = parse_chunk({"text": table_nl_summary(t)})
            kinds = {(f["kind"], f["col"]) for f in p["facts"]}
            for ci, h in enumerate(t["headers"]):
                vals = [r[ci] for r in t["rows"]]
                if h != t["key_col"] and all(
                        isinstance(v, (int, float)) for v in vals):
                    for kind in ("max", "min", "avg", "total"):
                        assert (kind, h) in kinds


def test_chunk_provenance():
    for m in METHODS:
        for d in DOCS:
            for c in build_chunks(d, m):
                assert c["source_blocks"]
                assert c["doc_id"] == d["doc_id"]
