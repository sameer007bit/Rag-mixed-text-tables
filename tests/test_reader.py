from src.representations.reps import (table_markdown, table_row_serial,
                                      table_nl_summary, table_raw_text)
from src.generation.reader import DeterministicReader

TBL = {"table_id": "t1", "block_id": "t1", "key_col": "Product",
       "caption": "Widgets sold by TestCo",
       "headers": ["Product", "Price_USD", "Rating"],
       "rows": [["Alpha", 100, 4.5], ["Beta", 150, 4.8], ["Gamma", 80, 3.9]]}


def _chunk(text, cid="c1"):
    return {"chunk_id": cid, "doc_id": "d1", "kind": "table", "text": text,
            "source_blocks": ["t1"], "table_id": "t1"}


def test_cell_lookup_all_formats():
    r = DeterministicReader()
    lf = {"op": "cell", "entity": "Beta", "col": "Price_USD",
          "key_col": "Product", "scope": "TestCo",
          "caption": TBL["caption"]}
    for text in (table_markdown(TBL), table_raw_text(TBL)):
        res = r.answer(lf, [_chunk(text)])
        assert res["answer"] == "150"
        assert res["cited_chunk_ids"] == ["c1"]
    rows = [_chunk(t, f"c{i}") for i, t in enumerate(table_row_serial(TBL))]
    assert r.answer(lf, rows)["answer"] == "150"


def test_summary_loses_non_extreme_cells():
    r = DeterministicReader()
    chunk = _chunk(table_nl_summary(TBL))
    mid = {"op": "cell", "entity": "Alpha", "col": "Price_USD",
           "key_col": "Product", "scope": "TestCo",
           "caption": TBL["caption"]}
    assert r.answer(mid, [chunk])["answer"] is None  # 100 is not an extreme
    ext = {**mid, "entity": "Beta"}
    assert r.answer(ext, [chunk])["answer"] == "150"  # max is recoverable


def test_filtered_comparison():
    r = DeterministicReader()
    lf = {"op": "compare", "obj_col": "Rating", "objective": "max",
          "key_col": "Product", "scope": "TestCo", "caption": TBL["caption"],
          "filter": {"col": "Price_USD", "cmp": "<", "value": 150}}
    assert r.answer(lf, [_chunk(table_markdown(TBL))])["answer"] == "Alpha"
    # summary cannot answer a filtered comparison
    assert r.answer(lf, [_chunk(table_nl_summary(TBL))])["answer"] is None


def test_aggregation_partial_rows_is_wrong():
    r = DeterministicReader()
    lf = {"op": "agg", "agg": "avg", "col": "Price_USD",
          "key_col": "Product", "scope": "TestCo", "caption": TBL["caption"]}
    full = [_chunk(t, f"c{i}") for i, t in enumerate(table_row_serial(TBL))]
    assert r.answer(lf, full)["answer"] == "110"
    partial = full[:2]  # missing Gamma -> mean over 2 rows
    assert r.answer(lf, partial)["answer"] == "125"


def test_prose_fact():
    r = DeterministicReader()
    c = {"chunk_id": "p", "doc_id": "d", "kind": "prose",
         "text": "The national renewable energy program of Azuria was "
                 "established in 2003. The program is administered by the "
                 "National Energy Office, which coordinates planning.",
         "source_blocks": ["p1"], "table_id": None}
    lf = {"op": "prose", "fact": "established", "entity": "Azuria"}
    assert r.answer(lf, [c])["answer"] == "2003"
    lf2 = {"op": "prose", "fact": "agency", "entity": "Azuria"}
    assert r.answer(lf2, [c])["answer"] == "National Energy Office"


def test_no_evidence_no_answer():
    r = DeterministicReader()
    lf = {"op": "cell", "entity": "Beta", "col": "Price_USD",
          "key_col": "Product", "scope": "TestCo", "caption": TBL["caption"]}
    assert r.answer(lf, [])["answer"] is None
