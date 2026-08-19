"""Table/prose representation strategies (the experimental variable).

Every strategy converts one document into a list of chunks:
    {chunk_id, doc_id, kind ('prose'|'table'), text,
     source_blocks (list of block_ids), table_id (or None)}

Prose handling is IDENTICAL across strategies (one chunk per paragraph);
only the table representation differs, so the comparison is controlled.
"""

METHODS = ["raw_text", "row_serial", "markdown", "nl_summary", "separate_index"]


def _prose_chunks(doc):
    out = []
    for b in doc["blocks"]:
        if b["type"] == "prose":
            out.append({"chunk_id": f"{b['block_id']}_chunk",
                        "doc_id": doc["doc_id"], "kind": "prose",
                        "text": b["text"], "source_blocks": [b["block_id"]],
                        "table_id": None})
    return out


def _fmt(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def table_raw_text(tbl):
    """Method A: raw extracted text -- caption, header line, pipe-joined rows."""
    lines = [tbl["caption"], " | ".join(tbl["headers"])]
    lines += [" | ".join(_fmt(v) for v in row) for row in tbl["rows"]]
    return "\n".join(lines)


def table_row_serial(tbl):
    """Method B: one natural-language sentence per row (list of texts)."""
    outs = []
    for row in tbl["rows"]:
        parts = [f"{h}: {_fmt(v)}" for h, v in zip(tbl["headers"], row)]
        outs.append(f"Row of table '{tbl['caption']}'. " + ". ".join(parts) + ".")
    return outs


def table_markdown(tbl):
    """Method C: GitHub-style Markdown table with caption."""
    head = "| " + " | ".join(tbl["headers"]) + " |"
    sep = "|" + "|".join([" --- "] * len(tbl["headers"])) + "|"
    rows = ["| " + " | ".join(_fmt(v) for v in row) + " |"
            for row in tbl["rows"]]
    return "\n".join([tbl["caption"], head, sep] + rows)


def table_nl_summary(tbl):
    """Method D: lossy natural-language summary (no LLM: deterministic
    template so the experiment is fully reproducible offline).

    Keeps: entity list, per-numeric-column min/max (with entity), average and
    total. Loses: individual cell values -- a deliberate information
    bottleneck characteristic of summary-based indexing."""
    key = tbl["key_col"]
    ki = tbl["headers"].index(key)
    entities = [str(r[ki]) for r in tbl["rows"]]
    sents = [f"This table, '{tbl['caption']}', lists {len(tbl['rows'])} "
             f"entries: {', '.join(entities)}."]
    for ci, h in enumerate(tbl["headers"]):
        if ci == ki:
            continue
        vals = [r[ci] for r in tbl["rows"]]
        if not all(isinstance(v, (int, float)) for v in vals):
            continue
        hi = max(range(len(vals)), key=lambda i: vals[i])
        lo = min(range(len(vals)), key=lambda i: vals[i])
        avg = sum(vals) / len(vals)
        sents.append(
            f"The highest {h} is {_fmt(vals[hi])}, recorded for "
            f"{entities[hi]}, and the lowest {h} is {_fmt(vals[lo])}, "
            f"recorded for {entities[lo]}. The average {h} is "
            f"{_fmt(round(avg, 2))} and the total {h} is "
            f"{_fmt(round(sum(vals), 2))}.")
    return " ".join(sents)


def build_chunks(doc, method):
    """Build the chunk list for one document under one representation."""
    chunks = _prose_chunks(doc)
    for b in doc["blocks"]:
        if b["type"] != "table":
            continue
        tid = b["table_id"]
        if method == "raw_text":
            chunks.append(_tchunk(doc, b, f"{tid}_raw", table_raw_text(b)))
        elif method in ("markdown", "separate_index"):
            # separate_index stores tables as Markdown in a dedicated index
            chunks.append(_tchunk(doc, b, f"{tid}_md", table_markdown(b)))
        elif method == "row_serial":
            for i, text in enumerate(table_row_serial(b)):
                chunks.append(_tchunk(doc, b, f"{tid}_row{i:02d}", text))
        elif method == "nl_summary":
            chunks.append(_tchunk(doc, b, f"{tid}_sum", table_nl_summary(b)))
        else:
            raise ValueError(f"unknown method {method}")
    return chunks


def _tchunk(doc, tbl, cid, text):
    return {"chunk_id": cid, "doc_id": doc["doc_id"], "kind": "table",
            "text": text, "source_blocks": [tbl["block_id"]],
            "table_id": tbl["table_id"]}
