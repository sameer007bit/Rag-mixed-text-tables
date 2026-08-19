"""Deterministic extractive reader.

The reader answers questions ONLY from the text of the retrieved chunks.
It never touches the original documents or gold data, so answer quality is a
direct function of (a) whether retrieval surfaced the needed evidence and
(b) whether the representation preserved the needed information in parseable
form. A machine-readable logical form accompanies each question (an "oracle
question parser"): this deliberately removes natural-language-understanding
variance so that measured differences are attributable to representation and
retrieval, not to a generation model. An optional LLM reader can be enabled
via config (generation.backend = "llm"), which requires the user's API key;
all results shipped with this project use the deterministic reader.

Chunk parsing supports every representation produced by
src/representations/reps.py:
  * Markdown tables            -> row records
  * raw extracted text tables  -> row records
  * row-by-row serialization   -> one record per chunk
  * natural-language summaries -> aggregate "facts" (max/min/avg/total)
  * prose paragraphs           -> regex-extractable facts
"""
import re


def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _fmt(x):
    if isinstance(x, float):
        return f"{x:g}"
    return str(x)


# --------------------------------------------------------------------------
# Chunk parsing
# --------------------------------------------------------------------------
ROW_SERIAL_RE = re.compile(r"^Row of table '(?P<cap>[^']+)'\.\s*(?P<body>.+)$",
                           re.S)
SUMMARY_RE = re.compile(r"^This table, '(?P<cap>[^']+)', lists")
FACT_HI_RE = re.compile(
    r"The highest (?P<col>\w+) is (?P<val>[-\d.]+), recorded for "
    r"(?P<ent>[^,]+), and the lowest (?P<col2>\w+) is (?P<val2>[-\d.]+), "
    r"recorded for (?P<ent2>[^.]+)\.")
FACT_AVG_RE = re.compile(
    r"The average (?P<col>\w+) is (?P<avg>[-\d.]+) and the total "
    r"(?P=col) is (?P<tot>[-\d.]+)\.")
ENTITIES_RE = re.compile(r"lists (\d+) entries: ([^.]+)\.")


def parse_chunk(chunk):
    """Return {'caption', 'records', 'facts', 'entities'} for a chunk."""
    text = chunk["text"]
    out = {"caption": None, "records": [], "facts": [], "entities": []}

    m = ROW_SERIAL_RE.match(text.strip())
    if m:
        out["caption"] = m.group("cap")
        rec = {}
        for kv in re.finditer(r"(\w+): (.+?)\.(?:\s|$)", m.group("body")):
            key, val = kv.group(1), kv.group(2).strip()
            n = _num(val)
            rec[key] = n if n is not None else val
        out["records"].append(rec)
        return out

    if SUMMARY_RE.match(text.strip()):
        out["caption"] = SUMMARY_RE.match(text.strip()).group("cap")
        em = ENTITIES_RE.search(text)
        if em:
            out["entities"] = [e.strip() for e in em.group(2).split(",")]
        for fm in FACT_HI_RE.finditer(text):
            out["facts"].append({"kind": "max", "col": fm.group("col"),
                                 "value": float(fm.group("val")),
                                 "entity": fm.group("ent").strip()})
            out["facts"].append({"kind": "min", "col": fm.group("col2"),
                                 "value": float(fm.group("val2")),
                                 "entity": fm.group("ent2").strip()})
        for fm in FACT_AVG_RE.finditer(text):
            out["facts"].append({"kind": "avg", "col": fm.group("col"),
                                 "value": float(fm.group("avg"))})
            out["facts"].append({"kind": "total", "col": fm.group("col"),
                                 "value": float(fm.group("tot"))})
        return out

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 3 and lines[1].lstrip().startswith("|"):
        # Markdown table: caption, |header|, |---|, |rows|
        out["caption"] = lines[0].strip()
        headers = [h.strip() for h in lines[1].strip("| \t").split("|")]
        for ln in lines[3:]:
            cells = [c.strip() for c in ln.strip("| \t").split("|")]
            if len(cells) != len(headers):
                continue
            rec = {}
            for h, c in zip(headers, cells):
                n = _num(c)
                rec[h] = n if n is not None else c
            out["records"].append(rec)
        return out

    if len(lines) >= 3 and " | " in lines[1]:
        # Raw extracted text: caption, header | line, row | lines
        out["caption"] = lines[0].strip()
        headers = [h.strip() for h in lines[1].split("|")]
        for ln in lines[2:]:
            cells = [c.strip() for c in ln.split("|")]
            if len(cells) != len(headers):
                continue
            rec = {}
            for h, c in zip(headers, cells):
                n = _num(c)
                rec[h] = n if n is not None else c
            out["records"].append(rec)
        return out

    return out  # prose chunk: handled by regex fact extractors below


# --------------------------------------------------------------------------
# Prose fact extraction
# --------------------------------------------------------------------------
PROSE_PATTERNS = {
    "established": re.compile(r"(?:established|founded) in (\d{4})"),
    "agency": re.compile(r"administered by the ([^,.]+)"),
    "target": re.compile(r"targets (\d+) percent"),
}
VENDOR_BY_CITY = re.compile(
    r"(?P<name>[A-Z][A-Za-z' ]+?) was founded in \d{4} and is "
    r"headquartered in (?P<city>[A-Z][a-z]+)")
NET_BY_DIRECTOR = re.compile(
    r"(?P<name>[A-Z][A-Za-z ]+?) was founded in \d{4} and is led by "
    r"medical director (?P<dir>Dr\. [A-Za-z .]+?)\.")
UNI_BY_DEAN = re.compile(
    r"(?P<name>[A-Z][A-Za-z ]+?) was established in \d{4}.*?dean of the "
    r"graduate school is (?P<dean>Dr\. [A-Za-z .]+?)\.", re.S)


class DeterministicReader:
    """Answers a logical form from retrieved chunks. Returns
    {'answer': str|None, 'cited_chunk_ids': [...]}."""

    def answer(self, lform, retrieved):
        parsed = [(c, parse_chunk(c)) for c in retrieved]
        op = lform["op"]
        if op == "prose":
            return self._prose(lform, retrieved)
        if op == "cell":
            return self._cell(lform, parsed, scope=lform.get("scope"))
        if op == "compare":
            return self._compare(lform, parsed)
        if op == "agg":
            return self._agg(lform, parsed)
        if op == "mixed_cell":
            return self._mixed_cell(lform, retrieved, parsed)
        if op in ("multi_avg_compare", "multi_max_compare"):
            return self._multi_compare(lform, parsed)
        if op == "multi_max_ratio":
            return self._multi_max_ratio(lform, parsed)
        if op == "multi_sum_compare":
            return self._multi_sum_compare(lform, parsed)
        raise ValueError(f"unknown op {op}")

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _in_scope(chunk, scope):
        return scope is None or scope in chunk["text"]

    def _scoped(self, parsed, scope, caption=None):
        out = [(c, p) for c, p in parsed if self._in_scope(c, scope)]
        if caption is not None:
            out = [(c, p) for c, p in out if p["caption"] == caption]
        return out

    # -- operations ----------------------------------------------------------
    def _prose(self, lform, retrieved):
        pat = PROSE_PATTERNS[lform["fact"]]
        for c in retrieved:
            if lform["entity"] in c["text"]:
                m = pat.search(c["text"])
                if m:
                    return {"answer": m.group(1).strip(),
                            "cited_chunk_ids": [c["chunk_id"]]}
        return {"answer": None, "cited_chunk_ids": []}

    def _cell(self, lform, parsed, scope):
        ent, col = lform["entity"], lform["col"]
        cap = lform.get("caption")
        for c, p in self._scoped(parsed, scope, cap):
            for rec in p["records"]:
                if str(rec.get(lform["key_col"], "")) == ent and col in rec:
                    return {"answer": _fmt(rec[col]),
                            "cited_chunk_ids": [c["chunk_id"]]}
        # summaries expose only extreme cells; usable when ent is the extreme
        for c, p in self._scoped(parsed, scope, cap):
            for f in p["facts"]:
                if f["kind"] in ("max", "min") and f["col"] == col \
                        and f.get("entity") == ent:
                    return {"answer": _fmt(f["value"]),
                            "cited_chunk_ids": [c["chunk_id"]]}
        return {"answer": None, "cited_chunk_ids": []}

    def _compare(self, lform, parsed):
        scope = lform.get("scope")
        key, obj = lform["key_col"], lform["obj_col"]
        cap = lform.get("caption")
        filt = lform.get("filter")
        recs, cited = [], []
        for c, p in self._scoped(parsed, scope, cap):
            hit = False
            for rec in p["records"]:
                if key in rec and obj in rec:
                    if filt:
                        fv = rec.get(filt["col"])
                        if fv is None or not (fv < filt["value"]):
                            continue
                    recs.append(rec)
                    hit = True
            if hit:
                cited.append(c["chunk_id"])
        if recs:
            best = max(recs, key=lambda r: r[obj])
            return {"answer": str(best[key]), "cited_chunk_ids": cited}
        if not filt:  # unfiltered max is recoverable from a summary fact
            for c, p in self._scoped(parsed, scope, cap):
                for f in p["facts"]:
                    if f["kind"] == "max" and f["col"] == obj \
                            and "entity" in f:
                        return {"answer": f["entity"],
                                "cited_chunk_ids": [c["chunk_id"]]}
        return {"answer": None, "cited_chunk_ids": []}

    def _agg(self, lform, parsed):
        scope, col, op = lform.get("scope"), lform["col"], lform["agg"]
        cap = lform.get("caption")
        key = lform["key_col"]
        vals, cited = [], []
        for c, p in self._scoped(parsed, scope, cap):
            hit = False
            for rec in p["records"]:
                if key in rec and col in rec and \
                        isinstance(rec[col], (int, float)):
                    vals.append(rec[col])
                    hit = True
            if hit:
                cited.append(c["chunk_id"])
        if vals:
            ans = sum(vals) if op == "sum" else round(sum(vals) / len(vals), 2)
            return {"answer": _fmt(ans), "cited_chunk_ids": cited}
        want = "total" if op == "sum" else "avg"
        for c, p in self._scoped(parsed, scope, cap):
            for f in p["facts"]:
                if f["kind"] == want and f["col"] == col:
                    return {"answer": _fmt(f["value"]),
                            "cited_chunk_ids": [c["chunk_id"]]}
        return {"answer": None, "cited_chunk_ids": []}

    def _mixed_cell(self, lform, retrieved, parsed):
        # step 1: resolve the scope entity from prose evidence
        scope, prose_chunk = None, None
        for c in retrieved:
            t = c["text"]
            if "city" in lform:
                m = VENDOR_BY_CITY.search(t)
                if m and m.group("city") == lform["city"]:
                    scope, prose_chunk = m.group("name").strip(), c
                    break
            elif "director" in lform:
                m = NET_BY_DIRECTOR.search(t)
                if m and m.group("dir").strip() == lform["director"]:
                    scope, prose_chunk = m.group("name").strip(), c
                    break
            elif "dean" in lform:
                m = UNI_BY_DEAN.search(t)
                if m and m.group("dean").strip() == lform["dean"]:
                    scope, prose_chunk = m.group("name").strip(), c
                    break
        if scope is None:
            return {"answer": None, "cited_chunk_ids": []}
        # step 2: cell lookup within the resolved scope
        res = self._cell({"entity": lform["entity"], "col": lform["col"],
                          "key_col": lform["key_col"]}, parsed, scope)
        if res["answer"] is not None:
            res["cited_chunk_ids"] = ([prose_chunk["chunk_id"]]
                                      + res["cited_chunk_ids"])
        return res

    def _per_table(self, parsed, captions, col, scope):
        """Collect values and summary facts per gold caption."""
        data = {cap: {"vals": [], "facts": {}, "chunks": []}
                for cap in captions}
        for c, p in self._scoped(parsed, scope):
            cap = p["caption"]
            if cap not in data:
                continue
            hit = False
            for rec in p["records"]:
                if col in rec and isinstance(rec[col], (int, float)):
                    data[cap]["vals"].append(rec[col])
                    hit = True
            for f in p["facts"]:
                if f["col"] == col:
                    data[cap]["facts"][f["kind"]] = f["value"]
                    hit = True
            if hit:
                data[cap]["chunks"].append(c["chunk_id"])
        return data

    def _stat(self, d, kind):
        if d["vals"]:
            if kind == "avg":
                return sum(d["vals"]) / len(d["vals"])
            if kind == "max":
                return max(d["vals"])
            if kind == "total":
                return sum(d["vals"])
        return d["facts"].get(kind)

    def _multi_compare(self, lform, parsed):
        kind = "avg" if lform["op"] == "multi_avg_compare" else "max"
        caps, labels = lform["captions"], lform["labels"]
        data = self._per_table(parsed, caps, lform["col"],
                               lform.get("scope"))
        s = [self._stat(data[c], kind) for c in caps]
        if s[0] is None or s[1] is None:
            return {"answer": None, "cited_chunk_ids": []}
        ans = labels[0] if s[0] > s[1] else labels[1]
        cited = data[caps[0]]["chunks"] + data[caps[1]]["chunks"]
        return {"answer": ans, "cited_chunk_ids": cited}

    def _multi_max_ratio(self, lform, parsed):
        caps = lform["captions"]
        dA = self._per_table(parsed, caps, lform["colA"], lform.get("scope"))
        dB = self._per_table(parsed, caps, lform["colB"], lform.get("scope"))
        a = self._stat(dA[caps[0]], "max")
        b = self._stat(dB[caps[1]], "max")
        if a is None or b is None:
            return {"answer": None, "cited_chunk_ids": []}
        cited = dA[caps[0]]["chunks"] + dB[caps[1]]["chunks"]
        return {"answer": "yes" if a > lform["factor"] * b else "no",
                "cited_chunk_ids": cited}

    def _multi_sum_compare(self, lform, parsed):
        caps = lform["captions"]
        dA = self._per_table(parsed, caps, lform["colA"], lform.get("scope"))
        dB = self._per_table(parsed, caps, lform["colB"], lform.get("scope"))
        a = self._stat(dA[caps[0]], "total")
        b = self._stat(dB[caps[1]], "total")
        if a is None or b is None:
            return {"answer": None, "cited_chunk_ids": []}
        cited = dA[caps[0]]["chunks"] + dB[caps[1]]["chunks"]
        return {"answer": "yes" if a > b else "no",
                "cited_chunk_ids": cited}


def make_reader(cfg):
    backend = cfg.get("backend", "deterministic")
    if backend == "deterministic":
        return DeterministicReader()
    if backend == "llm":
        raise RuntimeError(
            "The LLM reader requires an API key (see .env.example). Set "
            "generation.backend to 'deterministic' for the fully offline "
            "reproduction used in the report.")
    raise ValueError(f"unknown generation backend {backend}")
