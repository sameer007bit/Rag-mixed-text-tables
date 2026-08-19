"""Document loading and block-level access for the mixed text+table corpus."""
import json
from pathlib import Path


def load_documents(path):
    """Load documents from JSON (list) or JSONL."""
    path = Path(path)
    text = path.read_text()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def load_questions(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()
            if line.strip()]


def iter_blocks(doc, block_type=None):
    for b in doc["blocks"]:
        if block_type is None or b["type"] == block_type:
            yield b


def get_table(doc, table_id):
    for b in iter_blocks(doc, "table"):
        if b["table_id"] == table_id:
            return b
    raise KeyError(f"table {table_id} not found in {doc['doc_id']}")
