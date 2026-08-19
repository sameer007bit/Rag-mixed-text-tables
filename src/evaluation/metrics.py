"""Evaluation metrics for the mixed text+table RAG experiment.

Definitions (documented in the report):
* evidence_recall@K : 1 iff EVERY gold evidence block is covered by the
  provenance (source_blocks) of the top-K retrieved chunks (strict, full
  coverage; multi-evidence questions require all blocks).
* table_retrieval_acc@K : for table-dependent questions, 1 iff every gold
  table appears among the source blocks of the top-K retrieved chunks.
* answer_correct : numeric answers compared with |a-b| <= 1e-6 * max(1,|b|);
  string answers compared case-insensitively after whitespace stripping;
  a None answer ("cannot answer") counts as incorrect.
* citation_correct : 1 iff the answer is non-None AND every gold evidence
  block is covered by the source blocks of the chunks the reader cited.
* latency : wall-clock retrieval time and end-to-end (retrieve+read) time,
  reported as mean / p50 / p95 over questions.
"""
import numpy as np


def _norm(s):
    return " ".join(str(s).strip().lower().split())


def answer_correct(pred, gold):
    if pred is None:
        return False
    try:
        p, g = float(pred), float(gold)
        return abs(p - g) <= 1e-6 * max(1.0, abs(g))
    except (TypeError, ValueError):
        return _norm(pred) == _norm(gold)


def covered(gold_blocks, chunk_list):
    got = set()
    for c in chunk_list:
        got.update(c["source_blocks"])
    return all(b in got for b in gold_blocks)


def evidence_recall_at_k(gold_blocks, retrieved, k):
    return 1.0 if covered(gold_blocks, retrieved[:k]) else 0.0


def table_retrieval_acc(gold_table_blocks, retrieved, k):
    """gold_table_blocks: block ids of the gold tables only."""
    if not gold_table_blocks:
        return None  # not table-dependent
    return 1.0 if covered(gold_table_blocks, retrieved[:k]) else 0.0


def citation_correct(pred, gold_blocks, cited_chunks):
    if pred is None:
        return False
    return covered(gold_blocks, cited_chunks)


def latency_stats(vals):
    a = np.array(vals, dtype=float)
    return {"mean_ms": float(a.mean() * 1000),
            "p50_ms": float(np.percentile(a, 50) * 1000),
            "p95_ms": float(np.percentile(a, 95) * 1000)}
