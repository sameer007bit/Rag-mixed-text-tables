#!/usr/bin/env python3
"""Run retrieval + reading for every method and every ablation K.

Writes one JSONL record per (method, K, question) to results/raw/runs.jsonl:
retrieved chunk provenance, reader answer, cited chunks, and latencies.
No metric is computed here; evaluation is a separate, auditable step.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402
from src.ingestion.parser import load_questions  # noqa: E402
from src.indexing.embedder import LsaEmbedder  # noqa: E402
from src.indexing.index import VectorIndex  # noqa: E402
from src.retrieval.retriever import (SingleIndexRetriever,  # noqa: E402
                                     SeparateIndexRetriever)
from src.generation.reader import make_reader  # noqa: E402


def load_retriever(method, idx_root, emb):
    if method == "separate_index":
        return SeparateIndexRetriever(
            emb, VectorIndex.load(idx_root / method / "prose"),
            VectorIndex.load(idx_root / method / "table"))
    return SingleIndexRetriever(emb, VectorIndex.load(idx_root / method))


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    qs = load_questions(ROOT / cfg["data"]["questions"])
    idx_root = ROOT / cfg["index_dir"]
    emb = LsaEmbedder.load(idx_root / "embedder.pkl")
    reader = make_reader(cfg["generation"])
    ks = cfg["retrieval"]["ablation_ks"]

    out = ROOT / cfg["results_dir"] / "raw"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / "runs.jsonl", "w") as f:
        for method in cfg["methods"]:
            retr = load_retriever(method, idx_root, emb)
            for k in ks:
                for q in qs:
                    t0 = time.perf_counter()
                    hits = retr.retrieve(q["question"], k)
                    t1 = time.perf_counter()
                    res = reader.answer(q["logical_form"], hits)
                    t2 = time.perf_counter()
                    cid2chunk = {h["chunk_id"]: h for h in hits}
                    rec = {
                        "method": method, "k": k,
                        "question_id": q["question_id"],
                        "category": q["category"],
                        "retrieved": [{"chunk_id": h["chunk_id"],
                                       "source_blocks": h["source_blocks"],
                                       "score": round(h["score"], 6)}
                                      for h in hits],
                        "context_chars": sum(len(h["text"]) for h in hits),
                        "answer": res["answer"],
                        "cited_chunk_ids": res["cited_chunk_ids"],
                        "cited_blocks": sorted({b for cid in
                                                res["cited_chunk_ids"]
                                                for b in cid2chunk[cid]
                                                ["source_blocks"]}),
                        "retrieval_seconds": t1 - t0,
                        "total_seconds": t2 - t0,
                    }
                    f.write(json.dumps(rec) + "\n")
                    n += 1
            print(f"{method}: done ({len(ks)} K values x {len(qs)} questions)")
    print(f"wrote {n} run records to {out/'runs.jsonl'}")


if __name__ == "__main__":
    main()
