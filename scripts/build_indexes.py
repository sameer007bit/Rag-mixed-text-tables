#!/usr/bin/env python3
"""Build FAISS indexes for every representation method.

The LSA embedder is fitted ONCE on the union of all methods' chunk texts so
that every method is encoded by the same model (controlled variable), then
persisted to experiments/indexes/embedder.pkl.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402
from src.ingestion.parser import load_documents  # noqa: E402
from src.representations.reps import build_chunks  # noqa: E402
from src.indexing.embedder import make_embedder  # noqa: E402
from src.indexing.index import VectorIndex  # noqa: E402


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    docs = load_documents(ROOT / cfg["data"]["documents"])
    idx_root = ROOT / cfg["index_dir"]
    idx_root.mkdir(parents=True, exist_ok=True)

    # 1) build chunks for every method
    method_chunks = {}
    for m in cfg["methods"]:
        chunks = []
        for d in docs:
            chunks.extend(build_chunks(d, m))
        method_chunks[m] = chunks

    # 2) fit one shared embedder on the union of all chunk texts
    union = sorted({c["text"] for cl in method_chunks.values() for c in cl})
    emb = make_embedder({**cfg["embedding"], "seed": cfg["seed"]})
    t0 = time.perf_counter()
    emb.fit(union)
    fit_s = time.perf_counter() - t0
    emb.save(idx_root / "embedder.pkl")
    print(f"embedder: LSA dim={emb.out_dim} fitted on {len(union)} unique "
          f"chunk texts in {fit_s:.2f}s")

    # 3) build + persist one (or two, for separate_index) FAISS index per method
    build_log = {}
    for m, chunks in method_chunks.items():
        t0 = time.perf_counter()
        if m == "separate_index":
            prose = [c for c in chunks if c["kind"] == "prose"]
            table = [c for c in chunks if c["kind"] == "table"]
            for name, sub in (("prose", prose), ("table", table)):
                vi = VectorIndex.build(emb.encode([c["text"] for c in sub]),
                                       sub)
                vi.save(idx_root / m / name)
        else:
            vi = VectorIndex.build(emb.encode([c["text"] for c in chunks]),
                                   chunks)
            vi.save(idx_root / m)
        build_log[m] = {"n_chunks": len(chunks),
                        "build_seconds": time.perf_counter() - t0}
        print(f"{m:16s} chunks={len(chunks):4d} "
              f"build={build_log[m]['build_seconds']:.3f}s")
    (idx_root / "build_log.json").write_text(json.dumps(
        {"embedder_fit_seconds": fit_s, "embedding_dim": emb.out_dim,
         "methods": build_log}, indent=2))


if __name__ == "__main__":
    main()
