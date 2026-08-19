import numpy as np
from src.indexing.embedder import LsaEmbedder
from src.indexing.index import VectorIndex
from src.retrieval.retriever import SingleIndexRetriever, SeparateIndexRetriever

TEXTS = ["solar capacity in megawatts", "average product price in USD",
         "graduate enrollment by program", "clinic occupancy percentage",
         "warranty period for products", "renewable electricity target"]


def _chunks(texts, kind="table"):
    return [{"chunk_id": f"c{i}", "doc_id": "d", "kind": kind, "text": t,
             "source_blocks": [f"b{i}"], "table_id": None}
            for i, t in enumerate(texts)]


def test_exact_self_retrieval():
    emb = LsaEmbedder(dim=8).fit(TEXTS)
    idx = VectorIndex.build(emb.encode(TEXTS), _chunks(TEXTS))
    r = SingleIndexRetriever(emb, idx)
    for t in TEXTS:
        hits = r.retrieve(t, 1)
        # self-retrieval must score ~1.0 (allow exact ties in reduced space)
        assert hits[0]["score"] >= 0.999


def test_scores_sorted_and_k_respected():
    emb = LsaEmbedder(dim=8).fit(TEXTS)
    idx = VectorIndex.build(emb.encode(TEXTS), _chunks(TEXTS))
    hits = SingleIndexRetriever(emb, idx).retrieve("price of products", 3)
    assert len(hits) == 3
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_separate_index_quota():
    emb = LsaEmbedder(dim=8).fit(TEXTS)
    prose = VectorIndex.build(emb.encode(TEXTS[:3]),
                              _chunks(TEXTS[:3], "prose"))
    table = VectorIndex.build(emb.encode(TEXTS[3:]),
                              _chunks(TEXTS[3:], "table"))
    r = SeparateIndexRetriever(emb, prose, table)
    hits = r.retrieve("clinic occupancy", 4)
    kinds = [h["kind"] for h in hits]
    assert kinds.count("prose") == 2 and kinds.count("table") == 2


def test_unit_vectors():
    emb = LsaEmbedder(dim=8).fit(TEXTS)
    Z = emb.encode(TEXTS)
    assert np.allclose(np.linalg.norm(Z, axis=1), 1.0, atol=1e-5)
