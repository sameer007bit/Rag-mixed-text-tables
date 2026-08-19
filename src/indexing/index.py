"""FAISS vector index + JSON metadata layer.

The metadata layer plays the role of the relational side of the store: each
vector id maps to a chunk record (chunk_id, doc_id, kind, source_blocks,
table_id, text). Index files are written to experiments/indexes/<method>/.
"""
import json
from pathlib import Path
import faiss
import numpy as np


class VectorIndex:
    def __init__(self, index, chunks):
        self.index = index
        self.chunks = chunks  # position-aligned metadata

    @classmethod
    def build(cls, vectors, chunks):
        assert vectors.shape[0] == len(chunks)
        index = faiss.IndexFlatIP(vectors.shape[1])  # exact cosine (unit vecs)
        index.add(np.ascontiguousarray(vectors))
        return cls(index, chunks)

    def search(self, qvec, k):
        k = min(k, self.index.ntotal)
        D, I = self.index.search(np.ascontiguousarray(qvec.reshape(1, -1)), k)
        return [(float(D[0, j]), self.chunks[I[0, j]])
                for j in range(k) if I[0, j] >= 0]

    def save(self, dirpath):
        d = Path(dirpath)
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / "vectors.faiss"))
        (d / "metadata.json").write_text(json.dumps(self.chunks))

    @classmethod
    def load(cls, dirpath):
        d = Path(dirpath)
        index = faiss.read_index(str(d / "vectors.faiss"))
        chunks = json.loads((d / "metadata.json").read_text())
        return cls(index, chunks)

    def storage_bytes(self, dirpath):
        d = Path(dirpath)
        return {"index_bytes": (d / "vectors.faiss").stat().st_size,
                "metadata_bytes": (d / "metadata.json").stat().st_size,
                "n_vectors": self.index.ntotal}
