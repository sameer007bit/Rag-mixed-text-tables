"""Embedding model: TF-IDF + truncated SVD (Latent Semantic Analysis).

Why LSA instead of a neural sentence encoder?
- Fully open, deterministic, dependency-light, and runs in seconds on any
  student laptop with no model download or API key.
- The experimental question concerns *relative* differences between table
  representations under a FIXED embedding model; the embedder is a controlled
  variable, so any reasonable text encoder supports the comparison.
The embedder is fitted ONCE on the union of all methods' corpora, so every
method is encoded by the identical model (fair comparison). A neural encoder
(e.g. sentence-transformers) can be swapped in via config: embedding.backend.
"""
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


class LsaEmbedder:
    def __init__(self, dim=200, seed=505):
        self.dim = dim
        self.seed = seed
        self.vectorizer = None
        self.svd = None

    def fit(self, texts):
        self.vectorizer = TfidfVectorizer(lowercase=True,
                                          ngram_range=(1, 2),
                                          sublinear_tf=True)
        X = self.vectorizer.fit_transform(texts)
        n_comp = min(self.dim, X.shape[1] - 1, X.shape[0] - 1)
        self.svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
        self.svd.fit(X)
        return self

    def encode(self, texts):
        X = self.vectorizer.transform(texts)
        Z = self.svd.transform(X).astype("float32")
        norms = np.linalg.norm(Z, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return Z / norms  # unit vectors -> inner product == cosine

    @property
    def out_dim(self):
        return self.svd.n_components

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


def make_embedder(cfg):
    backend = cfg.get("backend", "lsa")
    if backend == "lsa":
        return LsaEmbedder(dim=cfg.get("dim", 200), seed=cfg.get("seed", 505))
    if backend == "sentence_transformers":  # optional, requires download
        raise RuntimeError(
            "sentence_transformers backend requires internet access to "
            "download model weights; set embedding.backend to 'lsa' for the "
            "fully offline reproduction, or install/download the model and "
            "implement the thin wrapper in src/indexing/embedder.py.")
    raise ValueError(f"unknown embedding backend {backend}")
