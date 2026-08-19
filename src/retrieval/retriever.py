"""Retrievers. Single-index retriever for methods A-D and a dual-index,
quota-fusion retriever for Method E (separate text/table indexes)."""
import math


class SingleIndexRetriever:
    def __init__(self, embedder, index):
        self.embedder = embedder
        self.index = index

    def retrieve(self, question, k):
        qv = self.embedder.encode([question])[0]
        hits = self.index.search(qv, k)
        return [{"score": s, **c} for s, c in hits]


class SeparateIndexRetriever:
    """Method E: independent prose and table indexes with BALANCED QUOTA
    fusion. For a budget of k, ceil(k/2) slots are reserved for prose chunks
    and floor(k/2) for table chunks (k=1 takes the single best hit overall).
    Unlike merging two indexes by raw score -- which is provably identical to
    a single joint index when the embedder is shared -- quota fusion
    guarantees that both modalities are represented in the context, targeting
    questions that need prose AND table evidence."""

    def __init__(self, embedder, prose_index, table_index):
        self.embedder = embedder
        self.prose_index = prose_index
        self.table_index = table_index

    def retrieve(self, question, k):
        qv = self.embedder.encode([question])[0]
        prose = [{"score": s, **c} for s, c in self.prose_index.search(qv, k)]
        table = [{"score": s, **c} for s, c in self.table_index.search(qv, k)]
        if k == 1:
            merged = sorted(prose[:1] + table[:1], key=lambda h: -h["score"])
            return merged[:1]
        kp = math.ceil(k / 2)
        kt = k - kp
        hits = prose[:kp] + table[:kt]
        # backfill if one side is exhausted
        if len(hits) < k:
            pool = prose[kp:] + table[kt:]
            pool.sort(key=lambda h: -h["score"])
            hits += pool[:k - len(hits)]
        hits.sort(key=lambda h: -h["score"])
        return hits[:k]
