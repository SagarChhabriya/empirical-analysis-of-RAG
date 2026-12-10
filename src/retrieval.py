"""
Retrieval (dense / BM25 / hybrid) over a chunked corpus, plus the retrieval-
quality metrics that v1 was missing entirely (Recall@k, Hit@k, MRR, and an
answer-in-context recall).

A chunk carries its parent `doc_id`, so we can score retrieval against the
gold document ids and against the gold answer strings.
"""

from typing import List, Dict, Tuple, Any
import numpy as np


# --------------------------------------------------------------------------- #
# Index wrappers
# --------------------------------------------------------------------------- #
class DenseIndex:
    def __init__(self, embeddings: np.ndarray, index_type: str = "FlatIP"):
        import faiss
        self.d = embeddings.shape[1]
        if index_type in ("FlatIP", "FlatL2"):
            # rows are normalized -> inner product == cosine similarity
            self.index = faiss.IndexFlatIP(self.d)
        elif index_type.startswith("IVF"):
            ivf, pq = index_type.split(",")
            nlist = int(ivf.replace("IVF", ""))
            m = int(pq.replace("PQ", ""))
            quantizer = faiss.IndexFlatIP(self.d)
            self.index = faiss.IndexIVFPQ(quantizer, self.d, nlist, m, 8)
            self.index.train(embeddings)
            self.index.nprobe = min(16, nlist)
        else:
            raise ValueError(f"Unsupported index: {index_type}")
        self.index.add(embeddings)

    def search(self, q_emb: np.ndarray, top_k: int) -> List[Tuple[int, float]]:
        D, I = self.index.search(q_emb, top_k)
        return [(int(i), float(d)) for i, d in zip(I[0], D[0]) if i != -1]


class BM25Index:
    def __init__(self, chunk_texts: List[str]):
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([c.lower().split() for c in chunk_texts])

    def search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        scores = self.bm25.get_scores(query.lower().split())
        idxs = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in idxs]


def _minmax(d: Dict[int, float]) -> Dict[int, float]:
    if not d:
        return d
    vals = list(d.values())
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return {k: 0.0 for k in d}
    return {k: (v - lo) / (hi - lo) for k, v in d.items()}


def hybrid_rank(bm25_hits, dense_hits, alpha=0.5, top_k=10) -> List[Tuple[int, float]]:
    """Min-max normalize each score list, then blend. alpha weights dense."""
    b = _minmax(dict(bm25_hits))
    d = _minmax(dict(dense_hits))
    keys = set(b) | set(d)
    blended = {k: alpha * d.get(k, 0.0) + (1 - alpha) * b.get(k, 0.0) for k in keys}
    ranked = sorted(blended.items(), key=lambda x: -x[1])[:top_k]
    return [(k, v) for k, v in ranked]


# --------------------------------------------------------------------------- #
# Retrieval metrics
# --------------------------------------------------------------------------- #
def recall_at_k(retrieved_doc_ids: List[str], gold_doc_ids: List[str], k: int) -> float:
    gold = set(gold_doc_ids)
    topk = retrieved_doc_ids[:k]
    if not gold:
        return 0.0
    return float(any(d in gold for d in topk))  # Hit@k (>=1 gold in top-k)


def mrr(retrieved_doc_ids: List[str], gold_doc_ids: List[str]) -> float:
    gold = set(gold_doc_ids)
    for rank, d in enumerate(retrieved_doc_ids, start=1):
        if d in gold:
            return 1.0 / rank
    return 0.0


def answer_in_context(contexts: List[str], answers: List[str]) -> float:
    """1.0 if any gold answer string appears (normalized substring) in any
    retrieved context — i.e. the generator *could* have produced it."""
    joined = " ".join(contexts).lower()
    joined = " ".join(joined.split())
    for a in answers:
        an = " ".join(a.lower().split())
        if an and an in joined:
            return 1.0
    return 0.0
