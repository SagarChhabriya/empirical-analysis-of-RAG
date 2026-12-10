"""Sentence-embedding wrapper with a tiny cache so the same model isn't reloaded
across configs in a grid run.

Adds per-model instruction prefixes: E5 and BGE are trained to expect
`"query:"/"passage:"` (E5) or a query instruction (BGE) and underperform badly
without them. `encode(..., is_query=...)` applies the correct prefix so the
embedding comparison is fair."""

from typing import List
import numpy as np
from .device import get_device

_CACHE = {}

# query prefix, passage/document prefix — keyed by substring of the model name
_PREFIXES = {
    "e5":  ("query: ", "passage: "),
    "bge": ("Represent this sentence for searching relevant passages: ", ""),
    "gte": ("", ""),                 # gte-v1 needs no prefix
    "minilm": ("", ""),
    "uae": ("Represent this sentence for searching relevant passages: ", ""),
    "mxbai": ("Represent this sentence for searching relevant passages: ", ""),
}


def _prefixes_for(model_name: str):
    n = model_name.lower()
    for key, pref in _PREFIXES.items():
        if key in n:
            return pref
    return ("", "")


class STEmbeddings:
    def __init__(self, model_name: str, device: str = None):
        from sentence_transformers import SentenceTransformer
        device = device or get_device()
        self.model_name = model_name
        self.q_prefix, self.p_prefix = _prefixes_for(model_name)
        key = (model_name, device)
        if key not in _CACHE:
            _CACHE[key] = SentenceTransformer(model_name, device=device, trust_remote_code=True)
        self.model = _CACHE[key]

    def encode(self, texts: List[str], batch_size: int = 32, is_query: bool = False) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        prefix = self.q_prefix if is_query else self.p_prefix
        if prefix:
            texts = [prefix + t for t in texts]
        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,   # rows are unit-norm -> dot product == cosine
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()
