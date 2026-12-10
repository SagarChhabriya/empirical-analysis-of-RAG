"""
Chunking strategies for the v2 benchmark.

Unlike v1 (whose `semantic_sim` just alternated chunk sizes and never looked at
content), v2 ships a *real* embedding-based semantic chunker plus standard
token/sentence/recursive splitters. Every chunker returns a list of strings.

Sizes are measured in whitespace tokens (cheap, deterministic, model-agnostic).
"""

import re
from typing import List, Optional
import numpy as np

# Lightweight sentence splitter (no nltk download dependency at runtime).
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def split_sentences(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    sents = _SENT_RE.split(text)
    return [s.strip() for s in sents if s.strip()]


def fixed(text: str, size: int) -> List[str]:
    toks = text.split()
    return [" ".join(toks[i:i + size]) for i in range(0, len(toks), size)] or [text]


def fixed_overlap(text: str, size: int, overlap: float) -> List[str]:
    toks = text.split()
    if not toks:
        return [text]
    step = max(1, int(size * (1 - overlap)))
    out = [" ".join(toks[i:i + size]) for i in range(0, len(toks), step)]
    return out or [text]


def sentence(text: str, size: int) -> List[str]:
    """Pack whole sentences into chunks up to `size` tokens (no mid-sentence cuts)."""
    sents = split_sentences(text)
    if not sents:
        return [text]
    chunks, cur, cur_len = [], [], 0
    for s in sents:
        n = len(s.split())
        if cur and cur_len + n > size:
            chunks.append(" ".join(cur))
            cur, cur_len = [], 0
        cur.append(s)
        cur_len += n
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def recursive(text: str, size: int) -> List[str]:
    """
    Paragraph -> sentence -> token recursive splitting (LangChain-style):
    keep natural boundaries, only fall back to hard token cuts when a unit is
    still too big.
    """
    def _split(unit: str) -> List[str]:
        if len(unit.split()) <= size:
            return [unit.strip()]
        # try paragraphs, then sentences, then hard token cut
        for sep_fn in (lambda t: t.split("\n\n"), split_sentences):
            parts = [p for p in sep_fn(unit) if p.strip()]
            if len(parts) > 1:
                out = []
                for p in parts:
                    out.extend(_split(p))
                return out
        return fixed(unit, size)
    # greedily merge small pieces back up to `size`
    pieces = _split(text)
    chunks, cur, cur_len = [], [], 0
    for p in pieces:
        n = len(p.split())
        if cur and cur_len + n > size:
            chunks.append(" ".join(cur))
            cur, cur_len = [], 0
        cur.append(p)
        cur_len += n
    if cur:
        chunks.append(" ".join(cur))
    return chunks or [text]


def semantic(text: str, size: int, embedder, breakpoint_percentile: float = 90.0) -> List[str]:
    """
    Real semantic chunking: embed each sentence, measure cosine *distance*
    between consecutive sentences, and start a new chunk at distance spikes
    (>= the given percentile) or when the running chunk would exceed `size`.

    `embedder` must expose .encode(list[str]) -> np.ndarray (normalized rows).
    """
    sents = split_sentences(text)
    if len(sents) <= 1:
        return [text] if text.strip() else []

    embs = embedder.encode(sents)
    embs = np.asarray(embs, dtype=np.float32)
    # cosine distance between consecutive sentences (rows are normalized)
    sims = np.sum(embs[:-1] * embs[1:], axis=1)
    dists = 1.0 - sims
    if len(dists) == 0:
        return [text]
    thr = np.percentile(dists, breakpoint_percentile)

    chunks, cur, cur_len = [], [sents[0]], len(sents[0].split())
    for i in range(1, len(sents)):
        n = len(sents[i].split())
        boundary = dists[i - 1] >= thr or (cur_len + n > size)
        if boundary and cur:
            chunks.append(" ".join(cur))
            cur, cur_len = [], 0
        cur.append(sents[i])
        cur_len += n
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def chunk_free(text: str) -> List[str]:
    return [text]


def chunk_document(text: str, mode: str, size: int = 256, overlap: float = 0.1,
                   embedder=None, breakpoint_percentile: float = 90.0) -> List[str]:
    if mode == "fixed":
        return fixed(text, size)
    if mode == "fixed_overlap":
        return fixed_overlap(text, size, overlap)
    if mode == "sentence":
        return sentence(text, size)
    if mode == "recursive":
        return recursive(text, size)
    if mode == "semantic":
        if embedder is None:
            raise ValueError("semantic chunking requires an embedder")
        return semantic(text, size, embedder, breakpoint_percentile)
    if mode == "chunk_free":
        return chunk_free(text)
    raise ValueError(f"Unknown chunking mode: {mode}")


CHUNKING_MODES = ["fixed", "fixed_overlap", "sentence", "recursive", "semantic", "chunk_free"]
