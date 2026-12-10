"""
Answer-quality metrics. Supports *multiple* gold answers (SQuAD-style): a
prediction is scored against each gold and the best score is taken — the
standard SQuAD convention. EM is now meaningful because we also extract a short
answer span from the generation (see generation.extract_answer) and because
SQuAD golds are short.

Metrics:
  - exact_match     : normalized string equality (best over golds)
  - token_f1        : SQuAD token F1 (best over golds)
  - rouge_l         : ROUGE-L F-measure (best over golds)
  - semantic_sim    : cosine similarity of sentence embeddings (best over golds)
  - grounding       : ROUGE-L(answer, retrieved context)  [lexical faithfulness proxy]
"""

import re
import string
from typing import List
from collections import Counter
import numpy as np

_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch if ch not in string.punctuation else " " for ch in s)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds: List[str]) -> float:
    p = normalize(pred)
    return float(any(p == normalize(g) for g in golds))


def _f1(pred: str, gold: str) -> float:
    pt = normalize(pred).split()
    gt = normalize(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = Counter(pt) & Counter(gt)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec = n / len(pt)
    rec = n / len(gt)
    return 2 * prec * rec / (prec + rec)


def token_f1(pred: str, golds: List[str]) -> float:
    return max(_f1(pred, g) for g in golds)


_rouge = None


def _get_rouge():
    global _rouge
    if _rouge is None:
        from rouge_score import rouge_scorer
        _rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return _rouge


def rouge_l(pred: str, golds: List[str]) -> float:
    sc = _get_rouge()
    return max(sc.score(g, pred)["rougeL"].fmeasure for g in golds)


def grounding(pred: str, contexts: List[str]) -> float:
    """Lexical faithfulness proxy: ROUGE-L overlap of answer with its context."""
    sc = _get_rouge()
    joined = "\n".join(contexts) if contexts else ""
    if not joined.strip() or not pred.strip():
        return 0.0
    return sc.score(joined, pred)["rougeL"].fmeasure


def semantic_sim(pred: str, golds: List[str], embedder) -> float:
    """Best cosine similarity between the prediction and any gold answer."""
    if not pred.strip():
        return 0.0
    vecs = embedder.encode([pred] + list(golds))
    p = vecs[0]
    gs = vecs[1:]
    return float(np.max(gs @ p))


# --- NLI faithfulness (answer entailed by retrieved context) ----------------- #
_nli = None


def _get_nli():
    """Lazy cross-encoder NLI model (premise=context, hypothesis=answer)."""
    global _nli
    if _nli is None:
        from sentence_transformers import CrossEncoder
        from .device import get_device
        _nli = CrossEncoder("cross-encoder/nli-deberta-v3-small", device=get_device())
    return _nli


def nli_faithfulness(pred: str, contexts: List[str]) -> float:
    """P(entailment) that the retrieved context entails the answer — a semantic
    faithfulness measure that, unlike lexical grounding, credits correct
    paraphrases and penalizes context-copying that doesn't support the claim.
    Labels for this model are [contradiction, entailment, neutral]."""
    import numpy as _np
    if not pred.strip() or not contexts:
        return 0.0
    premise = " ".join(contexts)
    logits = _get_nli().predict([(premise, pred)])
    z = _np.asarray(logits[0], dtype=_np.float64)
    e = _np.exp(z - z.max())
    return float((e / e.sum())[1])  # entailment probability
