"""Prompt templates. Returns (system, user) so instruction-tuned chat models can
use proper roles. Base models get the two concatenated."""

from typing import List

SYSTEMS = {
    "baseline": "You are a helpful assistant. Answer the question as briefly as possible, with just the answer and no explanation.",
    "grounding_focused": "You are a careful assistant. Use ONLY the provided context to answer. Give the shortest possible answer. If the context does not contain the answer, reply exactly: I don't know.",
    "conservative": "Answer using only the context. If the answer is not fully supported by the context, reply exactly: I don't know. Keep the answer as short as possible.",
}


def build_prompt(question: str, contexts: List[str], template: str,
                 max_context_chunks: int = 5):
    system = SYSTEMS[template]
    ctx = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts[:max_context_chunks]))
    if template == "baseline":
        user = f"Question: {question}\nAnswer:"
    else:
        user = f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    return system, user


PROMPT_TEMPLATES = list(SYSTEMS.keys())
