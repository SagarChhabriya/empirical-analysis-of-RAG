"""Experiment configuration for v2. Plain dataclass (no pydantic dependency)."""

from dataclasses import dataclass, field, asdict
from typing import Optional, List


@dataclass
class RunConfig:
    # data
    dataset: str = "squad"                # squad | wikiqa
    data_dir: Optional[str] = None        # defaults to data/<dataset>
    split: str = "validation"
    max_questions: Optional[int] = 200
    corpus_max_docs: Optional[int] = None  # cap corpus size for speed (None = all)

    # chunking
    chunk_mode: str = "fixed_overlap"     # fixed|fixed_overlap|sentence|recursive|semantic|chunk_free
    chunk_size: int = 256
    chunk_overlap: float = 0.1
    semantic_percentile: float = 90.0

    # embeddings / retrieval
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    retrieval: str = "dense"              # dense | bm25 | hybrid
    hybrid_alpha: float = 0.5
    top_k: int = 5
    index_type: str = "FlatIP"

    # generation
    gen_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    max_new_tokens: int = 64
    temperature: float = 0.0
    prompt_template: str = "grounding_focused"
    max_context_chunks: int = 3
    quantize: str = "auto"            # auto | 4bit | none

    # eval
    compute_semantic_sim: bool = True
    compute_nli: bool = False         # NLI faithfulness (answer entailed by context)

    seed: int = 42
    run_name: Optional[str] = None

    def name(self) -> str:
        if self.run_name:
            return self.run_name
        em = self.embed_model.split("/")[-1]
        gm = self.gen_model.split("/")[-1]
        return f"{self.dataset}_{self.chunk_mode}_{em}_{gm}_{self.retrieval}"

    def to_dict(self):
        return asdict(self)
