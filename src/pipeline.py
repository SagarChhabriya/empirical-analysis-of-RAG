"""
End-to-end RAG benchmark pipeline for v2.

Flow: load corpus + QA -> chunk corpus (tracking parent doc_id) -> build dense
and/or BM25 indexes -> for each question retrieve top-k chunks, generate an
answer, then score BOTH retrieval quality (Hit@k, MRR, answer-in-context) and
answer quality (EM, F1, ROUGE-L, semantic similarity, grounding).
"""

import os
import json
import time
from datetime import datetime
from typing import Dict, Any, List
import numpy as np
from tqdm import tqdm

from .config import RunConfig
from . import datasets_prep as dprep
from . import chunking
from .embeddings import STEmbeddings
from . import retrieval as R
from . import metrics as M
from .prompting import build_prompt
from .generation import Generator, extract_answer
from .stats import bootstrap_ci


def _chunk_corpus(corpus, cfg, embedder):
    chunk_texts, parent_ids = [], []
    use_emb = embedder if cfg.chunk_mode == "semantic" else None
    for doc in corpus:
        chunks = chunking.chunk_document(
            doc["text"], cfg.chunk_mode, cfg.chunk_size, cfg.chunk_overlap,
            embedder=use_emb, breakpoint_percentile=cfg.semantic_percentile)
        for ch in chunks:
            if ch.strip():
                chunk_texts.append(ch)
                parent_ids.append(doc["doc_id"])
    return chunk_texts, parent_ids


def run_config(cfg: RunConfig, out_root: str = "runs", verbose: bool = True) -> Dict[str, Any]:
    t0 = time.time()
    data_dir = cfg.data_dir or os.path.join(os.path.dirname(__file__), "..", "data", cfg.dataset)
    data_dir = os.path.abspath(data_dir)

    full_corpus = dprep.load_corpus(data_dir)
    qa = dprep.load_qa(data_dir, cfg.split, max_questions=cfg.max_questions)

    # Build the retrieval corpus AROUND the selected questions: always include
    # every gold doc, then pad with distractor docs up to corpus_max_docs so the
    # retrieval task stays realistic (gold needle in a larger haystack).
    by_id = {d["doc_id"]: d for d in full_corpus}
    gold_ids = sorted({g for q in qa for g in q["gold_doc_ids"] if g in by_id})
    corpus = [by_id[g] for g in gold_ids]
    if cfg.corpus_max_docs and cfg.corpus_max_docs > len(corpus):
        for d in full_corpus:
            if d["doc_id"] not in set(gold_ids):
                corpus.append(d)
                if len(corpus) >= cfg.corpus_max_docs:
                    break
    elif not cfg.corpus_max_docs:
        corpus = full_corpus
    # keep only questions whose gold doc is actually present
    corpus_ids = {d["doc_id"] for d in corpus}
    qa = [q for q in qa if any(g in corpus_ids for g in q["gold_doc_ids"])]
    if verbose:
        print(f"[{cfg.name()}] corpus={len(corpus)} docs, qa={len(qa)} questions")

    embedder = STEmbeddings(cfg.embed_model)

    # --- chunk + index ---
    chunk_texts, parent_ids = _chunk_corpus(corpus, cfg, embedder)
    if verbose:
        print(f"  chunks={len(chunk_texts)} (mode={cfg.chunk_mode})")

    dense_index = bm25_index = None
    if cfg.retrieval in ("dense", "hybrid"):
        chunk_embs = embedder.encode(chunk_texts, batch_size=64)
        dense_index = R.DenseIndex(chunk_embs, cfg.index_type)
    if cfg.retrieval in ("bm25", "hybrid"):
        bm25_index = R.BM25Index(chunk_texts)

    gen = Generator(cfg.gen_model, cfg.max_new_tokens, cfg.temperature,
                    quantize=cfg.quantize)

    rows = []
    for q in tqdm(qa, desc=cfg.name(), disable=not verbose):
        # --- retrieve ---
        if cfg.retrieval == "dense":
            q_emb = embedder.encode([q["question"]], is_query=True)
            hits = dense_index.search(q_emb, cfg.top_k)
        elif cfg.retrieval == "bm25":
            hits = bm25_index.search(q["question"], cfg.top_k)
        else:
            q_emb = embedder.encode([q["question"]], is_query=True)
            dense_hits = dense_index.search(q_emb, cfg.top_k * 4)
            bm25_hits = bm25_index.search(q["question"], cfg.top_k * 4)
            hits = R.hybrid_rank(bm25_hits, dense_hits, cfg.hybrid_alpha, cfg.top_k)

        idxs = [i for i, _ in hits][:cfg.top_k]
        retrieved_doc_ids = [parent_ids[i] for i in idxs]
        contexts = [chunk_texts[i] for i in idxs][:cfg.max_context_chunks]

        # --- generate ---
        system, user = build_prompt(q["question"], contexts, cfg.prompt_template,
                                    cfg.max_context_chunks)
        raw = gen.generate(system, user)
        answer = extract_answer(raw)

        golds = q["answers"]
        row = {
            "id": q["id"],
            "question": q["question"],
            "golds": golds,
            "gold_doc_ids": q["gold_doc_ids"],
            "retrieved_doc_ids": retrieved_doc_ids,
            "raw_generation": raw,
            "answer": answer,
            # retrieval metrics
            "hit@1": R.recall_at_k(retrieved_doc_ids, q["gold_doc_ids"], 1),
            "hit@5": R.recall_at_k(retrieved_doc_ids, q["gold_doc_ids"], 5),
            "mrr": R.mrr(retrieved_doc_ids, q["gold_doc_ids"]),
            "answer_in_context": R.answer_in_context(contexts, golds),
            # answer metrics
            "em": M.exact_match(answer, golds),
            "f1": M.token_f1(answer, golds),
            "rougeL": M.rouge_l(answer, golds),
            "grounding": M.grounding(answer, contexts),
            "contexts": contexts,
        }
        if cfg.compute_semantic_sim:
            row["semantic_sim"] = M.semantic_sim(answer, golds, embedder)
        if cfg.compute_nli:
            row["nli_faithfulness"] = M.nli_faithfulness(answer, contexts)
        rows.append(row)

    # --- aggregate with bootstrap CIs ---
    metric_keys = ["hit@1", "hit@5", "mrr", "answer_in_context",
                   "em", "f1", "rougeL", "grounding"]
    if cfg.compute_semantic_sim:
        metric_keys.append("semantic_sim")
    if cfg.compute_nli:
        metric_keys.append("nli_faithfulness")
    summary = {}
    for k in metric_keys:
        vals = [r[k] for r in rows]
        ci = bootstrap_ci(vals, seed=cfg.seed)
        summary[k] = {"mean": ci["mean"], "ci_lo": ci["lo"], "ci_hi": ci["hi"]}

    elapsed = time.time() - t0
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(out_root, f"{ts}-{cfg.name()}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    result = {
        "config": cfg.to_dict(),
        "n_questions": len(rows),
        "n_chunks": len(chunk_texts),
        "elapsed_sec": round(elapsed, 1),
        "metrics": summary,
    }
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    if verbose:
        line = " | ".join(f"{k}={summary[k]['mean']:.3f}" for k in metric_keys)
        print(f"  -> {line}\n  -> {run_dir} ({elapsed:.0f}s)")
    result["run_dir"] = run_dir
    return result
