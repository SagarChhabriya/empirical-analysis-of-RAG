# A Modular Empirical Analysis of RAG Pipelines on WikiQA and SQuAD

Code, prepared data, and per-configuration predictions and metrics for the
paper "A Modular Empirical Analysis of RAG Pipelines on WikiQA and SQuAD: The
Roles of Chunking, Embeddings, Retrieval, and Model Scale".

## What this repo does

One-factor-at-a-time ablations around a fixed baseline on two datasets
(WikiQA, n=243; SQuAD v1.1, n=500). Four axes are varied:

| Axis | Settings |
|---|---|
| Chunking | fixed, fixed-overlap, sentence, recursive, semantic, chunk-free |
| Embedding | 9 encoders (MiniLM, BGE small/base, E5 small/base, GTE base/large, UAE-Large, mxbai-large) |
| Retrieval | dense (FAISS), BM25, hybrid |
| Generator | DistilGPT2, Qwen2.5-Instruct 0.5B/1.5B/3B/7B, Phi-3-mini, Zephyr-7B (7B models in 4-bit) |

Baseline: fixed-overlap chunking, all-MiniLM-L6-v2, dense retrieval,
Qwen2.5-0.5B-Instruct. Total: 44 main configurations plus 18 extra ablations
(prompt design, retrieval depth, three sampling seeds).

Every mean has a 95% percentile-bootstrap CI (2,000 resamples) and every
comparison a paired bootstrap test (5,000 resamples).

## Layout

    src/        datasets_prep, chunking, embeddings, retrieval, generation,
                prompting, metrics, stats, config, pipeline
    scripts/    run_grid_robust.py (main grid), run_ablations_extra.py,
                run_one.py, aggregate.py, analyze.py, error_analysis.py,
                make_report.py (figures and tables)
    data/       prepared corpus and QA splits (BEIR-style)
    runs/       one folder per configuration: predictions.jsonl + metrics.json
    results_v2*.csv   master result tables

## Reproduce

    pip install -r requirements.txt

    # 1. prepare data
    python -m src.datasets_prep --dataset squad
    python -m src.datasets_prep --dataset wikiqa

    # 2. main grid (one subprocess per config, resumable)
    python -m scripts.run_grid_robust --max_questions 500 --datasets squad wikiqa
    #   quick menu: --tier core     preview the plan: --dry_run

    # 3. extra ablations: prompt, top-k, seeds
    python -m scripts.run_ablations_extra --datasets squad wikiqa --max_questions 500

    # 4. aggregate and analyze
    python -m scripts.aggregate --out results_v2.csv
    python -m scripts.analyze
    python -m scripts.error_analysis --per_bucket 3

The 7B models run in 4-bit and were evaluated on a single NVIDIA RTX 3080
(16 GB).

## Metrics

Retrieval: Hit@1, Hit@5, MRR, answer-in-context.
Answer: Exact Match, token F1 (best over golds), ROUGE-L, semantic similarity.
Faithfulness: grounding (ROUGE-L of answer vs. context, a lexical proxy).

## Key findings

The generator dominates (SQuAD EM 0.00 for DistilGPT2 to 0.65 for
Qwen2.5-3B-Instruct at identical retrieval). Dense and hybrid retrieval beat
BM25. Embedding choice matters only when retrieval is hard. Chunking shows no
statistically significant effect.

## Citation

Chhabriya, S., Khan, S., Alqurashi, I., Ahmed, M., Qureshi, R. A Modular
Empirical Analysis of RAG Pipelines on WikiQA and SQuAD. Under review.
