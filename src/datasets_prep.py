"""
Dataset preparation for the v2 RAG benchmark.

This fixes the core v1 defect: in v1 the "corpus" was built from the WikiQA
`document_title` only (e.g. just the string "Glacier cave"), so the retriever
could never surface the real answer text, and every candidate sentence was
treated as a gold answer regardless of WikiQA's relevance `label`.

v2 uses a BEIR-style separation:

  corpus.jsonl        -> {"doc_id", "title", "text"}        (the retrievable docs)
  qa_<split>.jsonl    -> {"id", "question", "answers": [...], "gold_doc_ids": [...]}

A question is *answerable* and kept only if it has at least one gold answer and
at least one gold document. This makes retrieval metrics (Recall@k, MRR) and
answer metrics (EM/F1) well-defined.
"""

import os
import json
import re
import hashlib
from typing import List, Dict, Any
from collections import defaultdict


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:80]


def _hash_id(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:12]


def _write_jsonl(path: str, rows: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  wrote {len(rows):>6} rows -> {path}")


# --------------------------------------------------------------------------- #
# WikiQA
# --------------------------------------------------------------------------- #
def prepare_wikiqa(out_dir: str, splits=("train", "validation", "test")):
    """
    Corpus  : one document per Wikipedia article (document_title), text = all of
              its candidate sentences concatenated (deduped, order preserved).
    Answers : the candidate sentences whose label == 1 (the real answers).
    Kept    : only questions that have >= 1 positive sentence.
    """
    from datasets import load_dataset
    print("WikiQA: loading microsoft/wiki_qa ...")
    ds = load_dataset("microsoft/wiki_qa")

    # Build a global corpus from ALL splits so doc ids are stable/shared.
    title_to_sents: Dict[str, List[str]] = defaultdict(list)
    seen = set()
    for split in ds:
        for ex in ds[split]:
            title = ex["document_title"].strip()
            sent = ex["answer"].strip()
            key = (title, sent)
            if sent and key not in seen:
                seen.add(key)
                title_to_sents[title].append(sent)

    title_to_docid = {}
    corpus = []
    for title, sents in title_to_sents.items():
        doc_id = f"wikiqa-{_slug(title)}-{_hash_id(title)}"
        title_to_docid[title] = doc_id
        corpus.append({"doc_id": doc_id, "title": title, "text": " ".join(sents)})
    _write_jsonl(os.path.join(out_dir, "corpus.jsonl"), corpus)

    for split in splits:
        if split not in ds:
            continue
        # group rows by question_id
        groups: Dict[str, Dict[str, Any]] = {}
        for ex in ds[split]:
            qid = ex["question_id"]
            g = groups.setdefault(qid, {
                "id": f"wikiqa-{split}-{qid}",
                "question": ex["question"].strip(),
                "answers": [],
                "gold_doc_ids": set(),
            })
            if int(ex["label"]) == 1:
                ans = ex["answer"].strip()
                if ans:
                    g["answers"].append(ans)
                    g["gold_doc_ids"].add(title_to_docid[ex["document_title"].strip()])
        qa = []
        for g in groups.values():
            if g["answers"] and g["gold_doc_ids"]:
                g["gold_doc_ids"] = sorted(g["gold_doc_ids"])
                qa.append(g)
        _write_jsonl(os.path.join(out_dir, f"qa_{split}.jsonl"), qa)


# --------------------------------------------------------------------------- #
# SQuAD v1.1  (factoid short answers -> EM is meaningful)
# --------------------------------------------------------------------------- #
def prepare_squad(out_dir: str, splits=("train", "validation"), max_questions=None):
    """
    Corpus  : unique context paragraphs (one doc per paragraph).
    Answers : the short answer spans (list of acceptable strings).
    gold    : the paragraph the question was written against.
    """
    from datasets import load_dataset
    print("SQuAD: loading rajpurkar/squad ...")
    ds = load_dataset("rajpurkar/squad")

    # Global corpus of unique contexts across requested splits.
    ctx_to_docid: Dict[str, str] = {}
    corpus = []
    for split in splits:
        if split not in ds:
            continue
        for ex in ds[split]:
            ctx = ex["context"].strip()
            if ctx not in ctx_to_docid:
                doc_id = f"squad-{_hash_id(ctx)}"
                ctx_to_docid[ctx] = doc_id
                corpus.append({"doc_id": doc_id, "title": ex["title"], "text": ctx})
    _write_jsonl(os.path.join(out_dir, "corpus.jsonl"), corpus)

    for split in splits:
        if split not in ds:
            continue
        qa = []
        for i, ex in enumerate(ds[split]):
            answers = sorted(set(a.strip() for a in ex["answers"]["text"] if a.strip()))
            if not answers:
                continue
            qa.append({
                "id": f"squad-{split}-{i}",
                "question": ex["question"].strip(),
                "answers": answers,
                "gold_doc_ids": [ctx_to_docid[ex["context"].strip()]],
            })
            if max_questions and len(qa) >= max_questions:
                break
        _write_jsonl(os.path.join(out_dir, f"qa_{split}.jsonl"), qa)


# --------------------------------------------------------------------------- #
# Loading helpers (used by the pipeline)
# --------------------------------------------------------------------------- #
def load_corpus(data_dir: str) -> List[Dict[str, Any]]:
    rows = []
    with open(os.path.join(data_dir, "corpus.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_qa(data_dir: str, split: str, max_questions=None) -> List[Dict[str, Any]]:
    rows = []
    with open(os.path.join(data_dir, f"qa_{split}.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if max_questions and len(rows) >= max_questions:
                break
    return rows


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["wikiqa", "squad"])
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--max_questions", type=int, default=None)
    args = ap.parse_args()

    out = args.out_dir or os.path.join("data", args.dataset)
    if args.dataset == "wikiqa":
        prepare_wikiqa(out)
    elif args.dataset == "squad":
        prepare_squad(out, max_questions=args.max_questions)
    print("done.")
