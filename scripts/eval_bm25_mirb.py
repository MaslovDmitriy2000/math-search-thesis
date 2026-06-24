"""BM25 baseline на ProofWikiQA (MIRB): оценка первой стадии (retrieval).

Загружаем `hcju/proofwikiqa` через HF datasets, строим BM25-индекс через `rank_bm25`,
прогоняем все query -> ранжирование -> nDCG@10, MRR, P@10.

ProofWikiQA - один из retrieval-датасетов MIRB (~1099 запросов / ~15K документов);
оценка выполнима на CPU за разумное время.

Запуск:
    uv run python scripts/eval_bm25_mirb.py
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.paths import data_dir, hf_cache_dir, ensure_hf_cache_env

ensure_hf_cache_env()

from src.eval.metrics import (  # noqa: E402
    aggregate_metric,
    mean_reciprocal_rank,
    nDCG_at_k,
    precision_at_k,
)


HF_DATASET = "hcju/proofwikiqa"
HF_REVISION = "595dfde06810d59921566d3b2091aaccfb0793d5"
TASK_NAME = "ProofWikiQARetrieval"
K = 10  # глубина оценки


def tokenize(text: str) -> list[str]:
    """Простой токенайзер: lowercase, alpha+latex-команды, убрать stopwords минимально."""
    # сохранить \word как один токен
    text = re.sub(r"\\([a-zA-Z]+)", r"LATEX\1 ", text)
    text = text.lower()
    tokens = re.findall(r"[a-zа-яё]+|\d+", text)
    return [t for t in tokens if len(t) > 1]


def main() -> int:
    print(f"HF cache: {hf_cache_dir()}")
    print(f"Loading {HF_DATASET}@{HF_REVISION[:7]}...")

    from datasets import load_dataset  # noqa: PLC0415

    t0 = time.time()
    # MIRB datasets обычно имеют 3 split: corpus, queries, qrels
    corpus_ds = load_dataset(HF_DATASET, "corpus", revision=HF_REVISION, split="corpus")
    queries_ds = load_dataset(HF_DATASET, "queries", revision=HF_REVISION, split="queries")
    qrels_ds = load_dataset(HF_DATASET, "default", revision=HF_REVISION, split="test")
    print(f"  loaded in {time.time()-t0:.1f}s")
    print(f"  corpus:  {len(corpus_ds)} docs, fields: {corpus_ds.column_names}")
    print(f"  queries: {len(queries_ds)} queries, fields: {queries_ds.column_names}")
    print(f"  qrels:   {len(qrels_ds)} judgements, fields: {qrels_ds.column_names}")
    print(f"  sample query: {queries_ds[0]}")
    print(f"  sample qrel:  {qrels_ds[0]}")

    # --- Build BM25 index ---
    from rank_bm25 import BM25Okapi  # noqa: PLC0415

    print(f"\nTokenizing corpus...")
    t0 = time.time()
    doc_id_to_idx: dict[str, int] = {}
    tokenised_docs: list[list[str]] = []
    for i, doc in enumerate(corpus_ds):
        doc_id = str(doc["_id"])
        text = (doc.get("title", "") or "") + " " + (doc.get("text", "") or "")
        tokenised_docs.append(tokenize(text))
        doc_id_to_idx[doc_id] = i
    print(f"  tokenized {len(tokenised_docs)} docs in {time.time()-t0:.1f}s")

    print("Building BM25 index...")
    t0 = time.time()
    bm25 = BM25Okapi(tokenised_docs)
    print(f"  index built in {time.time()-t0:.1f}s")

    # --- Build qrels mapping ---
    qrels: dict[str, dict[str, int]] = {}
    for r in qrels_ds:
        qid = str(r["query-id"])
        cid = str(r["corpus-id"])
        score = int(r["score"])
        qrels.setdefault(qid, {})[cid] = score
    print(f"\nqrels for {len(qrels)} queries")

    # --- Evaluate ---
    print(f"\nEvaluating {len(queries_ds)} queries (top-{K})...")
    per_query_rels: dict[str, list[int]] = {}
    t0 = time.time()
    for i, q in enumerate(queries_ds):
        qid = str(q["_id"])
        if qid not in qrels:
            continue
        q_tokens = tokenize(q.get("text", "") or "")
        scores = bm25.get_scores(q_tokens)
        # Топ-K по score
        top_k_indices = scores.argsort()[::-1][:K]
        # Преобразуем индексы в doc_id и достанем релевантности из qrels
        idx_to_doc_id = list(doc_id_to_idx.keys())
        ranked_doc_ids = [idx_to_doc_id[idx] for idx in top_k_indices]
        rels = [qrels[qid].get(did, 0) for did in ranked_doc_ids]
        per_query_rels[qid] = rels
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(queries_ds)}  ({(i+1)/(time.time()-t0):.0f} q/s)")

    elapsed = time.time() - t0
    print(f"  total: {elapsed:.1f}s for {len(per_query_rels)} queries "
          f"({len(per_query_rels)/elapsed:.0f} q/s)")

    # --- Метрики ---
    avg_ndcg = aggregate_metric(per_query_rels, nDCG_at_k, k=K)
    avg_p10 = aggregate_metric(per_query_rels, precision_at_k, k=K)
    avg_mrr = aggregate_metric(per_query_rels, mean_reciprocal_rank, k=K)

    print(f"\n=== BM25 на {TASK_NAME} ({len(per_query_rels)} q, top-{K}) ===")
    print(f"  nDCG@{K}: {avg_ndcg:.4f}")
    print(f"  P@{K}:    {avg_p10:.4f}")
    print(f"  MRR:    {avg_mrr:.4f}")

    # MIRB working notes / paper показывают BM25 average ~32 nDCG@10 на их 12 задачах.
    # Конкретно ProofWikiQA из paper я не нашёл, но в этом диапазоне цифры реалистичны.

    # --- Save ---
    out = data_dir() / "results" / "bm25-proofwikiqa.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "task": TASK_NAME,
        "dataset": HF_DATASET,
        "revision": HF_REVISION,
        "n_queries": len(per_query_rels),
        "n_corpus": len(tokenised_docs),
        "method": "BM25Okapi (rank_bm25), simple regex tokenizer + LATEX-prefix",
        "k": K,
        "ndcg_at_k": avg_ndcg,
        "p_at_k": avg_p10,
        "mrr": avg_mrr,
        "elapsed_eval_sec": round(elapsed, 1),
    }, indent=2), encoding="utf-8")
    print(f"\nSaved: {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
