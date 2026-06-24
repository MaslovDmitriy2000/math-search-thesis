"""Базовые IR-метрики (чистые реализации на NumPy)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def nDCG_at_k(
    relevance_scores: Sequence[float],
    k: int = 10,
) -> float:
    """nDCG@k для одного запроса.

    Args:
        relevance_scores: упорядоченный (по убыванию ранга предсказания) список
            релевантностей (0/1/2/3...). НЕ отсортированный по убыванию релевантности!
            Это та последовательность, в которой система вернула документы.
        k: глубина оценки.

    Returns:
        nDCG@k в [0, 1]. Если идеальный nDCG = 0 (нет релевантных) - возвращает 0.0.
    """
    if not relevance_scores:
        return 0.0

    rel = np.asarray(relevance_scores[:k], dtype=float)
    discounts = 1.0 / np.log2(np.arange(2, len(rel) + 2))
    dcg = float((rel * discounts).sum())

    ideal = np.sort(np.asarray(relevance_scores, dtype=float))[::-1][:k]
    idiscounts = 1.0 / np.log2(np.arange(2, len(ideal) + 2))
    idcg = float((ideal * idiscounts).sum())

    return dcg / idcg if idcg > 0 else 0.0


def precision_at_k(relevance_scores: Sequence[float], k: int = 10) -> float:
    """P@k - доля релевантных в топ-k. Документ релевантен если rel > 0."""
    if not relevance_scores:
        return 0.0
    top_k = relevance_scores[:k]
    return sum(1 for r in top_k if r > 0) / k


def mean_reciprocal_rank(relevance_scores: Sequence[float]) -> float:
    """MRR для одного запроса = 1/rank первого релевантного, 0 если нет."""
    for i, rel in enumerate(relevance_scores, start=1):
        if rel > 0:
            return 1.0 / i
    return 0.0


def mean_average_precision(relevance_scores: Sequence[float]) -> float:
    """AP - среднее P@k по позициям всех релевантных документов."""
    relevant_count = 0
    score_sum = 0.0
    total_relevant = sum(1 for r in relevance_scores if r > 0)
    if total_relevant == 0:
        return 0.0
    for i, rel in enumerate(relevance_scores, start=1):
        if rel > 0:
            relevant_count += 1
            score_sum += relevant_count / i
    return score_sum / total_relevant


def aggregate_metric(
    per_query_results: Mapping[str, Sequence[float]],
    metric_fn,
    k: int = 10,
) -> float:
    """Усреднить метрику по всем запросам.

    Args:
        per_query_results: {query_id: ranked_relevance_scores}
        metric_fn: одна из nDCG_at_k / precision_at_k / mean_reciprocal_rank / mean_average_precision
        k: глубина (игнорируется для MRR/MAP)

    Returns:
        Среднее значение метрики по всем запросам.
    """
    if not per_query_results:
        return 0.0

    scores = []
    for q_id, rel_seq in per_query_results.items():
        if metric_fn in (nDCG_at_k, precision_at_k):
            scores.append(metric_fn(rel_seq, k=k))
        else:
            scores.append(metric_fn(rel_seq))
    return float(np.mean(scores))
