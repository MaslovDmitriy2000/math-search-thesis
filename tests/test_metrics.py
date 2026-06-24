"""Базовые тесты IR-метрик. Эталонные значения из канонических примеров."""

from __future__ import annotations

import math

import pytest

from src.eval.metrics import (
    aggregate_metric,
    mean_average_precision,
    mean_reciprocal_rank,
    nDCG_at_k,
    precision_at_k,
)


class TestNDCG:
    def test_perfect_ranking(self):
        # Идеальный порядок [3, 2, 1] -> nDCG = 1.0
        assert nDCG_at_k([3, 2, 1], k=3) == pytest.approx(1.0)

    def test_reverse_ranking(self):
        # Обратный порядок: [1, 2, 3] vs ideal [3, 2, 1]
        # DCG = 1/log2(2) + 2/log2(3) + 3/log2(4) = 1 + 1.262 + 1.5 = 3.762
        # IDCG = 3/log2(2) + 2/log2(3) + 1/log2(4) = 3 + 1.262 + 0.5 = 4.762
        ndcg = nDCG_at_k([1, 2, 3], k=3)
        expected = (1 + 2 / math.log2(3) + 3 / math.log2(4)) / (
            3 + 2 / math.log2(3) + 1 / math.log2(4)
        )
        assert ndcg == pytest.approx(expected, rel=1e-4)

    def test_empty(self):
        assert nDCG_at_k([], k=10) == 0.0

    def test_no_relevant(self):
        # Все нули -> nDCG = 0 (idcg = 0)
        assert nDCG_at_k([0, 0, 0, 0], k=4) == 0.0

    def test_k_truncation(self):
        # nDCG@2 vs nDCG@3 на одной последовательности
        ndcg2 = nDCG_at_k([2, 1, 3], k=2)
        ndcg3 = nDCG_at_k([2, 1, 3], k=3)
        # На k=2 идеал [3, 2], DCG [2, 1] -> хуже идеала
        # На k=3 идеал [3, 2, 1], DCG [2, 1, 3] -> также хуже
        assert 0 < ndcg2 < 1
        assert 0 < ndcg3 < 1


class TestPrecisionAtK:
    def test_perfect(self):
        assert precision_at_k([1, 1, 1, 1, 1], k=5) == 1.0

    def test_half(self):
        # Релевантны 2 из 4 в топ-4 -> 0.5
        assert precision_at_k([1, 0, 1, 0, 1, 1], k=4) == 0.5

    def test_zero(self):
        assert precision_at_k([0, 0, 0], k=3) == 0.0


class TestMRR:
    def test_first_position(self):
        assert mean_reciprocal_rank([1, 0, 0]) == 1.0

    def test_third_position(self):
        assert mean_reciprocal_rank([0, 0, 1]) == pytest.approx(1 / 3)

    def test_no_relevant(self):
        assert mean_reciprocal_rank([0, 0, 0]) == 0.0


class TestMAP:
    def test_perfect(self):
        # AP при всех релевантных в топе = 1.0
        assert mean_average_precision([1, 1, 1]) == pytest.approx(1.0)

    def test_canonical_example(self):
        # Релевантны в позициях 1, 3, 5 -> AP = (1/1 + 2/3 + 3/5) / 3
        ap = mean_average_precision([1, 0, 1, 0, 1])
        expected = (1 / 1 + 2 / 3 + 3 / 5) / 3
        assert ap == pytest.approx(expected, rel=1e-4)


class TestAggregate:
    def test_average_over_queries(self):
        per_q = {
            "q1": [1, 0, 1],
            "q2": [0, 1, 1],
        }
        # P@2: q1=0.5, q2=0.5 -> mean=0.5
        assert aggregate_metric(per_q, precision_at_k, k=2) == 0.5

    def test_empty_dict(self):
        assert aggregate_metric({}, precision_at_k, k=10) == 0.0
