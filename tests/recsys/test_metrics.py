import numpy as np
import pytest

from citygate.recsys.metrics import (
    catalogue_coverage,
    hit_per_user,
    mrr,
    ndcg_at_k,
    popularity_bias,
    recall_at_k,
)


def test_recall_counts_the_share_of_relevant_items_found():
    recommended = np.array([[1, 2, 3], [4, 5, 6]])
    assert recall_at_k(recommended, [{1, 9}, {7}], 3) == pytest.approx(0.25)


def test_ndcg_is_one_for_a_perfect_ranking_and_lower_when_hit_is_late():
    assert ndcg_at_k(np.array([[1, 2, 3]]), [{1}], 3) == pytest.approx(1.0)
    assert ndcg_at_k(np.array([[2, 3, 1]]), [{1}], 3) == pytest.approx(1 / np.log2(4))


def test_mrr_uses_the_first_relevant_rank():
    assert mrr(np.array([[9, 1, 2], [5, 6, 7]]), [{1, 2}, {0}]) == pytest.approx(0.25)


def test_coverage_is_the_share_of_distinct_items_recommended():
    assert catalogue_coverage(np.array([[0, 1], [1, 2]]), 10, 2) == pytest.approx(0.3)


def test_coverage_ignores_padding():
    assert catalogue_coverage(np.array([[0, -1]]), 4, 2) == pytest.approx(0.25)


def test_popularity_bias_is_one_for_average_items():
    popularity = np.array([1.0, 3.0])
    assert popularity_bias(np.array([[0, 1]]), popularity, 2) == pytest.approx(1.0)
    assert popularity_bias(np.array([[1]]), popularity, 1) == pytest.approx(1.5)


def test_hits_flag_users_with_any_relevant_item():
    assert hit_per_user(np.array([[1, 2], [3, 4]]), [{2}, {8}], 2).tolist() == [True, False]
