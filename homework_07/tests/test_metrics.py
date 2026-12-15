"""Знаменатель P@10, исключение пустой релевантности и формула AP."""

import math

import pytest

from src.ranking import (
    aggregate_ranking,
    average_precision_at_k,
    dropped_fraction,
    history_group,
    precision_at_k,
    recall_at_k,
    rmse_mae,
)


def test_precision_keeps_denominator_10_for_a_short_list():
    # Одно попадание в списке из трёх — это 0.1, а не 1/3 и не 1.0.
    assert precision_at_k([1], {1}, k=10) == pytest.approx(0.1)
    assert precision_at_k([1, 2, 3], {1}, k=10) == pytest.approx(0.1)
    assert precision_at_k([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], {1, 2}, k=10) == pytest.approx(0.2)


def test_recall_and_map_skip_users_without_relevant_items():
    assert recall_at_k([1], set(), k=10) is None
    assert average_precision_at_k([1], set(), k=10) is None
    # Попадания на позициях 1 и 3, релевантных два.
    # AP = (1/1 + 2/3) / 2.
    score = average_precision_at_k([10, 3, 20], {10, 20}, k=10)
    assert score == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)
    users = [
        {"recommended": [10, 3, 20], "relevant": {10, 20}},
        {"recommended": [7], "relevant": set()},
    ]
    stats = aggregate_ranking(users, k=10, catalog_size=5)
    assert stats["p_at_10"] == pytest.approx((2 / 10 + 0.0) / 2.0)
    assert stats["n_users_no_relevant"] == 1
    assert stats["n_users_with_relevant"] == 1
    assert stats["r_at_10"] == pytest.approx(1.0)
    assert stats["map_at_10"] == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)
    assert stats["user_coverage"] == pytest.approx(1.0)
    assert stats["list_coverage"] == pytest.approx(0.0)
    assert stats["catalog_coverage"] == pytest.approx(4 / 5)


def test_missing_list_counts_as_zero_precision_inside_the_fixed_user_set():
    users = [
        {"recommended": [], "relevant": {1, 2}},
        {"recommended": [1], "relevant": {1}},
    ]
    stats = aggregate_ranking(users, k=10, catalog_size=2)
    assert stats["p_at_10"] == pytest.approx((0.0 + 0.1) / 2.0)
    assert stats["n_empty_lists"] == 1
    assert stats["user_coverage"] == pytest.approx(0.5)


def test_rmse_mae_and_dropped_fraction_use_the_predicted_rows_only():
    rmse, mae = rmse_mae([(5.0, 4.0), (3.0, 3.0)])
    assert rmse == pytest.approx(math.sqrt(0.5))
    assert mae == pytest.approx(0.5)
    assert dropped_fraction(10, 8) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        rmse_mae([])


def test_history_groups_cover_cold_rare_and_sufficient():
    assert history_group(0, 50) == "cold_start"
    assert history_group(1, 50) == "rare"
    assert history_group(49, 50) == "rare"
    assert history_group(50, 50) == "sufficient"
