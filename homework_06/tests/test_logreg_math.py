"""Численные проверки своей логистической регрессии. Ожидания и допуски записаны в самих тестах."""

import math

import numpy as np
import pytest

from src.distributed_logreg import (
    NonFiniteParameters,
    apply_update,
    check_finite,
    fit_loop,
    init_parameters,
    mean_objective_and_grad,
    stable_log_loss,
    stable_sigmoid,
    sum_gradients,
)
from src.metrics import choose_final_model, pr_auc_from_histogram, Candidate


def test_sigmoid_large_positive_and_negative_are_finite_and_saturated():
    # Допуск: на |z| = 1000 устойчивая формула обязана попасть в точные 0 и 1
    # и не вернуть nan/inf. На умеренном z она совпадает с наивной формулой.
    positive = stable_sigmoid(np.array([1000.0, 1.0e6]))
    negative = stable_sigmoid(np.array([-1000.0, -1.0e6]))
    assert positive.tolist() == [1.0, 1.0]
    assert negative.tolist() == [0.0, 0.0]
    assert np.isfinite(positive).all()
    assert np.isfinite(negative).all()
    assert stable_sigmoid(np.array([0.0])).item() == pytest.approx(0.5, abs=1e-15)
    naive = 1.0 / (1.0 + math.exp(-1.5))
    assert stable_sigmoid(np.array([1.5])).item() == pytest.approx(naive, abs=1e-12)


def test_log_loss_matches_definition_away_from_overflow():
    # ℓ(0, 1) = -log(sigmoid(0)) = log(2). Допуск 1e-12.
    loss = stable_log_loss(np.array([0.0]), np.array([1.0])).item()
    assert loss == pytest.approx(math.log(2.0), abs=1e-12)
    logits = np.array([1.25, -0.4])
    labels = np.array([1.0, 0.0])
    probability = 1.0 / (1.0 + np.exp(-logits))
    reference = -(labels * np.log(probability) + (1.0 - labels) * np.log(1.0 - probability))
    assert np.allclose(stable_log_loss(logits, labels), reference, atol=1e-12)


def test_gradient_matches_hand_calculated_point_and_finite_differences():
    features = np.array([[1.0, 0.0]])
    labels = np.array([1.0])
    weights = np.zeros(2)
    grad_w, grad_b, loss_sum, count = sum_gradients(features, labels, weights, 0.0)
    # z=0, p=0.5, p-y=-0.5, поэтому суммы градиента равны -0.5 по первому весу и по смещению.
    assert count == 1
    assert loss_sum == pytest.approx(math.log(2.0), abs=1e-12)
    assert grad_w[0] == pytest.approx(-0.5, abs=1e-12)
    assert grad_b == pytest.approx(-0.5, abs=1e-12)

    rng = np.random.default_rng(1)
    sample_x = rng.normal(size=(12, 3))
    sample_y = rng.integers(0, 2, size=12).astype(np.float64)
    point_w = np.array([0.2, -0.4, 0.1])
    point_b = -0.3
    l2 = 0.1
    _, analytic_w, analytic_b = mean_objective_and_grad(sample_x, sample_y, point_w, point_b, l2)
    epsilon = 1e-6
    for index in range(3):
        step = np.zeros(3)
        step[index] = epsilon
        loss_plus, _, _ = mean_objective_and_grad(sample_x, sample_y, point_w + step, point_b, l2)
        loss_minus, _, _ = mean_objective_and_grad(sample_x, sample_y, point_w - step, point_b, l2)
        numeric = (loss_plus - loss_minus) / (2.0 * epsilon)
        assert numeric == pytest.approx(analytic_w[index], abs=1e-5, rel=1e-5)
    loss_plus, _, _ = mean_objective_and_grad(sample_x, sample_y, point_w, point_b + epsilon, l2)
    loss_minus, _, _ = mean_objective_and_grad(sample_x, sample_y, point_w, point_b - epsilon, l2)
    numeric_b = (loss_plus - loss_minus) / (2.0 * epsilon)
    assert numeric_b == pytest.approx(analytic_b, abs=1e-5, rel=1e-5)


def test_one_sgd_step_reduces_loss_on_a_separable_sample():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(50, 2))
    labels = (features[:, 0] + 0.3 * features[:, 1] > 0.0).astype(np.float64)
    weights = np.zeros(2)
    bias = 0.0
    loss_before, _, _ = mean_objective_and_grad(features, labels, weights, bias, 0.0)
    grad_w, grad_b, _, count = sum_gradients(features, labels, weights, bias)
    new_w, new_b = apply_update(weights, bias, grad_w, grad_b, count, learning_rate=0.5, l2=0.0)
    loss_after, _, _ = mean_objective_and_grad(features, labels, new_w, new_b, 0.0)
    assert loss_after < loss_before


def test_merged_partial_gradients_equal_the_batch_sum():
    rng = np.random.default_rng(2)
    features = rng.normal(size=(30, 4))
    labels = rng.integers(0, 2, size=30).astype(np.float64)
    weights = np.array([0.3, -0.2, 0.1, 0.0])
    bias = 0.05
    full_w, full_b, full_loss, full_n = sum_gradients(features, labels, weights, bias)
    merged_w = np.zeros(4)
    merged_b = 0.0
    merged_loss = 0.0
    merged_n = 0
    for chunk in np.array_split(np.arange(30), 3):
        part_w, part_b, part_loss, part_n = sum_gradients(features[chunk], labels[chunk], weights, bias)
        merged_w += part_w
        merged_b += part_b
        merged_loss += part_loss
        merged_n += part_n
    assert merged_n == full_n
    assert merged_b == pytest.approx(full_b, abs=1e-10)
    assert merged_loss == pytest.approx(full_loss, abs=1e-10)
    assert np.allclose(merged_w, full_w, atol=1e-10)


def test_init_is_reproducible_for_zero_and_gaussian_scale():
    first_w, first_b = init_parameters(5, seed=42, scale=0.0)
    second_w, second_b = init_parameters(5, seed=42, scale=0.0)
    assert np.array_equal(first_w, second_w)
    assert first_b == second_b
    assert np.all(first_w == 0.0)
    gaussian_a = init_parameters(5, seed=42, scale=0.1)
    gaussian_b = init_parameters(5, seed=42, scale=0.1)
    gaussian_c = init_parameters(5, seed=7, scale=0.1)
    assert np.array_equal(gaussian_a[0], gaussian_b[0])
    assert gaussian_a[1] == gaussian_b[1]
    assert not np.array_equal(gaussian_a[0], gaussian_c[0])


def test_non_finite_parameters_abort_with_diagnostics():
    with pytest.raises(NonFiniteParameters) as caught:
        check_finite(
            np.array([1.0, np.inf]),
            0.0,
            {"iteration": 3, "learning_rate": 2.0, "l2": 0.0, "train_loss": 0.2, "reason": "non_finite_parameters"},
        )
    message = str(caught.value)
    assert "3" in message
    assert caught.value.diagnostics["non_finite_w_indices"] == [1]

    def bad_train(weights, bias):
        return np.array([np.nan]), 0.0, 0.0, 1

    def unused_valid(weights, bias):
        return 0.0, 1, 0.5

    with pytest.raises(NonFiniteParameters) as caught_loop:
        fit_loop(
            bad_train,
            unused_valid,
            np.zeros(1),
            0.0,
            learning_rate=1.0,
            l2=0.0,
            max_iter=2,
            patience=2,
            min_delta=0.0,
        )
    assert caught_loop.value.diagnostics["iteration"] == 1
    assert "не конечна" in caught_loop.value.diagnostics["message"]


def test_early_stopping_restores_best_validation_checkpoint():
    # После третьей итерации проверочная потеря растёт. patience=2 останавливает на 5-й,
    # а возвращённый вес — это вес третьей, лучшей, итерации.
    scheduled = {1: 0.9, 2: 0.4, 3: 0.35, 4: 0.36, 5: 0.37, 6: 0.50}
    seen = {"n": 0}

    def train_aggregate(weights, bias):
        seen["n"] += 1
        desired = np.array([float(seen["n"])])
        return weights - desired, 0.0, 0.0, 1

    def valid_aggregate(weights, bias):
        iteration = int(round(float(weights[0])))
        return scheduled[iteration], 1, 0.5

    result = fit_loop(
        train_aggregate,
        valid_aggregate,
        np.zeros(1),
        0.0,
        learning_rate=1.0,
        l2=0.0,
        max_iter=6,
        patience=2,
        min_delta=0.0,
    )
    assert result["stop_reason"] == "early_stopping"
    assert result["best_iteration"] == 3
    assert result["iterations_run"] == 5
    assert result["w"][0] == pytest.approx(3.0)
    assert result["best_validation_loss"] == pytest.approx(0.35)


def test_histogram_pr_auc_perfect_ranking_and_constant_score():
    assert pr_auc_from_histogram([0, 1], [1, 0]) == pytest.approx(1.0)
    assert pr_auc_from_histogram([2, 0], [2, 0]) == pytest.approx(0.5)


def test_final_choice_respects_budget_then_pr_auc_then_train_time():
    fast = Candidate("sgd", 0.70, 10.0, 2.0)
    slow_better = Candidate("random_forest", 0.90, 50.0, 5.0)
    clearly_worse = Candidate("spark_lr", 0.80, 40.0, 3.0)
    choice = choose_final_model([fast, slow_better, clearly_worse], 600, 120, 0.005, 3.0)
    assert choice["rule"] == "feasible_set"
    assert choice["model"] == "random_forest"

    almost = Candidate("spark_lr", 0.898, 20.0, 3.0)
    tied = choose_final_model([slow_better, almost], 600, 120, 0.005, 3.0)
    assert tied["model"] == "spark_lr"
    assert set(tied["tied"]) == {"spark_lr", "random_forest"}

    over_budget = Candidate("random_forest", 0.95, 5000.0, 5.0)
    mid = Candidate("spark_lr", 0.80, 30.0, 3.0)
    choice_relaxed = choose_final_model([fast, over_budget, mid], 5.0, 120.0, 0.005, 3.0)
    assert choice_relaxed["rule"] == "relaxed_train_budget"
    assert "random_forest" not in choice_relaxed["pool"]
    assert choice_relaxed["model"] == "spark_lr"
