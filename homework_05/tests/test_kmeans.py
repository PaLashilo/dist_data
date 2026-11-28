"""Восемь обязательных проверок и ручной пример частичных агрегатов.

Ожидаемые числа зашиты в assert, допуск указан явно там, где он нужен.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from src.data_prep import (
    RESULTS_DIR,
    clean_and_scale,
    generate_raw,
    load_data_config,
    render_control_csv,
)
from src.kmeans import (
    EmptyClusterPolicy,
    InitMethod,
    KMeansConfig,
    StopReason,
    assign,
    fit,
    local_fit,
    merge_stats,
    nearest,
    partition_stats,
    recompute_centers,
    squared_distances,
)
from src.metrics import silhouette_mean
from src.spark_utils import FEATURE_SCHEMA


class _Row:
    def __init__(self, features: list[float]) -> None:
        self.features = features


def make_config(**overrides) -> KMeansConfig:
    params = {
        "k": 1,
        "seed": 1,
        "max_iter": 10,
        "tol": 1e-9,
        "wcss_increase_tol": 1e-6,
        "init": InitMethod.GIVEN,
        "num_partitions": 2,
        "initial_centers": None,
    }
    params.update(overrides)
    return KMeansConfig(**params)


def assert_healthy(result, config: KMeansConfig) -> None:
    assert sum(result.final_counts) == result.n
    assert result.stop_reason in (StopReason.TOLERANCE, StopReason.MAX_ITER)
    assert set(result.history[0]) == {"iteration", "WCSS", "center_shift", "elapsed_seconds"}
    costs = [row["WCSS"] for row in result.history]
    for previous, current in zip(costs, costs[1:], strict=False):
        assert current <= previous + config.wcss_increase_tol
    for row in result.diagnostics:
        assert row["count_sum"] == result.n


def frame_from_rows(spark, rows: list[list[float]]):
    payload = [(index, [float(value) for value in row]) for index, row in enumerate(rows)]
    return spark.createDataFrame(payload, FEATURE_SCHEMA)


def test_control_set_checksum_matches_generator() -> None:
    config = load_data_config()
    text = render_control_csv(config)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    recorded = (RESULTS_DIR / "control_set.sha256").read_text(encoding="utf-8").split()[0]
    assert (RESULTS_DIR / "control_set.csv").read_text(encoding="utf-8") == text
    assert digest == recorded
    lines = text.strip().splitlines()
    assert len(lines) - 1 == config.n_control
    assert config.n_control <= 10_000
    assert lines[0].split(",")[1:] == config.feature_names
    assert config.n_objects >= 1_000_000
    assert config.n_features >= 8


def test_generator_is_reproducible_and_scaler_uses_only_passed_rows() -> None:
    config = load_data_config()
    left = generate_raw(200, config, seed=5)
    right = generate_raw(200, config, seed=5)
    assert np.array_equal(left.values, right.values)
    matrix = np.ones((6, 2))
    matrix[0, 0] = np.nan
    matrix[1, 1] = np.inf
    cleaned = clean_and_scale(matrix, n_sigma=5)
    assert cleaned.n_dropped == 2
    assert len(cleaned.scaled) == 4

    rng = np.random.default_rng(0)
    base = rng.normal(size=(80, 4))
    outlier = base.copy()
    outlier[0, 0] = 1e6
    clipped = clean_and_scale(outlier, n_sigma=5)
    assert clipped.n_clipped >= 1
    assert clipped.raw_clipped[0, 0] < 1e6

    work = rng.normal(size=(40, 4))
    extra = rng.normal(loc=8, size=(15, 4))
    only_work = clean_and_scale(work, n_sigma=5)
    with_extra = clean_and_scale(np.vstack([work, extra]), n_sigma=5)
    assert not np.allclose(only_work.scaler_mean, with_extra.scaler_mean)
    assert np.allclose(only_work.scaled.mean(axis=0), 0.0, atol=1e-8)
    assert np.allclose(only_work.scaled.std(axis=0), 1.0, atol=1e-8)


def test_partition_stats_merge_and_empty_policy_have_hand_checked_numbers() -> None:
    """Центры (0, 0) и (4, 0). Точки (0, 0), (0, 2), (4, 1).

    (0, 0) ближе к первому центру, вклад 0.
    (0, 2) ближе к первому, вклад 4.
    (4, 1) ближе ко второму, вклад 1.
    Второй раздел добавляет (4, 0) ко второму центру с вкладом 0.
    """

    centers = [[0.0, 0.0], [4.0, 0.0]]
    first = list(
        partition_stats(
            [_Row([0.0, 0.0]), _Row([0.0, 2.0]), _Row([4.0, 1.0])],
            centers,
        )
    )
    second = list(partition_stats([_Row([4.0, 0.0])], centers))
    assert dict(first)[0] == (2, [0.0, 2.0], 4.0)
    assert dict(first)[1] == (1, [4.0, 1.0], 1.0)
    assert dict(second)[1][0] == 1
    merged = {
        0: merge_stats(dict(first)[0], dict(second)[0]),
        1: merge_stats(dict(first)[1], dict(second)[1]),
    }
    assert merged[0] == (2, [0.0, 2.0], 4.0)
    assert merged[1] == (2, [8.0, 1.0], 1.0)
    new_centers, counts, wcss, empty = recompute_centers(merged, centers, EmptyClusterPolicy.KEEP)
    assert counts == [2, 2]
    assert empty == []
    assert wcss == 5.0
    assert new_centers[0] == pytest.approx([0.0, 1.0])
    assert new_centers[1] == pytest.approx([4.0, 0.5])

    empty_stats = {
        0: (4, [8.0, 0.0], 0.0),
        1: (0, [0.0, 0.0], 0.0),
    }
    kept_centers, kept_counts, _, kept_empty = recompute_centers(
        empty_stats,
        centers,
        EmptyClusterPolicy.KEEP,
    )
    assert kept_counts == [4, 0]
    assert kept_empty == [1]
    assert kept_centers[1] == [4.0, 0.0]
    assert kept_centers[0] == pytest.approx([2.0, 0.0])


def test_numpy_nearest_matches_python_and_breaks_ties_to_lower_index() -> None:
    point = [1.0, 0.0]
    centers = [[0.0, 0.0], [2.0, 0.0]]
    # Оба центра на расстоянии 1. Побеждает меньший номер.
    assert nearest(point, centers)[0] == 0
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(40, 8))
    center_matrix = rng.normal(size=(5, 8))
    labels = np.argmin(squared_distances(matrix, center_matrix), axis=1)
    for index in range(len(matrix)):
        cluster_id, distance = nearest(matrix[index].tolist(), center_matrix.tolist())
        assert cluster_id == int(labels[index])
        assert distance == pytest.approx(float(squared_distances(matrix, center_matrix)[index, cluster_id]))


def test_silhouette_is_high_for_two_compact_groups() -> None:
    matrix = np.array([[0.0, 0.0], [0.1, 0.0], [10.0, 0.0], [10.1, 0.0]])
    score = silhouette_mean(matrix, np.array([0, 0, 1, 1]))
    assert score > 0.9
    assert np.isnan(silhouette_mean(matrix[:2], np.array([0, 0])))


def test_one_obvious_cluster(spark) -> None:
    rows = []
    for left, right in ((0.0, 0.0), (2.0, 0.0), (0.0, 2.0), (2.0, 2.0)):
        point = [0.0] * 8
        point[0] = left
        point[1] = right
        rows.append(point)
    config = make_config(k=1, initial_centers=[[0.0] * 8])
    result = fit(frame_from_rows(spark, rows), config)
    assert_healthy(result, config)
    assert result.n == 4
    assert result.final_counts == [4]
    assert result.centers[0] == pytest.approx([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert result.final_wcss == pytest.approx(8.0)
    assert result.stop_reason is StopReason.TOLERANCE
    assert result.history[-1]["WCSS"] == pytest.approx(8.0)


def test_two_separated_clusters(spark) -> None:
    rows = [[0.0] * 8 for _ in range(10)] + [[5.0] * 8 for _ in range(10)]
    initial = [[0.0] * 8, [5.0] * 8]
    config = make_config(k=2, initial_centers=initial, tol=1e-9)
    frame = frame_from_rows(spark, rows)
    result = fit(frame, config)
    assert_healthy(result, config)
    assert result.final_wcss == pytest.approx(0.0)
    assert result.final_counts == [10, 10]
    assert result.centers[0] == pytest.approx([0.0] * 8)
    assert result.centers[1] == pytest.approx([5.0] * 8)
    counts = {
        row["prediction"]: row["count"]
        for row in assign(frame, result.centers).groupBy("prediction").count().collect()
    }
    assert counts == {0: 10, 1: 10}


def test_identical_points(spark) -> None:
    rows = [[3.0] * 8 for _ in range(12)]
    config = make_config(k=1, initial_centers=[[0.0] * 8])
    result = fit(frame_from_rows(spark, rows), config)
    assert_healthy(result, config)
    assert result.centers[0] == pytest.approx([3.0] * 8)
    assert result.final_wcss == pytest.approx(0.0)
    assert result.history[0]["WCSS"] == pytest.approx(12 * 8 * 9)


def test_empty_input(spark) -> None:
    frame = spark.createDataFrame([], FEATURE_SCHEMA)
    config = make_config(k=1, init=InitMethod.RANDOM)
    with pytest.raises(ValueError, match="пуст"):
        fit(frame, config)


def test_empty_cluster_keeps_previous_center(spark) -> None:
    rows = [[0.0] * 8 for _ in range(30)]
    initial = [[0.0] * 8, [8.0] * 8]
    config = make_config(k=2, initial_centers=initial)
    result = fit(frame_from_rows(spark, rows), config)
    assert_healthy(result, config)
    assert result.final_counts == [30, 0]
    assert result.empty_clusters == [1]
    assert result.centers[1] == pytest.approx([8.0] * 8)
    assert result.centers[0] == pytest.approx([0.0] * 8)
    assert result.final_wcss == pytest.approx(0.0)


def test_nan_and_infinity_are_rejected(spark) -> None:
    nan_row = [1.0] * 8
    nan_row[3] = float("nan")
    inf_row = [1.0] * 8
    inf_row[5] = float("inf")
    config = make_config(k=1, init=InitMethod.RANDOM)
    with pytest.raises(ValueError, match="NaN"):
        fit(frame_from_rows(spark, [[1.0] * 8, nan_row]), config)
    with pytest.raises(ValueError, match="бесконеч"):
        fit(frame_from_rows(spark, [[1.0] * 8, inf_row]), config)


def test_local_matches_distributed(spark) -> None:
    rows = []
    for base in (0, 10, 20):
        for offset in range(6):
            point = [0.0] * 8
            point[0] = float(base)
            point[1] = float(offset % 3)
            rows.append(point)
    initial = [[0.0] * 8, [10.0] * 8, [20.0] * 8]
    config = make_config(k=3, initial_centers=initial, num_partitions=2, max_iter=8)
    distributed = fit(frame_from_rows(spark, rows), config)
    local = local_fit(np.asarray(rows, dtype=np.float64), config)
    assert_healthy(distributed, config)
    assert distributed.n == local.n == 18
    assert len(distributed.history) == len(local.history)
    for left, right in zip(distributed.centers, local.centers, strict=True):
        assert left == pytest.approx(right, abs=1e-9)
    for left, right in zip(distributed.history, local.history, strict=True):
        assert left["WCSS"] == pytest.approx(right["WCSS"], abs=1e-8)
        assert left["center_shift"] == pytest.approx(right["center_shift"], abs=1e-8)
    assert distributed.final_counts == local.final_counts


def test_same_seed_is_reproducible(spark) -> None:
    rng = np.random.default_rng(123)
    matrix = rng.normal(size=(70, 8))
    frame = frame_from_rows(spark, matrix.tolist()).repartition(2, "id").cache()
    frame.count()
    for method in (InitMethod.RANDOM, InitMethod.KMEANS_PP):
        config = make_config(
            k=3,
            seed=11,
            init=method,
            initial_centers=None,
            num_partitions=2,
            max_iter=8,
            tol=1e-4,
        )
        first = fit(frame, config, repartition=False, validate=False, n=70)
        second = fit(frame, config, repartition=False, validate=False, n=70)
        assert_healthy(first, config)
        assert first.stop_reason == second.stop_reason
        assert len(first.history) == len(second.history)
        for left, right in zip(first.centers, second.centers, strict=True):
            assert left == pytest.approx(right, abs=1e-9)
        for left, right in zip(first.history, second.history, strict=True):
            assert left["WCSS"] == pytest.approx(right["WCSS"], abs=1e-8)
