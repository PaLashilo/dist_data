"""Проверки разбиения и того, что раздел возвращает одну сумму, а не построчные градиенты."""

import numpy as np
import pytest

from src.data import FEATURE_NAMES, assert_no_overlap, build_frame, split_frames
from src.distributed_logreg import (
    cache_blocks,
    fit_loop,
    init_parameters,
    make_aggregates,
    sum_gradients,
)
from src.train_random_forest import assemble, fit_forest, forest_structure


def _collect_sorted(frame, columns):
    rows = frame.select(*columns).collect()
    return sorted(tuple(row[column] for column in columns) for row in rows)


def test_split_is_reproducible_and_does_not_depend_on_partition_count(spark):
    first = build_frame(spark, 400, num_partitions=2)
    second = build_frame(spark, 400, num_partitions=7)
    columns = ["id", "split", "x1", "label"]
    assert _collect_sorted(first, columns) == _collect_sorted(second, columns)


def test_splits_do_not_overlap_and_cover_every_id(spark):
    frame = build_frame(spark, 500, num_partitions=4).cache()
    train, valid, test = split_frames(frame)
    report = assert_no_overlap(train, valid, test, n_rows=500)
    assert report["overlaps"] == {"train_valid": 0, "train_test": 0, "valid_test": 0}
    assert sum(report["counts"].values()) == 500

    train_ids = {row.id for row in train.select("id").collect()}
    valid_ids = {row.id for row in valid.select("id").collect()}
    test_ids = {row.id for row in test.select("id").collect()}
    assert train_ids.isdisjoint(valid_ids)
    assert train_ids.isdisjoint(test_ids)
    assert valid_ids.isdisjoint(test_ids)
    assert train_ids | valid_ids | test_ids == set(range(500))
    frame.unpersist()


def test_partition_gradient_sum_matches_batch_and_is_not_per_row(spark):
    rows = [
        (float(i), float(i % 3), float((i * 2) % 5), 0.2, 0.4, float(i % 2))
        for i in range(40)
    ]
    frame = spark.createDataFrame(rows, FEATURE_NAMES + ["label"])
    blocks, n_rows = cache_blocks(frame, FEATURE_NAMES, num_partitions=4)
    assert n_rows == 40
    n_partial_records = blocks.count()
    assert 1 <= n_partial_records <= 4
    assert n_partial_records < n_rows

    weights = np.array([0.2, -0.1, 0.0, 0.3, -0.4])
    bias = 0.1
    train_aggregate, _ = make_aggregates(spark.sparkContext, blocks, blocks, dimension=5, n_bins=8)
    grad_w, grad_b, loss_sum, count = train_aggregate(weights, bias)
    features = np.array([row[:5] for row in rows], dtype=np.float64)
    labels = np.array([row[5] for row in rows], dtype=np.float64)
    expected_w, expected_b, expected_loss, expected_n = sum_gradients(features, labels, weights, bias)
    assert count == expected_n
    assert grad_b == expected_b or abs(grad_b - expected_b) < 1e-8
    assert abs(loss_sum - expected_loss) < 1e-8
    assert np.allclose(grad_w, expected_w, atol=1e-8)


def test_spark_fit_matches_numpy_fit_including_l2(spark):
    rng = np.random.default_rng(3)
    features = rng.normal(size=(24, 5))
    labels = (features[:, 0] - 0.5 * features[:, 1] > 0).astype(np.float64)
    rows = [tuple(features[i].tolist()) + (float(labels[i]),) for i in range(24)]
    frame = spark.createDataFrame(rows, FEATURE_NAMES + ["label"])
    blocks, _ = cache_blocks(frame, FEATURE_NAMES, num_partitions=3)
    train_aggregate, valid_aggregate = make_aggregates(spark.sparkContext, blocks, blocks, dimension=5, n_bins=16)
    weights, bias = init_parameters(5, seed=1, scale=0.0)

    def numpy_train(current_w, current_b):
        return sum_gradients(features, labels, current_w, current_b)

    def numpy_valid(current_w, current_b):
        _, _, loss_sum, count = sum_gradients(features, labels, current_w, current_b)
        return loss_sum, count, 0.5

    spark_result = fit_loop(train_aggregate, valid_aggregate, weights.copy(), bias, 0.3, 0.2, max_iter=4, patience=10, min_delta=0.0)
    numpy_result = fit_loop(numpy_train, numpy_valid, weights.copy(), bias, 0.3, 0.2, max_iter=4, patience=10, min_delta=0.0)
    assert np.allclose(spark_result["w"], numpy_result["w"], atol=1e-6, rtol=1e-5)
    assert spark_result["b"] == pytest.approx(numpy_result["b"], abs=1e-6)
    assert spark_result["history"][-1]["train_loss"] == pytest.approx(numpy_result["history"][-1]["train_loss"], abs=1e-6)


def test_tiny_forest_and_structure(spark):
    rng = np.random.default_rng(4)
    features = rng.normal(size=(60, 5))
    labels = (features[:, 0] > 0).astype(np.float64)
    rows = [tuple(features[i].tolist()) + (float(labels[i]),) for i in range(60)]
    frame = assemble(spark.createDataFrame(rows, FEATURE_NAMES + ["label"]))
    item = {
        "num_trees": 3,
        "max_depth": 2,
        "max_bins": 4,
        "feature_subset_strategy": "sqrt",
        "subsampling_rate": 0.8,
        "seed": 42,
        "impurity": "gini",
        "min_instances_per_node": 1,
        "min_info_gain": 0.0,
        "cache_node_ids": False,
        "max_memory_in_mb": 64,
        "checkpoint_interval": -1,
    }
    model, seconds = fit_forest(frame, item)
    assert seconds > 0.0
    structure = forest_structure(model)
    assert structure["num_trees"] == 3
    assert structure["subsampling_rate"] == 0.8
    assert abs(sum(row["importance"] for row in structure["feature_importances"]) - 1.0) < 1e-6
