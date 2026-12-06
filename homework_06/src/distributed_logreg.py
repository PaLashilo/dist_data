"""Своя логистическая регрессия: полный батч, синхронная сумма градиентов по разделам.

Формула, которую минимизирует шаг (смещение не регуляризуется):

    L(w, b) = (1/n) * Σ ℓ(w·x_i + b, y_i) + (λ/2) * ||w||^2
    ℓ(z, y) = max(z, 0) - y*z + log(1 + exp(-|z|))

Градиент по логиту равен sigmoid(z) - y. Раздел возвращает суммы градиента, суммы
потерь и число строк. На драйвер приезжает вектор длины d, а не строки и не
построчные градиенты. L2 добавляется один раз после нормировки, иначе штраф
умножился бы на число разделов.

Мини-пакет здесь — вся обучающая часть. Обновление происходит только после
объединения всех разделов, поэтому шаг синхронный.
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timezone

import numpy as np
from pyspark import StorageLevel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.data import FEATURE_NAMES, load_split
from src.metrics import classification_metrics, median, pr_auc_from_histogram, spark_curve_auc
from src.paths import CONFIGS, RESULTS
from src.plots import save_bars, save_learning_curve
from src.results_io import append_measurements, read_json, write_json
from src.spark_utils import (
    build_spark,
    fetch_completed_stages,
    resource_snapshot,
    stage_ids,
    stages_since,
    summarize_stages,
)

RAW_MEASUREMENTS = RESULTS / "raw_measurements.csv"


class NonFiniteParameters(RuntimeError):
    """NaN или бесконечность в параметрах или в суммах градиента. Запуск этой конфигурации останавливается."""

    def __init__(self, diagnostics: dict):
        self.diagnostics = diagnostics
        super().__init__(diagnostics["message"])


def stable_sigmoid(z) -> np.ndarray:
    """Сигмоида без переполнения exp. Для z >= 0 считается 1/(1+e^{-z}), иначе e^{z}/(1+e^{z})."""
    values = np.asarray(z, dtype=np.float64)
    scalar = values.ndim == 0
    if scalar:
        values = values.reshape(1)
    out = np.empty(values.shape, dtype=np.float64)
    positive = values >= 0.0
    negative = ~positive
    if np.any(positive):
        out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    if np.any(negative):
        exp_z = np.exp(values[negative])
        out[negative] = exp_z / (1.0 + exp_z)
    if scalar:
        return out.reshape(())
    return out


def stable_log_loss(z, y) -> np.ndarray:
    logits = np.asarray(z, dtype=np.float64)
    labels = np.asarray(y, dtype=np.float64)
    return np.maximum(logits, 0.0) - labels * logits + np.log1p(np.exp(-np.abs(logits)))


def init_parameters(dimension: int, seed: int, scale: float) -> tuple[np.ndarray, float]:
    """Явная инициализация. scale=0 — нули. Иначе нормальное зерно seed, масштаб scale."""
    if dimension <= 0:
        raise ValueError("Размерность признаков должна быть положительной")
    if scale < 0.0:
        raise ValueError("Масштаб инициализации не может быть отрицательным")
    if scale == 0.0:
        return np.zeros(dimension, dtype=np.float64), 0.0
    rng = np.random.default_rng(seed)
    weights = rng.normal(0.0, scale, size=dimension).astype(np.float64)
    bias = float(rng.normal(0.0, scale))
    return weights, bias


def sum_gradients(features: np.ndarray, labels: np.ndarray, weights: np.ndarray, bias: float):
    """Суммы, не средние: среднее считается на драйвере после сложения разделов."""
    logits = features @ weights + bias
    residual = stable_sigmoid(logits) - labels
    grad_w = features.T @ residual
    grad_b = float(residual.sum())
    loss_sum = float(stable_log_loss(logits, labels).sum())
    return grad_w, grad_b, loss_sum, int(labels.shape[0])


def objective_from_sums(loss_sum: float, n: int, weights: np.ndarray, l2: float) -> float:
    return loss_sum / float(n) + 0.5 * l2 * float(np.dot(weights, weights))


def mean_objective_and_grad(features, labels, weights, bias, l2):
    grad_w_sum, grad_b_sum, loss_sum, n = sum_gradients(features, labels, weights, bias)
    loss = objective_from_sums(loss_sum, n, weights, l2)
    grad_w = grad_w_sum / float(n) + l2 * weights
    grad_b = grad_b_sum / float(n)
    return loss, grad_w, grad_b


def apply_update(weights, bias, grad_w_sum, grad_b_sum, n, learning_rate, l2):
    """w := w - η * ((1/n) Σ (p-y)x + λ w),  b := b - η * ((1/n) Σ (p-y))."""
    scale = float(n)
    grad_w = grad_w_sum / scale + l2 * weights
    grad_b = float(grad_b_sum) / scale
    return weights - learning_rate * grad_w, float(bias) - learning_rate * grad_b


def check_finite(weights: np.ndarray, bias: float, diagnostics: dict) -> None:
    bad_weight = ~np.isfinite(weights)
    bias_ok = bool(np.isfinite(bias))
    if not np.any(bad_weight) and bias_ok:
        return
    payload = dict(diagnostics)
    payload["non_finite_w_indices"] = [int(index) for index in np.flatnonzero(bad_weight)]
    payload["b_finite"] = bias_ok
    payload["max_abs_finite_w"] = float(np.max(np.abs(weights[np.isfinite(weights)]))) if np.any(np.isfinite(weights)) else None
    payload["message"] = (
        "Параметры перестали быть конечными на итерации {iteration}: "
        "индексы w={indices}, b_finite={b_ok}, lr={lr}, l2={l2}".format(
            iteration=payload.get("iteration"),
            indices=payload["non_finite_w_indices"],
            b_ok=bias_ok,
            lr=payload.get("learning_rate"),
            l2=payload.get("l2"),
        )
    )
    raise NonFiniteParameters(payload)


def fit_loop(
    train_aggregate,
    valid_aggregate,
    weights: np.ndarray,
    bias: float,
    learning_rate: float,
    l2: float,
    max_iter: int,
    patience: int,
    min_delta: float,
) -> dict:
    """Общий цикл для numpy и Spark. Остановка — по проверочной полной потере, не по PR-AUC.

    В историю пишется обучающая потеря до шага (её градиент только что посчитан)
    и проверочная потеря уже после шага. В модель возвращаются веса лучшей
    проверочной итерации, а не последней.
    """
    if patience < 1:
        raise ValueError("patience должен быть не меньше 1")
    history = []
    best_w = weights.copy()
    best_b = float(bias)
    best_val = math_inf()
    best_iteration = 0
    stall = 0
    stop_reason = "max_iter"
    started = time.perf_counter()

    for iteration in range(1, max_iter + 1):
        grad_w_sum, grad_b_sum, loss_sum, n_train = train_aggregate(weights, bias)
        if n_train <= 0:
            raise RuntimeError("Обучающая часть пуста")
        if not np.isfinite(loss_sum) or not np.isfinite(grad_w_sum).all() or not np.isfinite(grad_b_sum):
            raise NonFiniteParameters(
                {
                    "reason": "non_finite_aggregated_gradient",
                    "iteration": iteration,
                    "learning_rate": learning_rate,
                    "l2": l2,
                    "train_loss_sum": None if not np.isfinite(loss_sum) else float(loss_sum),
                    "message": f"Сумма градиента или потерь не конечна на итерации {iteration}",
                }
            )
        train_loss = objective_from_sums(loss_sum, n_train, weights, l2)
        weights, bias = apply_update(weights, bias, grad_w_sum, grad_b_sum, n_train, learning_rate, l2)
        check_finite(
            weights,
            bias,
            {
                "reason": "non_finite_parameters",
                "iteration": iteration,
                "learning_rate": learning_rate,
                "l2": l2,
                "train_loss": train_loss,
            },
        )
        val_loss_sum, n_valid, pr_auc = valid_aggregate(weights, bias)
        if n_valid <= 0:
            raise RuntimeError("Проверочная часть пуста")
        if not np.isfinite(val_loss_sum) or not np.isfinite(pr_auc):
            raise NonFiniteParameters(
                {
                    "reason": "non_finite_validation",
                    "iteration": iteration,
                    "learning_rate": learning_rate,
                    "l2": l2,
                    "message": f"Проверочная потеря или PR-AUC не конечны на итерации {iteration}",
                }
            )
        val_loss = objective_from_sums(val_loss_sum, n_valid, weights, l2)
        history.append(
            {
                "iteration": iteration,
                "train_loss": float(train_loss),
                "validation_loss": float(val_loss),
                "PR-AUC": float(pr_auc),
                "elapsed_seconds": time.perf_counter() - started,
                "n_train": int(n_train),
                "n_valid": int(n_valid),
                "w": weights.copy(),
                "b": float(bias),
            }
        )
        if val_loss < best_val - min_delta:
            best_val = float(val_loss)
            best_w = weights.copy()
            best_b = float(bias)
            best_iteration = iteration
            stall = 0
        else:
            stall += 1
            if stall >= patience:
                stop_reason = "early_stopping"
                break

    return {
        "w": best_w,
        "b": best_b,
        "history": history,
        "stop_reason": stop_reason,
        "best_iteration": best_iteration,
        "best_validation_loss": best_val,
        "iterations_run": len(history),
        "patience": patience,
        "min_delta": min_delta,
        "learning_rate": learning_rate,
        "l2": l2,
    }


def math_inf() -> float:
    return float("inf")


def _rows_to_one_block(iterator, dimension: int):
    """Исполнитель собирает только свой раздел. На драйвер этот список не уезжает."""
    rows = []
    append = rows.append
    for row in iterator:
        append(tuple(row))
    if not rows:
        return iter(())
    array = np.asarray(rows, dtype=np.float64)
    features = np.ascontiguousarray(array[:, :dimension])
    labels = np.ascontiguousarray(array[:, dimension])
    return iter(((features, labels),))


def cache_blocks(df: DataFrame, feature_names: list[str], num_partitions: int):
    dimension = len(feature_names)
    projected = df.select(*[F.col(name) for name in feature_names], F.col("label")).repartition(num_partitions)
    blocks = projected.rdd.mapPartitions(lambda iterator: _rows_to_one_block(iterator, dimension))
    blocks = blocks.persist(StorageLevel.MEMORY_AND_DISK)
    n_rows = blocks.map(lambda block: int(block[1].shape[0])).treeAggregate(0, lambda left, right: left + right, lambda left, right: left + right)
    return blocks, int(n_rows)


def _gradient_partition(bc_weights, bc_bias):
    def partition(iterator):
        weights = np.asarray(bc_weights.value, dtype=np.float64)
        bias = float(bc_bias.value)
        grad_w = np.zeros(weights.shape[0], dtype=np.float64)
        grad_b = 0.0
        loss_sum = 0.0
        count = 0
        for features, labels in iterator:
            part_w, part_b, part_loss, part_n = sum_gradients(features, labels, weights, bias)
            grad_w += part_w
            grad_b += part_b
            loss_sum += part_loss
            count += part_n
        return iter([(grad_w, grad_b, loss_sum, count)])

    return partition


def _validation_partition(bc_weights, bc_bias, n_bins: int):
    def partition(iterator):
        weights = np.asarray(bc_weights.value, dtype=np.float64)
        bias = float(bc_bias.value)
        loss_sum = 0.0
        count = 0
        positive = np.zeros(n_bins, dtype=np.int64)
        negative = np.zeros(n_bins, dtype=np.int64)
        for features, labels in iterator:
            logits = features @ weights + bias
            loss_sum += float(stable_log_loss(logits, labels).sum())
            count += int(labels.shape[0])
            probability = stable_sigmoid(logits)
            bins = np.minimum((probability * n_bins).astype(np.int64), n_bins - 1)
            positive_mask = labels >= 0.5
            positive += np.bincount(bins[positive_mask], minlength=n_bins)
            negative += np.bincount(bins[~positive_mask], minlength=n_bins)
        return iter([(loss_sum, count, positive, negative)])

    return partition


def _tree_sum_gradients(rdd, dimension: int):
    zero = (np.zeros(dimension, dtype=np.float64), 0.0, 0.0, 0)

    def add(left, right):
        return (left[0] + right[0], left[1] + right[1], left[2] + right[2], left[3] + right[3])

    return rdd.treeAggregate(zero, add, add)


def _tree_sum_validation(rdd, n_bins: int):
    zero = (0.0, 0, np.zeros(n_bins, dtype=np.int64), np.zeros(n_bins, dtype=np.int64))

    def add(left, right):
        return (left[0] + right[0], left[1] + right[1], left[2] + right[2], left[3] + right[3])

    loss_sum, count, positive, negative = rdd.treeAggregate(zero, add, add)
    return float(loss_sum), int(count), pr_auc_from_histogram(positive, negative)


def make_aggregates(sc, train_blocks, valid_blocks, dimension: int, n_bins: int):
    """Каждая итерация заново широковещательно рассылает текущие w и b."""

    def train_aggregate(weights, bias):
        bc_weights = sc.broadcast(np.ascontiguousarray(weights, dtype=np.float64))
        bc_bias = sc.broadcast(float(bias))
        try:
            partials = train_blocks.mapPartitions(_gradient_partition(bc_weights, bc_bias))
            return _tree_sum_gradients(partials, dimension)
        finally:
            _destroy_broadcast(bc_weights)
            _destroy_broadcast(bc_bias)

    def valid_aggregate(weights, bias):
        bc_weights = sc.broadcast(np.ascontiguousarray(weights, dtype=np.float64))
        bc_bias = sc.broadcast(float(bias))
        try:
            partials = valid_blocks.mapPartitions(_validation_partition(bc_weights, bc_bias, n_bins))
            return _tree_sum_validation(partials, n_bins)
        finally:
            _destroy_broadcast(bc_weights)
            _destroy_broadcast(bc_bias)

    return train_aggregate, valid_aggregate


def with_linear_score(df: DataFrame, weights: np.ndarray, bias: float, feature_names: list[str]) -> DataFrame:
    logit = F.lit(float(bias))
    for coef, name in zip(weights, feature_names):
        logit = logit + F.lit(float(coef)) * F.col(name)
    score = F.when(logit >= 0.0, 1.0 / (1.0 + F.exp(-logit))).otherwise(F.exp(logit) / (1.0 + F.exp(logit)))
    return df.withColumn("score", score)


def _destroy_broadcast(handle) -> None:
    try:
        handle.destroy()
    except Exception:
        try:
            handle.unpersist()
        except Exception:
            return


def replay_exact_pr_auc(df: DataFrame, history: list[dict], num_bins: int) -> list[dict]:
    """Для одной выбранной конфигурации заменяет мониторинговый PR-AUC гистограммы оценщиком из metrics.py."""
    if history and all("pr_auc_binned" in row for row in history):
        return history
    updated = []
    for row in history:
        weights = np.asarray(row["w"], dtype=np.float64)
        scored = with_linear_score(df, weights, float(row["b"]), FEATURE_NAMES).select("label", "score")
        exact = spark_curve_auc(scored, "areaUnderPR", num_bins)
        copied = dict(row)
        copied["pr_auc_binned"] = row["PR-AUC"]
        copied["PR-AUC"] = exact
        updated.append(copied)
        print(f"  кривая, итерация {row['iteration']}: PR-AUC={exact:.4f}")
    return updated


def config_id(learning_rate: float, l2: float) -> str:
    return f"lr{learning_rate:g}_l2{l2:g}"


def _select_logreg(runs: list[dict]) -> dict:
    successful = [run for run in runs if run.get("status") == "ok"]
    if not successful:
        raise RuntimeError("Ни одна конфигурация SGD не обучилась")
    successful.sort(key=lambda run: (-run["validation"]["pr_auc"], run["validation"]["log_loss"], run["learning_rate"], run["l2"]))
    return successful[0]


def _history_for_disk(history: list[dict]) -> list[dict]:
    exported = []
    for row in history:
        exported.append(
            {
                "iteration": row["iteration"],
                "train_loss": row["train_loss"],
                "validation_loss": row["validation_loss"],
                "PR-AUC": row["PR-AUC"],
                "elapsed_seconds": row["elapsed_seconds"],
                "w": np.asarray(row["w"], dtype=np.float64).tolist(),
                "b": row["b"],
            }
        )
    return exported


def _write_learning_curve(history: list[dict], path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["iteration", "train_loss", "validation_loss", "PR-AUC", "elapsed_seconds"])
        writer.writeheader()
        for row in history:
            writer.writerow(
                {
                    "iteration": row["iteration"],
                    "train_loss": row["train_loss"],
                    "validation_loss": row["validation_loss"],
                    "PR-AUC": row["PR-AUC"],
                    "elapsed_seconds": row["elapsed_seconds"],
                }
            )


def run_nan_diagnostic() -> dict:
    """Короткий запуск на двух числах, который обязан оборваться диагностикой, а не молча продолжить."""

    def train_aggregate(weights, bias):
        return np.array([np.nan]), 0.0, 0.0, 1

    def valid_aggregate(weights, bias):
        return 0.0, 1, 0.5

    weights, bias = init_parameters(1, seed=0, scale=0.0)
    try:
        fit_loop(train_aggregate, valid_aggregate, weights, bias, learning_rate=1.0, l2=0.0, max_iter=3, patience=2, min_delta=0.0)
    except NonFiniteParameters as exc:
        return exc.diagnostics
    raise RuntimeError("Диагностический запуск с NaN не остановился")


def _measurement(resources_info: dict, **kwargs) -> dict:
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "workers": resources_info.get("workers_excluding_driver"),
        "cores": resources_info.get("cores"),
        "driver_memory_mb": resources_info.get("driver_memory_mb"),
    }
    row.update(kwargs)
    return row


def _fit_spark_lr(train_features: DataFrame, reg_param: float, control: dict):
    estimator = LogisticRegression(
        featuresCol="features",
        labelCol="label",
        regParam=float(reg_param),
        elasticNetParam=float(control["elastic_net_param"]),
        maxIter=int(control["max_iter"]),
        tol=float(control["tol"]),
        standardization=bool(control["standardization"]),
        fitIntercept=bool(control["fit_intercept"]),
        family=control["family"],
        aggregationDepth=int(control["aggregation_depth"]),
    )
    started = time.perf_counter()
    model = estimator.fit(train_features)
    fit_seconds = time.perf_counter() - started
    coefficients = np.asarray(model.coefficients.toArray(), dtype=np.float64)
    if not np.isfinite(coefficients).all() or not np.isfinite(model.intercept):
        raise RuntimeError(f"Spark LR вернул неконечные коэффициенты при regParam={reg_param}")
    return model, fit_seconds, coefficients, float(model.intercept)


def probability_score(df: DataFrame) -> DataFrame:
    """Второй элемент probability — класс 1. vector_to_array остаётся в JVM."""
    return df.withColumn("score", vector_to_array(F.col("probability"))[1])


def run(data_config: dict, resources: dict, logreg_config: dict, evaluation_config: dict) -> dict:
    results_path = RESULTS / "logreg_results.json"
    previous = read_json(results_path) if results_path.exists() else {}
    spark = build_spark(resources, app_suffix="logreg")
    try:
        partitions = int(resources["data_partitions"])
        train_df = load_split(spark, "train").cache()
        valid_df = load_split(spark, "valid").cache()
        n_train = int(train_df.count())
        n_valid = int(valid_df.count())
        train_blocks, n_train_blocks = cache_blocks(train_df, FEATURE_NAMES, partitions)
        valid_blocks, n_valid_blocks = cache_blocks(valid_df, FEATURE_NAMES, partitions)
        if n_train_blocks != n_train or n_valid_blocks != n_valid:
            raise RuntimeError(
                f"Блоки потеряли строки: train {n_train_blocks}/{n_train}, valid {n_valid_blocks}/{n_valid}"
            )
        resources_info = resource_snapshot(spark, resources, {"train": partitions, "valid": partitions})
        resources_info["n_train"] = n_train
        resources_info["n_valid"] = n_valid
        if not previous:
            append_measurements(
                RAW_MEASUREMENTS,
                [
                    _measurement(
                        resources_info,
                        model="data",
                        phase="cache",
                        config_id="train_valid",
                        repeat=0,
                        seconds=0.0,
                        split="train+valid",
                        n_rows=n_train + n_valid,
                        partitions=partitions,
                        notes="materialized_before_timing",
                    )
                ],
            )

        nan_diagnostics = previous.get("nan_diagnostics") or run_nan_diagnostic()
        write_json(RESULTS / "nan_diagnostics.json", nan_diagnostics)

        dimension = len(FEATURE_NAMES)
        n_bins = int(logreg_config["histogram_bins"])
        train_aggregate, valid_aggregate = make_aggregates(
            spark.sparkContext, train_blocks, valid_blocks, dimension, n_bins
        )
        runs = list(previous.get("runs") or [])
        history_path = RESULTS / "logreg_histories.json"
        stored_histories = read_json(history_path) if history_path.exists() else {}
        for run in runs:
            if not run.get("history") and run["config_id"] in stored_histories:
                run["history"] = stored_histories[run["config_id"]]
        done = {run["config_id"] for run in runs if run.get("status") in {"ok", "non_finite"}}
        selected_stage_summary = previous.get("selected_fit_stages")

        for learning_rate in logreg_config["learning_rates"]:
            for l2 in logreg_config["l2_values"]:
                identifier = config_id(float(learning_rate), float(l2))
                if identifier in done:
                    print(f"SGD {identifier} уже есть, пропускаю")
                    continue
                weights, bias = init_parameters(dimension, int(logreg_config["init_seed"]), float(logreg_config["init_scale"]))
                print(f"SGD {identifier}: старт, w={weights.tolist()}, b={bias}")
                started = time.perf_counter()
                try:
                    fitted = fit_loop(
                        train_aggregate,
                        valid_aggregate,
                        weights,
                        bias,
                        float(learning_rate),
                        float(l2),
                        int(logreg_config["max_iter"]),
                        int(logreg_config["patience"]),
                        float(logreg_config["min_delta"]),
                    )
                except NonFiniteParameters as exc:
                    fit_seconds = time.perf_counter() - started
                    run = {
                        "status": "non_finite",
                        "config_id": identifier,
                        "learning_rate": float(learning_rate),
                        "l2": float(l2),
                        "fit_seconds": fit_seconds,
                        "diagnostics": exc.diagnostics,
                    }
                    runs.append(run)
                    append_measurements(
                        RAW_MEASUREMENTS,
                        [
                            _measurement(
                                resources_info,
                                model="sgd",
                                phase="search_fit",
                                config_id=identifier,
                                repeat=0,
                                seconds=fit_seconds,
                                learning_rate=learning_rate,
                                l2=l2,
                                split="train",
                                n_rows=n_train,
                                partitions=partitions,
                                stop_reason="non_finite",
                                notes=exc.diagnostics.get("message", ""),
                            )
                        ],
                    )
                    _store_partial(results_path, runs, nan_diagnostics, resources_info, logreg_config, selected_stage_summary)
                    print(f"SGD {identifier} остановлен: {exc}")
                    continue

                fit_seconds = time.perf_counter() - started
                scored = with_linear_score(valid_df, fitted["w"], fitted["b"], FEATURE_NAMES)
                eval_started = time.perf_counter()
                validation = classification_metrics(
                    scored,
                    threshold=float(evaluation_config["threshold"]),
                    num_bins=int(evaluation_config["auc_num_bins"]),
                    clip_eps=float(evaluation_config["log_loss_clip_eps"]),
                )
                eval_seconds = time.perf_counter() - eval_started
                run = {
                    "status": "ok",
                    "config_id": identifier,
                    "learning_rate": float(learning_rate),
                    "l2": float(l2),
                    "fit_seconds": fit_seconds,
                    "eval_seconds": eval_seconds,
                    "stop_reason": fitted["stop_reason"],
                    "best_iteration": fitted["best_iteration"],
                    "iterations_run": fitted["iterations_run"],
                    "best_validation_loss": fitted["best_validation_loss"],
                    "w": fitted["w"].tolist(),
                    "b": fitted["b"],
                    "validation": validation,
                    "history": _history_for_disk(fitted["history"]),
                    "init_seed": int(logreg_config["init_seed"]),
                    "init_scale": float(logreg_config["init_scale"]),
                }
                runs.append(run)
                append_measurements(
                    RAW_MEASUREMENTS,
                    [
                        _measurement(
                            resources_info,
                            model="sgd",
                            phase="search_fit",
                            config_id=identifier,
                            repeat=0,
                            seconds=fit_seconds,
                            learning_rate=learning_rate,
                            l2=l2,
                            split="train",
                            n_rows=n_train,
                            partitions=partitions,
                            stop_reason=fitted["stop_reason"],
                            notes=f"best_iteration={fitted['best_iteration']}",
                        ),
                        _measurement(
                            resources_info,
                            model="sgd",
                            phase="search_eval",
                            config_id=identifier,
                            repeat=0,
                            seconds=eval_seconds,
                            learning_rate=learning_rate,
                            l2=l2,
                            pr_auc=validation["pr_auc"],
                            roc_auc=validation["roc_auc"],
                            log_loss=validation["log_loss"],
                            precision=validation["precision"],
                            recall=validation["recall"],
                            threshold=validation["threshold"],
                            split="valid",
                            n_rows=n_valid,
                            partitions=partitions,
                            stop_reason=fitted["stop_reason"],
                        ),
                    ],
                )
                _store_partial(results_path, runs, nan_diagnostics, resources_info, logreg_config, selected_stage_summary)
                print(
                    f"SGD {identifier}: stop={fitted['stop_reason']} best_iter={fitted['best_iteration']} "
                    f"valid_pr_auc={validation['pr_auc']:.4f} valid_log_loss={validation['log_loss']:.4f} fit_s={fit_seconds:.1f}"
                )

        selected = _select_logreg(runs)
        if not selected.get("history"):
            raise RuntimeError(f"У {selected['config_id']} нет истории итераций, кривую построить нельзя")
        print(f"Точный PR-AUC по итерациям выбранной конфигурации {selected['config_id']}")
        selected["history"] = replay_exact_pr_auc(valid_df, selected["history"], int(evaluation_config["auc_num_bins"]))
        for run in runs:
            if run["config_id"] == selected["config_id"]:
                run["history"] = selected["history"]
        curve_path = RESULTS / "learning_curve.csv"
        _write_learning_curve(selected["history"], curve_path)
        save_learning_curve(
            selected["history"],
            int(selected["best_iteration"]),
            RESULTS / "learning_curve.png",
            f"Кривая {selected['config_id']}",
        )
        _write_history_table(runs, RESULTS / "logreg_history_all.csv")
        save_bars(
            [run["config_id"] for run in runs if run.get("status") == "ok"],
            [run["validation"]["pr_auc"] for run in runs if run.get("status") == "ok"],
            RESULTS / "logreg_validation_pr_auc.png",
            "Проверочный PR-AUC своих конфигураций SGD",
            "PR-AUC",
        )

        repeats = int(evaluation_config["timing_repeats"])
        timing_path = RESULTS / "sgd_timing.json"
        timed = list(previous.get("timed_refit_seconds") or [])
        if not timed and timing_path.exists():
            sidecar = read_json(timing_path)
            if sidecar.get("config_id") == selected["config_id"]:
                timed = list(sidecar.get("timed_refit_seconds") or [])
                if sidecar.get("selected_fit_stages"):
                    selected_stage_summary = sidecar["selected_fit_stages"]
        if len(timed) < repeats:
            before_refit = stage_ids(fetch_completed_stages(spark)) if resources_info.get("ui_url") else set()
            first_new_repeat = len(timed) + 1
            for repeat in range(len(timed) + 1, repeats + 1):
                weights, bias = init_parameters(dimension, int(logreg_config["init_seed"]), float(logreg_config["init_scale"]))
                started = time.perf_counter()
                refit = fit_loop(
                    train_aggregate,
                    valid_aggregate,
                    weights,
                    bias,
                    float(selected["learning_rate"]),
                    float(selected["l2"]),
                    int(logreg_config["max_iter"]),
                    int(logreg_config["patience"]),
                    float(logreg_config["min_delta"]),
                )
                seconds = time.perf_counter() - started
                timed.append(seconds)
                if repeat == first_new_repeat and resources_info.get("ui_url"):
                    new_stages = stages_since(spark, before_refit)
                    selected_stage_summary = summarize_stages(new_stages, limit=15)
                    selected_stage_summary["window"] = "first_timed_refit_of_selected_sgd"
                append_measurements(
                    RAW_MEASUREMENTS,
                    [
                        _measurement(
                            resources_info,
                            model="sgd",
                            phase="timed_refit",
                            config_id=selected["config_id"],
                            repeat=repeat,
                            seconds=seconds,
                            learning_rate=selected["learning_rate"],
                            l2=selected["l2"],
                            split="train",
                            n_rows=n_train,
                            partitions=partitions,
                            stop_reason=refit["stop_reason"],
                            notes="cache_already_materialized",
                        )
                    ],
                )
                print(f"SGD повтор {repeat}: {seconds:.1f} с, stop={refit['stop_reason']}")
                write_json(
                    timing_path,
                    {
                        "config_id": selected["config_id"],
                        "timed_refit_seconds": timed,
                        "selected_fit_stages": selected_stage_summary,
                    },
                )

        spark_runs, spark_selected, coefficient_comparison, spark_model_path = _run_spark_controls(
            spark,
            train_df,
            valid_df,
            selected,
            logreg_config,
            evaluation_config,
            resources_info,
            partitions,
            n_train,
            n_valid,
            list(previous.get("spark_lr_runs") or []),
        )
        tuning_seconds = sum(run.get("fit_seconds", 0.0) + run.get("eval_seconds", 0.0) for run in runs)
        tuning_seconds += sum(run.get("fit_seconds", 0.0) + run.get("eval_seconds", 0.0) for run in spark_runs)
        # Цена подбора SGD и Spark LR хранятся раздельно: в таблицу они попадают по моделям.
        sgd_tuning = sum(run.get("fit_seconds", 0.0) + run.get("eval_seconds", 0.0) for run in runs)
        spark_tuning = sum(run.get("fit_seconds", 0.0) + run.get("eval_seconds", 0.0) for run in spark_runs)
        payload = {
            "resources": resources_info,
            "nan_diagnostics": nan_diagnostics,
            "formula": {
                "loss": "(1/n) * sum logloss + (l2/2) * ||w||^2",
                "logloss": "max(z,0) - y*z + log(1+exp(-|z|))",
                "gradient_w": "(1/n) * X^T (sigmoid(z)-y) + l2 * w",
                "gradient_b": "(1/n) * sum (sigmoid(z)-y)",
                "mini_batch": "full training split",
                "state_per_partition": "d + 3 numbers (grad_w, grad_b, loss_sum, count); validation adds 2 histograms of histogram_bins",
                "l2_applied": "once on the driver after averaging",
            },
            "grid": {
                "learning_rates": logreg_config["learning_rates"],
                "l2_values": logreg_config["l2_values"],
                "max_iter": logreg_config["max_iter"],
                "patience": logreg_config["patience"],
                "min_delta": logreg_config["min_delta"],
            },
            "runs": _public_runs(runs),
            "selected_config_id": selected["config_id"],
            "selected": _public_run(selected),
            "timed_refit_seconds": timed,
            "train_seconds_median": median(timed),
            "tuning_seconds": sgd_tuning,
            "learning_curve": "results/learning_curve.csv",
            "learning_curve_pr_auc": "BinaryClassificationEvaluator areaUnderPR на проверочной части, numBins из evaluation.json. В цикле для монитора использовалась гистограмма, в файл кривой записан точный оценщик.",
            "selected_fit_stages": selected_stage_summary,
            "spark_lr_runs": spark_runs,
            "spark_lr_selected_config_id": spark_selected["config_id"],
            "spark_lr_selected": spark_selected,
            "spark_lr_tuning_seconds": spark_tuning,
            "spark_lr_model_path": spark_model_path,
            "coefficient_comparison": coefficient_comparison,
            "combined_linear_tuning_seconds_not_for_table": tuning_seconds,
        }
        np.savez(
            _model_dir() / "sgd_best.npz",
            w=np.asarray(selected["w"], dtype=np.float64),
            b=np.array([selected["b"]], dtype=np.float64),
            feature_names=np.array(FEATURE_NAMES),
            learning_rate=np.array([selected["learning_rate"]]),
            l2=np.array([selected["l2"]]),
        )
        write_json(results_path, payload)
        return payload
    finally:
        spark.stop()


def _model_dir():
    path = RESULTS / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _public_run(run: dict) -> dict:
    exported = dict(run)
    exported.pop("history", None)
    return exported


def _public_runs(runs: list[dict]) -> list[dict]:
    return [_public_run(run) for run in runs]


def _store_partial(path, runs, nan_diagnostics, resources_info, logreg_config, stage_summary) -> None:
    write_json(
        path,
        {
            "partial": True,
            "resources": resources_info,
            "nan_diagnostics": nan_diagnostics,
            "runs": _public_runs(runs),
            "histories_embedded": False,
            "selected_fit_stages": stage_summary,
            "grid": {
                "learning_rates": logreg_config["learning_rates"],
                "l2_values": logreg_config["l2_values"],
            },
        },
    )
    # Истории пишем отдельно, чтобы частичный JSON переживал обрыв и не терял кривую.
    histories = {run["config_id"]: run.get("history") for run in runs if run.get("history")}
    if histories:
        write_json(RESULTS / "logreg_histories.json", histories)


def _write_history_table(runs: list[dict], path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["config_id", "iteration", "train_loss", "validation_loss", "PR-AUC", "pr_auc_binned", "elapsed_seconds"],
        )
        writer.writeheader()
        for run in runs:
            for row in run.get("history") or []:
                writer.writerow(
                    {
                        "config_id": run["config_id"],
                        "iteration": row["iteration"],
                        "train_loss": row["train_loss"],
                        "validation_loss": row["validation_loss"],
                        "PR-AUC": row["PR-AUC"],
                        "pr_auc_binned": row.get("pr_auc_binned", ""),
                        "elapsed_seconds": row["elapsed_seconds"],
                    }
                )


def _assemble(df: DataFrame) -> DataFrame:
    assembler = VectorAssembler(inputCols=FEATURE_NAMES, outputCol="features", handleInvalid="error")
    return assembler.transform(df).select("label", "features")


def _run_spark_controls(
    spark,
    train_df,
    valid_df,
    selected_sgd,
    logreg_config,
    evaluation_config,
    resources_info,
    partitions,
    n_train,
    n_valid,
    existing_runs,
):
    control = logreg_config["spark_lr_control"]
    train_features = _assemble(train_df).cache()
    valid_features = _assemble(valid_df).cache()
    train_features.count()
    valid_features.count()
    runs = list(existing_runs)
    done = {run["config_id"] for run in runs if run.get("status") == "ok"}
    models = {}
    for reg_param in control["reg_params"]:
        identifier = f"spark_lr_l2{float(reg_param):g}"
        if identifier in done:
            continue
        model, fit_seconds, coefficients, intercept = _fit_spark_lr(train_features, float(reg_param), control)
        eval_started = time.perf_counter()
        scored = probability_score(model.transform(valid_features))
        validation = classification_metrics(
            scored,
            threshold=float(evaluation_config["threshold"]),
            num_bins=int(evaluation_config["auc_num_bins"]),
            clip_eps=float(evaluation_config["log_loss_clip_eps"]),
        )
        eval_seconds = time.perf_counter() - eval_started
        run = {
            "status": "ok",
            "config_id": identifier,
            "l2": float(reg_param),
            "elastic_net_param": float(control["elastic_net_param"]),
            "max_iter": int(control["max_iter"]),
            "standardization": bool(control["standardization"]),
            "fit_seconds": fit_seconds,
            "eval_seconds": eval_seconds,
            "w": coefficients.tolist(),
            "b": intercept,
            "validation": validation,
        }
        runs.append(run)
        models[identifier] = model
        append_measurements(
            RAW_MEASUREMENTS,
            [
                _measurement(
                    resources_info,
                    model="spark_lr",
                    phase="search_fit",
                    config_id=identifier,
                    repeat=0,
                    seconds=fit_seconds,
                    l2=reg_param,
                    split="train",
                    n_rows=n_train,
                    partitions=partitions,
                    notes="standardization=false",
                ),
                _measurement(
                    resources_info,
                    model="spark_lr",
                    phase="search_eval",
                    config_id=identifier,
                    repeat=0,
                    seconds=eval_seconds,
                    l2=reg_param,
                    pr_auc=validation["pr_auc"],
                    roc_auc=validation["roc_auc"],
                    log_loss=validation["log_loss"],
                    precision=validation["precision"],
                    recall=validation["recall"],
                    threshold=validation["threshold"],
                    split="valid",
                    n_rows=n_valid,
                    partitions=partitions,
                ),
            ],
        )
        print(f"{identifier}: valid_pr_auc={validation['pr_auc']:.4f} fit_s={fit_seconds:.1f}")

    successful = [run for run in runs if run.get("status") == "ok"]
    successful.sort(key=lambda run: (-run["validation"]["pr_auc"], run["validation"]["log_loss"], run["l2"]))
    selected = successful[0]
    repeats = int(evaluation_config["timing_repeats"])
    timed = list(selected.get("timed_refit_seconds") or [])
    # Повторные замеры пишем в выбранную конфигурацию заново, если их ещё нет.
    if len(timed) < repeats:
        for repeat in range(len(timed) + 1, repeats + 1):
            model, seconds, coefficients, intercept = _fit_spark_lr(train_features, float(selected["l2"]), control)
            timed.append(seconds)
            models[selected["config_id"]] = model
            append_measurements(
                RAW_MEASUREMENTS,
                [
                    _measurement(
                        resources_info,
                        model="spark_lr",
                        phase="timed_refit",
                        config_id=selected["config_id"],
                        repeat=repeat,
                        seconds=seconds,
                        l2=selected["l2"],
                        split="train",
                        n_rows=n_train,
                        partitions=partitions,
                        notes="cache_already_materialized",
                    )
                ],
            )
        selected["timed_refit_seconds"] = timed
        selected["train_seconds_median"] = median(timed)
        for run in runs:
            if run["config_id"] == selected["config_id"]:
                run["timed_refit_seconds"] = timed
                run["train_seconds_median"] = median(timed)

    model_path = str(_model_dir() / "spark_lr")
    model_to_save = models.get(selected["config_id"])
    if model_to_save is None:
        model_to_save, _, _, _ = _fit_spark_lr(train_features, float(selected["l2"]), control)
    model_to_save.write().overwrite().save(model_path)

    matched_l2 = float(selected_sgd["l2"])
    matched_model, matched_seconds, matched_w, matched_b = _fit_spark_lr(train_features, matched_l2, control)
    matched_path = str(_model_dir() / "spark_lr_matched_l2")
    matched_model.write().overwrite().save(matched_path)
    sgd_w = np.asarray(selected_sgd["w"], dtype=np.float64)
    comparison = _compare_coefficients(sgd_w, float(selected_sgd["b"]), matched_w, matched_b, FEATURE_NAMES)
    comparison["spark_reg_param"] = matched_l2
    comparison["sgd_l2"] = matched_l2
    comparison["matched_fit_seconds"] = matched_seconds
    comparison["spark_model_path"] = matched_path
    comparison["note"] = (
        "Направление сравнивается при одинаковом λ и standardization=false. "
        "Оптимизаторы разные: полный батч SGD с ранней остановкой против L-BFGS Spark. "
        "Пересечение знаков на слабых нелинейных признаках может расходиться."
    )
    append_measurements(
        RAW_MEASUREMENTS,
        [
            _measurement(
                resources_info,
                model="spark_lr",
                phase="coefficient_control_fit",
                config_id=f"spark_lr_matched_l2{matched_l2:g}",
                repeat=0,
                seconds=matched_seconds,
                l2=matched_l2,
                split="train",
                n_rows=n_train,
                partitions=partitions,
                notes="not_included_in_tuning_cost",
            )
        ],
    )
    selected["model_path"] = model_path
    return runs, selected, comparison, model_path


def _compare_coefficients(sgd_w, sgd_b, spark_w, spark_b, feature_names: list[str]) -> dict:
    sgd_w = np.asarray(sgd_w, dtype=np.float64)
    spark_w = np.asarray(spark_w, dtype=np.float64)
    sign_sgd = np.sign(sgd_w)
    sign_spark = np.sign(spark_w)
    near_zero = (np.abs(sgd_w) < 1e-6) & (np.abs(spark_w) < 1e-6)
    agree = (sign_sgd == sign_spark) | near_zero
    denom = float(np.linalg.norm(sgd_w) * np.linalg.norm(spark_w))
    cosine = float(np.dot(sgd_w, spark_w) / denom) if denom > 0.0 else None
    rows = []
    for index, name in enumerate(feature_names):
        rows.append(
            {
                "feature": name,
                "sgd_w": float(sgd_w[index]),
                "spark_w": float(spark_w[index]),
                "sign_agrees": bool(agree[index]),
            }
        )
    return {
        "features": rows,
        "sgd_b": float(sgd_b),
        "spark_b": float(spark_b),
        "sign_agreement_count": int(np.sum(agree)),
        "dimension": int(sgd_w.shape[0]),
        "cosine_weights": cosine,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Свой SGD и контрольный Spark LogisticRegression")
    parser.add_argument("--data-config", default=str(CONFIGS / "data.json"))
    parser.add_argument("--resource-config", default=str(CONFIGS / "resources.json"))
    parser.add_argument("--logreg-config", default=str(CONFIGS / "logreg.json"))
    parser.add_argument("--evaluation-config", default=str(CONFIGS / "evaluation.json"))
    args = parser.parse_args()
    run(
        read_json(args.data_config),
        read_json(args.resource_config),
        read_json(args.logreg_config),
        read_json(args.evaluation_config),
    )


if __name__ == "__main__":
    main()
