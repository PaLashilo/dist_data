"""Общие метрики трёх моделей и правило итогового выбора.

PR-AUC и ROC-AUC считает один и тот же BinaryClassificationEvaluator.
Логарифмическая потеря, точность и полнота считаются агрегатами, без сборки строк на драйвер.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def spark_curve_auc(df: DataFrame, metric_name: str, num_bins: int) -> float:
    evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="score",
        metricName=metric_name,
        numBins=num_bins,
    )
    return float(evaluator.evaluate(df))


def classification_metrics(df: DataFrame, threshold: float, num_bins: int, clip_eps: float = 1e-15) -> dict:
    """df содержит столбцы label и score (вероятность класса 1). На драйвер приходит одна строка агрегатов."""
    pr_auc = spark_curve_auc(df, "areaUnderPR", num_bins)
    roc_auc = spark_curve_auc(df, "areaUnderROC", num_bins)

    probability = F.least(F.greatest(F.col("score"), F.lit(clip_eps)), F.lit(1.0 - clip_eps))
    label = F.col("label")
    log_loss_expr = -(label * F.log(probability) + (1.0 - label) * F.log(1.0 - probability))
    prediction = (F.col("score") >= F.lit(float(threshold))).cast("double")
    true_positive = prediction * label
    false_positive = prediction * (1.0 - label)
    false_negative = (1.0 - prediction) * label

    row = df.agg(
        F.sum(log_loss_expr).alias("log_loss_sum"),
        F.sum(true_positive).alias("tp"),
        F.sum(false_positive).alias("fp"),
        F.sum(false_negative).alias("fn"),
        F.count(F.lit(1)).alias("n"),
        F.avg(label).alias("positive_rate"),
    ).collect()[0]

    n = int(row["n"])
    tp = float(row["tp"])
    fp = float(row["fp"])
    fn = float(row["fn"])
    precision = tp / (tp + fp) if (tp + fp) > 0.0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0.0 else None
    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "log_loss": float(row["log_loss_sum"]) / n if n else None,
        "precision": precision,
        "recall": recall,
        "threshold": float(threshold),
        "n": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "positive_rate": float(row["positive_rate"]) if row["positive_rate"] is not None else None,
        "auc_num_bins": num_bins,
        "log_loss_clip_eps": clip_eps,
    }


def pr_auc_from_histogram(pos_counts, neg_counts) -> float:
    """Average precision по корзинам вероятности. Корзина с большим индексом — более высокий score.

    Площадь — сумма precision * Δrecall при обходе от высоких score к низким.
    На драйвер попадают только счётчики корзин, не строки.
    """
    positive = np.asarray(pos_counts, dtype=np.float64)
    negative = np.asarray(neg_counts, dtype=np.float64)
    total_positive = float(positive.sum())
    if total_positive <= 0.0:
        return float("nan")
    true_positive = 0.0
    false_positive = 0.0
    area = 0.0
    previous_recall = 0.0
    for index in range(positive.shape[0] - 1, -1, -1):
        true_positive += float(positive[index])
        false_positive += float(negative[index])
        recall = true_positive / total_positive
        predicted_positive = true_positive + false_positive
        precision = true_positive / predicted_positive if predicted_positive > 0.0 else 1.0
        area += precision * (recall - previous_recall)
        previous_recall = recall
    return float(area)


@dataclass(frozen=True)
class Candidate:
    name: str
    pr_auc: float
    train_seconds_median: float
    predict_seconds_median: float


def choose_final_model(
    candidates: list[Candidate],
    max_train_seconds: float,
    max_predict_seconds: float,
    tie_epsilon: float,
    infeasible_train_factor: float,
) -> dict:
    """Правило из configs/evaluation.json. Порог классификации в выбор модели не входит."""
    if not candidates:
        raise ValueError("Список кандидатов пуст")

    feasible = [
        candidate
        for candidate in candidates
        if candidate.train_seconds_median <= max_train_seconds and candidate.predict_seconds_median <= max_predict_seconds
    ]
    if feasible:
        pool = feasible
        rule = "feasible_set"
    else:
        fastest = min(candidate.train_seconds_median for candidate in candidates)
        limit = fastest * infeasible_train_factor
        pool = [candidate for candidate in candidates if candidate.train_seconds_median <= limit]
        rule = "relaxed_train_budget"
        if not pool:
            pool = list(candidates)
            rule = "all_infeasible_max_pr_auc"

    best_pr = max(candidate.pr_auc for candidate in pool)
    tied = [candidate for candidate in pool if best_pr - candidate.pr_auc <= tie_epsilon]
    tied.sort(key=lambda candidate: (candidate.train_seconds_median, candidate.predict_seconds_median, candidate.name))
    winner = tied[0]
    return {
        "model": winner.name,
        "rule": rule,
        "feasible": [candidate.name for candidate in feasible],
        "pool": [candidate.name for candidate in pool],
        "tied": [candidate.name for candidate in tied],
        "best_pr_auc_in_pool": best_pr,
        "max_train_seconds": max_train_seconds,
        "max_predict_seconds": max_predict_seconds,
        "tie_epsilon": tie_epsilon,
        "infeasible_train_factor": infeasible_train_factor,
    }


def precision_recall(df: DataFrame, threshold: float) -> dict:
    """Только матрица ошибок при фиксированном пороге. AUC здесь намеренно не считается."""
    label = F.col("label")
    prediction = (F.col("score") >= F.lit(float(threshold))).cast("double")
    row = df.agg(
        F.sum(prediction * label).alias("tp"),
        F.sum(prediction * (1.0 - label)).alias("fp"),
        F.sum((1.0 - prediction) * label).alias("fn"),
    ).collect()[0]
    tp = float(row["tp"])
    fp = float(row["fp"])
    fn = float(row["fn"])
    return {
        "threshold": float(threshold),
        "precision": tp / (tp + fp) if (tp + fp) > 0.0 else None,
        "recall": tp / (tp + fn) if (tp + fn) > 0.0 else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return float(ordered[mid])
    return float((ordered[mid - 1] + ordered[mid]) / 2.0)
