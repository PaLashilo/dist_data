"""Финальная оценка трёх уже выбранных моделей на одной тестовой части.

Подбор к этому моменту закончен. Порог классификации берётся из конфига и здесь не перебирается.
Влияние порога считается отдельно, только на проверочной части, и в выбор модели не подаётся.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import time
from datetime import datetime, timezone

import numpy as np
from pyspark.ml.classification import LogisticRegressionModel, RandomForestClassificationModel
from pyspark.ml.feature import VectorAssembler

from src.data import FEATURE_NAMES, load_split
from src.distributed_logreg import probability_score, with_linear_score
from src.metrics import Candidate, choose_final_model, classification_metrics, median, precision_recall
from src.paths import CONFIGS, RESULTS
from src.plots import save_bars
from src.results_io import append_measurements, read_json, write_json
from src.spark_utils import build_spark, resource_snapshot

RAW_MEASUREMENTS = RESULTS / "raw_measurements.csv"
DISPLAY_NAMES = {
    "sgd": "Свой SGD",
    "spark_lr": "Spark LogisticRegression",
    "random_forest": "RandomForestClassifier",
}


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assemble(df):
    assembler = VectorAssembler(inputCols=FEATURE_NAMES, outputCol="features", handleInvalid="error")
    return assembler.transform(df)


def _time_calls(action, repeats: int) -> list[float]:
    measured = []
    for _ in range(repeats):
        started = time.perf_counter()
        action()
        measured.append(time.perf_counter() - started)
    return measured


def _materialized_count(df) -> None:
    cached = df.cache()
    cached.count()
    cached.unpersist()


def _measurement(resources_info: dict, **kwargs) -> dict:
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "workers": resources_info.get("workers_excluding_driver"),
        "cores": resources_info.get("cores"),
        "driver_memory_mb": resources_info.get("driver_memory_mb"),
    }
    row.update(kwargs)
    return row


def _params_text(model_key: str, logreg: dict, forest: dict) -> str:
    if model_key == "sgd":
        selected = logreg["selected"]
        return (
            f"полный батч, lr={selected['learning_rate']:g}, l2={selected['l2']:g}, "
            f"остановка={selected['stop_reason']}, лучшая итерация={selected['best_iteration']}/"
            f"{selected['iterations_run']}, init=0, seed={selected['init_seed']}"
        )
    if model_key == "spark_lr":
        selected = logreg["spark_lr_selected"]
        return (
            f"regParam={selected['l2']:g}, elasticNet={selected['elastic_net_param']}, "
            f"maxIter={selected['max_iter']}, standardization={selected['standardization']}, family=binomial"
        )
    selected = forest["selected"]
    return (
        f"numTrees={selected['num_trees']}, maxDepth={selected['max_depth']}, maxBins={selected['max_bins']}, "
        f"featureSubsetStrategy={selected['feature_subset_strategy']}, subsamplingRate={selected['subsampling_rate']}, "
        f"seed={selected['seed']}, impurity={selected['impurity']}"
    )


def run(resources: dict, evaluation_config: dict) -> dict:
    logreg = read_json(RESULTS / "logreg_results.json")
    forest = read_json(RESULTS / "rf_results.json")
    profile = read_json(RESULTS / "data_profile.json")
    if logreg.get("partial") or forest.get("partial"):
        raise RuntimeError("logreg_results.json или rf_results.json всё ещё частичные. Дождитесь конца обучения.")

    spark = build_spark(resources, app_suffix="evaluate")
    try:
        partitions = int(resources["data_partitions"])
        test_raw = load_split(spark, "test").cache()
        valid_raw = load_split(spark, "valid").cache()
        n_test = int(test_raw.count())
        n_valid = int(valid_raw.count())
        test_features = _assemble(test_raw).cache()
        valid_features = _assemble(valid_raw).cache()
        test_features.count()
        valid_features.count()
        resources_info = resource_snapshot(spark, resources, {"test": partitions, "valid": partitions})
        threshold = float(evaluation_config["threshold"])
        num_bins = int(evaluation_config["auc_num_bins"])
        clip_eps = float(evaluation_config["log_loss_clip_eps"])
        repeats = int(evaluation_config["timing_repeats"])

        weights = np.load(RESULTS / "models" / "sgd_best.npz")
        sgd_w = weights["w"]
        sgd_b = float(weights["b"][0])
        spark_model = LogisticRegressionModel.load(logreg["spark_lr_model_path"])
        forest_model = RandomForestClassificationModel.load(forest["model_path"])

        def sgd_scores(frame):
            return with_linear_score(frame, sgd_w, sgd_b, FEATURE_NAMES).select("label", "score")

        def spark_scores(frame):
            return probability_score(spark_model.transform(frame)).select("label", "score")

        def forest_scores(frame):
            return probability_score(forest_model.transform(frame)).select("label", "score")

        scorers = {"sgd": sgd_scores, "spark_lr": spark_scores, "random_forest": forest_scores}
        predict_frames = {"sgd": test_raw, "spark_lr": test_features, "random_forest": test_features}
        valid_frames = {"sgd": valid_raw, "spark_lr": valid_features, "random_forest": valid_features}

        # Сначала тестовые метрики при единственном зафиксированном пороге.
        # Серия порогов ниже считается на valid и этот блок не читает.
        test_metrics = {}
        predict_raw = {}
        rows = []
        for key in ("sgd", "spark_lr", "random_forest"):
            scored = scorers[key](predict_frames[key])
            eval_started = time.perf_counter()
            metrics = classification_metrics(scored, threshold, num_bins, clip_eps)
            eval_seconds = time.perf_counter() - eval_started
            raw_times = _time_calls(lambda frame=predict_frames[key], score_fn=scorers[key]: _materialized_count(score_fn(frame)), repeats)
            test_metrics[key] = metrics
            predict_raw[key] = raw_times
            for repeat, seconds in enumerate(raw_times, start=1):
                rows.append(
                    _measurement(
                        resources_info,
                        model=key,
                        phase="timed_predict",
                        config_id=_config_id(key, logreg, forest),
                        repeat=repeat,
                        seconds=seconds,
                        split="test",
                        n_rows=n_test,
                        partitions=partitions,
                        threshold=threshold,
                        notes="transform_cache_count_after_input_cache",
                    )
                )
            rows.append(
                _measurement(
                    resources_info,
                    model=key,
                    phase="test_eval",
                    config_id=_config_id(key, logreg, forest),
                    repeat=0,
                    seconds=eval_seconds,
                    pr_auc=metrics["pr_auc"],
                    roc_auc=metrics["roc_auc"],
                    log_loss=metrics["log_loss"],
                    precision=metrics["precision"],
                    recall=metrics["recall"],
                    threshold=threshold,
                    split="test",
                    n_rows=n_test,
                    partitions=partitions,
                )
            )
            print(
                f"test {key}: PR-AUC={metrics['pr_auc']:.4f} ROC-AUC={metrics['roc_auc']:.4f} "
                f"log_loss={metrics['log_loss']:.4f} P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
                f"predict_median={median(raw_times):.2f}s"
            )

        sweep = []
        for key in ("sgd", "spark_lr", "random_forest"):
            scored_valid = scorers[key](valid_frames[key]).cache()
            scored_valid.count()
            for value in evaluation_config["threshold_sweep_validation"]:
                point = precision_recall(scored_valid, float(value))
                point["model"] = key
                point["split"] = "valid"
                sweep.append(point)
            scored_valid.unpersist()
        _write_sweep(sweep, RESULTS / "threshold_sweep_validation.csv")

        train_medians = {
            "sgd": float(logreg["train_seconds_median"]),
            "spark_lr": float(logreg["spark_lr_selected"]["train_seconds_median"]),
            "random_forest": float(forest["train_seconds_median"]),
        }
        predict_medians = {key: median(values) for key, values in predict_raw.items()}
        tuning = {
            "sgd": float(logreg["tuning_seconds"]),
            "spark_lr": float(logreg["spark_lr_tuning_seconds"]),
            "random_forest": float(forest["tuning_seconds"]),
        }
        train_raw = {
            "sgd": list(logreg["timed_refit_seconds"]),
            "spark_lr": list(logreg["spark_lr_selected"]["timed_refit_seconds"]),
            "random_forest": list(forest["timed_refit_seconds"]),
        }
        candidates = [
            Candidate(key, test_metrics[key]["pr_auc"], train_medians[key], predict_medians[key])
            for key in ("sgd", "spark_lr", "random_forest")
        ]
        constraint = evaluation_config["constraint"]
        choice = choose_final_model(
            candidates,
            max_train_seconds=float(constraint["max_train_seconds"]),
            max_predict_seconds=float(constraint["max_predict_seconds"]),
            tie_epsilon=float(constraint["pr_auc_tie_epsilon"]),
            infeasible_train_factor=float(constraint["infeasible_train_factor"]),
        )
        choice["description"] = constraint["description"]
        choice["name"] = constraint["name"]

        comparison = []
        for key in ("sgd", "spark_lr", "random_forest"):
            metrics = test_metrics[key]
            comparison.append(
                {
                    "model": key,
                    "display_name": DISPLAY_NAMES[key],
                    "parameters": _params_text(key, logreg, forest),
                    "pr_auc": metrics["pr_auc"],
                    "roc_auc": metrics["roc_auc"],
                    "log_loss": metrics["log_loss"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "threshold": threshold,
                    "train_seconds_raw": train_raw[key],
                    "train_seconds_median": train_medians[key],
                    "predict_seconds_raw": predict_raw[key],
                    "predict_seconds_median": predict_medians[key],
                    "tuning_seconds": tuning[key],
                    "timing_repeats": repeats,
                }
            )
        _write_comparison(comparison, RESULTS / "comparison_table.csv")
        save_bars(
            [row["display_name"] for row in comparison],
            [row["pr_auc"] for row in comparison],
            RESULTS / "comparison_pr_auc.png",
            "Тестовый PR-AUC трёх финалистов",
            "PR-AUC",
        )
        append_measurements(RAW_MEASUREMENTS, rows)

        payload = {
            "data_profile_file": "results/data_profile.json",
            "data_profile": profile,
            "configs_sha256": {
                "data": _sha256(CONFIGS / "data.json"),
                "resources": _sha256(CONFIGS / "resources.json"),
                "logreg": _sha256(CONFIGS / "logreg.json"),
                "random_forest": _sha256(CONFIGS / "random_forest.json"),
                "evaluation": _sha256(CONFIGS / "evaluation.json"),
            },
            "evaluation_config": evaluation_config,
            "resources": resources_info,
            "test_split": profile["split"]["test"],
            "test_rows": n_test,
            "valid_rows": n_valid,
            "threshold_locked": threshold,
            "auc_num_bins": num_bins,
            "logreg": {
                "selected_config_id": logreg["selected_config_id"],
                "selected": logreg["selected"],
                "runs": logreg["runs"],
                "grid": logreg["grid"],
                "formula": logreg["formula"],
                "tuning_seconds": logreg["tuning_seconds"],
                "train_seconds_median": logreg["train_seconds_median"],
                "timed_refit_seconds": logreg["timed_refit_seconds"],
                "learning_curve_pr_auc": logreg["learning_curve_pr_auc"],
                "nan_diagnostics": logreg["nan_diagnostics"],
                "selected_fit_stages": logreg.get("selected_fit_stages"),
                "spark_lr_runs": logreg["spark_lr_runs"],
                "spark_lr_selected": logreg["spark_lr_selected"],
                "spark_lr_tuning_seconds": logreg["spark_lr_tuning_seconds"],
                "coefficient_comparison": logreg["coefficient_comparison"],
            },
            "random_forest": {
                "budget_note": forest.get("budget_note"),
                "primary_metric": forest["primary_metric"],
                "declared_grid_size": len(forest["declared_grid"]),
                "runs": forest["runs"],
                "selected_config_id": forest["selected_config_id"],
                "selected": forest["selected"],
                "selected_structure": forest["selected_structure"],
                "tuning_seconds": forest["tuning_seconds"],
                "train_seconds_median": forest["train_seconds_median"],
                "timed_refit_seconds": forest["timed_refit_seconds"],
                "selected_fit_stages": forest.get("selected_fit_stages"),
                "test_split_touched_during_training": forest.get("test_split_touched"),
            },
            "test_metrics": test_metrics,
            "comparison": comparison,
            "threshold_sweep_validation": sweep,
            "final_choice": choice,
        }
        write_json(RESULTS / "metrics.json", payload)
        print(f"Выбор: {choice['model']} по правилу {choice['rule']}")
        return payload
    finally:
        spark.stop()


def _config_id(key: str, logreg: dict, forest: dict) -> str:
    if key == "sgd":
        return logreg["selected_config_id"]
    if key == "spark_lr":
        return logreg["spark_lr_selected_config_id"]
    if key == "random_forest":
        return forest["selected_config_id"]
    raise KeyError(key)


def _write_sweep(rows: list[dict], path) -> None:
    fields = ["model", "split", "threshold", "precision", "recall", "tp", "fp", "fn"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _write_comparison(rows: list[dict], path) -> None:
    fields = [
        "model",
        "display_name",
        "parameters",
        "pr_auc",
        "roc_auc",
        "log_loss",
        "precision",
        "recall",
        "threshold",
        "train_seconds_raw",
        "train_seconds_median",
        "predict_seconds_raw",
        "predict_seconds_median",
        "tuning_seconds",
        "timing_repeats",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            exported = dict(row)
            exported["train_seconds_raw"] = " ".join(str(value) for value in row["train_seconds_raw"])
            exported["predict_seconds_raw"] = " ".join(str(value) for value in row["predict_seconds_raw"])
            writer.writerow({field: exported.get(field) for field in fields})


def main() -> None:
    parser = argparse.ArgumentParser(description="Общая тестовая оценка и выбор модели")
    parser.add_argument("--resource-config", default=str(CONFIGS / "resources.json"))
    parser.add_argument("--evaluation-config", default=str(CONFIGS / "evaluation.json"))
    args = parser.parse_args()
    run(read_json(args.resource_config), read_json(args.evaluation_config))


if __name__ == "__main__":
    main()
