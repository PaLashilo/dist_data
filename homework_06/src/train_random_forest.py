"""Случайный лес Spark MLlib. Сетка читается из конфига и не меняется по ходу прогона.

Тестовая часть здесь не открывается: выбор конфигурации использует только проверочный PR-AUC.
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timezone

from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import DataFrame

from src.data import FEATURE_NAMES, load_split
from src.distributed_logreg import probability_score
from src.metrics import classification_metrics, median
from src.paths import CONFIGS, RESULTS
from src.plots import save_bars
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


def expand_grid(config: dict) -> list[dict]:
    rate = float(config["subsampling_rate"])
    if not (0.0 < rate <= 1.0):
        raise ValueError("subsamplingRate должен лежать в (0, 1]")
    required = ("num_trees", "max_depth", "max_bins", "feature_subset_strategy")
    for name in required:
        if len(config[name]) < 1:
            raise ValueError(f"Пустой список параметра {name}")
    if len(config["num_trees"]) < 2 or len(config["max_depth"]) < 2 or len(config["feature_subset_strategy"]) < 2:
        raise ValueError("В сетке нужны минимум два numTrees, два maxDepth и два featureSubsetStrategy")
    if len(config["max_bins"]) < 1:
        raise ValueError("maxBins не задан")
    grid = []
    for num_trees in config["num_trees"]:
        for max_depth in config["max_depth"]:
            for max_bins in config["max_bins"]:
                for strategy in config["feature_subset_strategy"]:
                    grid.append(
                        {
                            "num_trees": int(num_trees),
                            "max_depth": int(max_depth),
                            "max_bins": int(max_bins),
                            "feature_subset_strategy": str(strategy),
                            "subsampling_rate": rate,
                            "seed": int(config["seed"]),
                            "impurity": config["impurity"],
                            "min_instances_per_node": int(config["min_instances_per_node"]),
                            "min_info_gain": float(config["min_info_gain"]),
                            "cache_node_ids": bool(config["cache_node_ids"]),
                            "max_memory_in_mb": int(config["max_memory_in_mb"]),
                            "checkpoint_interval": int(config["checkpoint_interval"]),
                        }
                    )
    return grid


def config_id(item: dict) -> str:
    return (
        f"trees{item['num_trees']}_depth{item['max_depth']}_bins{item['max_bins']}"
        f"_subset{item['feature_subset_strategy']}_sub{item['subsampling_rate']:g}"
    )


def assemble(df: DataFrame) -> DataFrame:
    assembler = VectorAssembler(inputCols=FEATURE_NAMES, outputCol="features", handleInvalid="error")
    return assembler.transform(df).select("label", "features")


def fit_forest(train_features: DataFrame, item: dict):
    estimator = RandomForestClassifier(
        featuresCol="features",
        labelCol="label",
        numTrees=item["num_trees"],
        maxDepth=item["max_depth"],
        maxBins=item["max_bins"],
        featureSubsetStrategy=item["feature_subset_strategy"],
        subsamplingRate=item["subsampling_rate"],
        seed=item["seed"],
        impurity=item["impurity"],
        minInstancesPerNode=item["min_instances_per_node"],
        minInfoGain=item["min_info_gain"],
        cacheNodeIds=item["cache_node_ids"],
        maxMemoryInMB=item["max_memory_in_mb"],
        checkpointInterval=item["checkpoint_interval"],
    )
    started = time.perf_counter()
    model = estimator.fit(train_features)
    return model, time.perf_counter() - started


def forest_structure(model) -> dict:
    trees = list(model.trees)
    depths = [int(tree.depth) for tree in trees]
    nodes = [int(tree.numNodes) for tree in trees]
    importances = [float(value) for value in model.featureImportances.toArray()]
    return {
        "num_trees": len(trees),
        "max_depth_param": int(model.getOrDefault(model.getParam("maxDepth"))),
        "max_bins": int(model.getOrDefault(model.getParam("maxBins"))),
        "feature_subset_strategy": str(model.getOrDefault(model.getParam("featureSubsetStrategy"))),
        "subsampling_rate": float(model.getOrDefault(model.getParam("subsamplingRate"))),
        "seed": int(model.getOrDefault(model.getParam("seed"))),
        "impurity": str(model.getOrDefault(model.getParam("impurity"))),
        "tree_depths": depths,
        "tree_depth_min": min(depths) if depths else None,
        "tree_depth_max": max(depths) if depths else None,
        "tree_num_nodes": nodes,
        "total_num_nodes": int(model.totalNumNodes),
        "feature_importances": [
            {"feature": name, "importance": importances[index]} for index, name in enumerate(FEATURE_NAMES)
        ],
    }


def _select(runs: list[dict]) -> dict:
    successful = [run for run in runs if run.get("status") == "ok"]
    if not successful:
        raise RuntimeError("Ни одна конфигурация леса не обучилась")
    successful.sort(
        key=lambda run: (
            -run["validation"]["pr_auc"],
            run["validation"]["log_loss"],
            run["num_trees"],
            run["max_depth"],
            run["max_bins"],
            run["feature_subset_strategy"],
        )
    )
    return successful[0]


def _measurement(resources_info: dict, **kwargs) -> dict:
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "workers": resources_info.get("workers_excluding_driver"),
        "cores": resources_info.get("cores"),
        "driver_memory_mb": resources_info.get("driver_memory_mb"),
    }
    row.update(kwargs)
    return row


def _model_dir():
    path = RESULTS / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def run(resources: dict, forest_config: dict, evaluation_config: dict) -> dict:
    results_path = RESULTS / "rf_results.json"
    previous = read_json(results_path) if results_path.exists() else {}
    grid = expand_grid(forest_config)
    spark = build_spark(resources, app_suffix="rf")
    spark.sparkContext.setCheckpointDir("/tmp/spark-checkpoints-hw6")
    try:
        partitions = int(resources["data_partitions"])
        # Тест намеренно не читается.
        train_df = assemble(load_split(spark, "train")).cache()
        valid_df = assemble(load_split(spark, "valid")).cache()
        n_train = int(train_df.count())
        n_valid = int(valid_df.count())
        resources_info = resource_snapshot(spark, resources, {"train": partitions, "valid": partitions})
        resources_info["n_train"] = n_train
        resources_info["n_valid"] = n_valid
        runs = list(previous.get("runs") or [])
        done = {run["config_id"] for run in runs if run.get("status") == "ok"}
        for index, item in enumerate(grid, start=1):
            identifier = config_id(item)
            if identifier in done:
                print(f"RF {index}/{len(grid)} {identifier} уже есть, пропускаю")
                continue
            print(f"RF {index}/{len(grid)} {identifier}")
            before = stage_ids(fetch_completed_stages(spark)) if resources_info.get("ui_url") else set()
            model, fit_seconds = fit_forest(train_df, item)
            stage_summary = summarize_stages(stages_since(spark, before), limit=8) if resources_info.get("ui_url") else {}
            eval_started = time.perf_counter()
            scored = probability_score(model.transform(valid_df)).select("label", "score")
            validation = classification_metrics(
                scored,
                threshold=float(evaluation_config["threshold"]),
                num_bins=int(evaluation_config["auc_num_bins"]),
                clip_eps=float(evaluation_config["log_loss_clip_eps"]),
            )
            eval_seconds = time.perf_counter() - eval_started
            run_row = {
                "status": "ok",
                "config_id": identifier,
                **item,
                "fit_seconds": fit_seconds,
                "eval_seconds": eval_seconds,
                "validation": validation,
                "stage_summary": {
                    "stage_count": stage_summary.get("stage_count"),
                    "shuffle_read_bytes": stage_summary.get("shuffle_read_bytes"),
                    "shuffle_write_bytes": stage_summary.get("shuffle_write_bytes"),
                    "memory_bytes_spilled": stage_summary.get("memory_bytes_spilled"),
                    "disk_bytes_spilled": stage_summary.get("disk_bytes_spilled"),
                    "duration_ms_sum": stage_summary.get("duration_ms_sum"),
                    "failed_stages": stage_summary.get("failed_stages", []),
                },
            }
            runs.append(run_row)
            append_measurements(
                RAW_MEASUREMENTS,
                [
                    _measurement(
                        resources_info,
                        model="random_forest",
                        phase="search_fit",
                        config_id=identifier,
                        repeat=0,
                        seconds=fit_seconds,
                        num_trees=item["num_trees"],
                        max_depth=item["max_depth"],
                        max_bins=item["max_bins"],
                        feature_subset_strategy=item["feature_subset_strategy"],
                        subsampling_rate=item["subsampling_rate"],
                        split="train",
                        n_rows=n_train,
                        partitions=partitions,
                    ),
                    _measurement(
                        resources_info,
                        model="random_forest",
                        phase="search_eval",
                        config_id=identifier,
                        repeat=0,
                        seconds=eval_seconds,
                        num_trees=item["num_trees"],
                        max_depth=item["max_depth"],
                        max_bins=item["max_bins"],
                        feature_subset_strategy=item["feature_subset_strategy"],
                        subsampling_rate=item["subsampling_rate"],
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
            _store(results_path, grid, runs, resources_info, forest_config, None, None)
            print(
                f"  valid_pr_auc={validation['pr_auc']:.4f} log_loss={validation['log_loss']:.4f} "
                f"fit_s={fit_seconds:.1f} shuffle_write={run_row['stage_summary'].get('shuffle_write_bytes')}"
            )
            # Модель поиска не держим: иначе 16 лесов остаются в памяти JVM.
            del model

        selected = _select(runs)
        repeats = int(evaluation_config["timing_repeats"])
        timing_path = RESULTS / "rf_timing.json"
        timed = list(previous.get("timed_refit_seconds") or [])
        structure = previous.get("selected_structure")
        stage_detail = previous.get("selected_fit_stages")
        if not timed and timing_path.exists():
            sidecar = read_json(timing_path)
            if sidecar.get("config_id") == selected["config_id"]:
                timed = list(sidecar.get("timed_refit_seconds") or [])
                structure = structure or sidecar.get("selected_structure")
                stage_detail = stage_detail or sidecar.get("selected_fit_stages")
        model_path = str(_model_dir() / "random_forest")
        if len(timed) < repeats or structure is None:
            before = stage_ids(fetch_completed_stages(spark)) if resources_info.get("ui_url") else set()
            first_new = len(timed) + 1
            model = None
            while len(timed) < repeats:
                repeat = len(timed) + 1
                model, seconds = fit_forest(train_df, _item_from_run(selected))
                timed.append(seconds)
                if repeat == first_new and resources_info.get("ui_url"):
                    stage_detail = summarize_stages(stages_since(spark, before), limit=20)
                    stage_detail["window"] = "first_timed_refit_of_selected_random_forest"
                if structure is None and model is not None:
                    structure = forest_structure(model)
                append_measurements(
                    RAW_MEASUREMENTS,
                    [
                        _measurement(
                            resources_info,
                            model="random_forest",
                            phase="timed_refit",
                            config_id=selected["config_id"],
                            repeat=repeat,
                            seconds=seconds,
                            num_trees=selected["num_trees"],
                            max_depth=selected["max_depth"],
                            max_bins=selected["max_bins"],
                            feature_subset_strategy=selected["feature_subset_strategy"],
                            subsampling_rate=selected["subsampling_rate"],
                            split="train",
                            n_rows=n_train,
                            partitions=partitions,
                            notes="cache_already_materialized",
                        )
                    ],
                )
                print(f"RF повтор {repeat}: {seconds:.1f} с")
                write_json(
                    timing_path,
                    {
                        "config_id": selected["config_id"],
                        "timed_refit_seconds": timed,
                        "selected_structure": structure,
                        "selected_fit_stages": stage_detail,
                    },
                )
            if model is None:
                model, _ = fit_forest(train_df, _item_from_run(selected))
            if structure is None:
                structure = forest_structure(model)
            model.write().overwrite().save(model_path)
        payload = {
            "resources": resources_info,
            "declared_grid": grid,
            "budget_note": forest_config.get("budget_note"),
            "primary_metric": forest_config["primary_metric"],
            "runs": runs,
            "selected_config_id": selected["config_id"],
            "selected": {key: value for key, value in selected.items() if key != "stage_summary"},
            "selected_stage_summary_during_search": selected.get("stage_summary"),
            "timed_refit_seconds": timed,
            "train_seconds_median": median(timed) if timed else None,
            "tuning_seconds": sum(run.get("fit_seconds", 0.0) + run.get("eval_seconds", 0.0) for run in runs),
            "selected_structure": structure,
            "selected_fit_stages": stage_detail,
            "model_path": model_path,
            "test_split_touched": False,
        }
        save_bars(
            [run["config_id"] for run in runs],
            [run["validation"]["pr_auc"] for run in runs],
            RESULTS / "rf_validation_pr_auc.png",
            "Проверочный PR-AUC сетки случайного леса",
            "PR-AUC",
        )
        _write_grid_csv(runs, RESULTS / "rf_grid.csv")
        write_json(results_path, payload)
        return payload
    finally:
        spark.stop()


def _item_from_run(run: dict) -> dict:
    keys = [
        "num_trees",
        "max_depth",
        "max_bins",
        "feature_subset_strategy",
        "subsampling_rate",
        "seed",
        "impurity",
        "min_instances_per_node",
        "min_info_gain",
        "cache_node_ids",
        "max_memory_in_mb",
        "checkpoint_interval",
    ]
    return {key: run[key] for key in keys}


def _store(path, grid, runs, resources_info, forest_config, structure, stage_detail) -> None:
    write_json(
        path,
        {
            "partial": True,
            "declared_grid": grid,
            "budget_note": forest_config.get("budget_note"),
            "resources": resources_info,
            "runs": runs,
            "selected_structure": structure,
            "selected_fit_stages": stage_detail,
        },
    )


def _write_grid_csv(runs: list[dict], path) -> None:
    fields = [
        "config_id",
        "num_trees",
        "max_depth",
        "max_bins",
        "feature_subset_strategy",
        "subsampling_rate",
        "fit_seconds",
        "eval_seconds",
        "pr_auc",
        "roc_auc",
        "log_loss",
        "precision",
        "recall",
        "shuffle_write_bytes",
        "shuffle_read_bytes",
        "disk_bytes_spilled",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            validation = run.get("validation") or {}
            stages = run.get("stage_summary") or {}
            writer.writerow(
                {
                    "config_id": run["config_id"],
                    "num_trees": run["num_trees"],
                    "max_depth": run["max_depth"],
                    "max_bins": run["max_bins"],
                    "feature_subset_strategy": run["feature_subset_strategy"],
                    "subsampling_rate": run["subsampling_rate"],
                    "fit_seconds": run.get("fit_seconds"),
                    "eval_seconds": run.get("eval_seconds"),
                    "pr_auc": validation.get("pr_auc"),
                    "roc_auc": validation.get("roc_auc"),
                    "log_loss": validation.get("log_loss"),
                    "precision": validation.get("precision"),
                    "recall": validation.get("recall"),
                    "shuffle_write_bytes": stages.get("shuffle_write_bytes"),
                    "shuffle_read_bytes": stages.get("shuffle_read_bytes"),
                    "disk_bytes_spilled": stages.get("disk_bytes_spilled"),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Подбор RandomForestClassifier по проверочной части")
    parser.add_argument("--resource-config", default=str(CONFIGS / "resources.json"))
    parser.add_argument("--forest-config", default=str(CONFIGS / "random_forest.json"))
    parser.add_argument("--evaluation-config", default=str(CONFIGS / "evaluation.json"))
    args = parser.parse_args()
    run(read_json(args.resource_config), read_json(args.forest_config), read_json(args.evaluation_config))


if __name__ == "__main__":
    main()
