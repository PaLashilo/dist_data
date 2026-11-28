"""Полный прогон: локоть, инициализации, сравнение с MLlib.

Команда из каталога homework_05:

    python -m src.experiments

Крупный набор собирается в памяти и на исполнителях. В репозиторий он не пишется.
`--smoke` делает один короткий прогон на полном N, чтобы проверить скорость,
и не перезаписывает итоговые таблицы.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from pyspark import StorageLevel
from pyspark.ml.clustering import KMeans as SparkKMeans

from src.data_prep import (
    RESULTS_DIR,
    generate_raw,
    load_data_config,
    prepare_matrix,
    write_control_set,
    write_profile,
)
from src.kmeans import (
    EmptyClusterPolicy,
    InitMethod,
    KMeansConfig,
    cache_feature_matrices,
    describe_stop,
    fit,
    reject_non_finite,
    squared_distances,
)
from src.memory_probe import PeakMemory
from src.metrics import silhouette_mean
from src.spark_utils import create_spark, matrix_to_frame

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_PATH = ROOT / "configs" / "experiment.yaml"
FIGURES = RESULTS_DIR / "figures"

RAW_FIELDS = [
    "implementation",
    "purpose",
    "repeat_index",
    "is_warmup",
    "seed",
    "init",
    "k",
    "n",
    "d",
    "partitions",
    "max_iter",
    "tol",
    "iterations",
    "stop_reason",
    "wcss",
    "mllib_training_cost",
    "silhouette",
    "prep_seconds",
    "matrix_cache_seconds",
    "train_seconds",
    "assign_seconds",
    "peak_memory_mb",
]


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_experiment() -> dict:
    with EXPERIMENT_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def append_raw(path: Path, row: dict) -> None:
    new_file = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in RAW_FIELDS})


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def dump_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(json_ready(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def make_config(experiment: dict, *, k: int, seed: int, init: str, max_iter: int | None = None) -> KMeansConfig:
    return KMeansConfig(
        k=k,
        seed=seed,
        max_iter=int(experiment["max_iter"] if max_iter is None else max_iter),
        tol=float(experiment["tol"]),
        wcss_increase_tol=float(experiment["wcss_increase_tol"]),
        init=InitMethod(init),
        empty_cluster_policy=EmptyClusterPolicy(experiment["empty_cluster_policy"]),
        num_partitions=int(experiment["num_partitions"]),
        verbose=True,
    )


def labels_of(sample: np.ndarray, centers: list[list[float]]) -> np.ndarray:
    return np.argmin(squared_distances(sample, np.asarray(centers, dtype=np.float64)), axis=1)


def silhouette_of(sample: np.ndarray, centers: list[list[float]]) -> float:
    if len(centers) < 2:
        return float("nan")
    return silhouette_mean(sample, labels_of(sample, centers))


def _silhouette_key(row: dict) -> float:
    value = row.get("silhouette")
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return -1e9
    return float(value)


def choose_k(rows: list[dict], threshold: float) -> dict:
    """Локоть: последнее заметное падение WCSS, при нескольких — больший силуэт."""

    ordered = sorted(rows, key=lambda row: row["k"])
    ordered[0]["relative_drop_from_previous"] = ""
    for index in range(1, len(ordered)):
        previous = float(ordered[index - 1]["final_wcss"])
        current = float(ordered[index]["final_wcss"])
        drop = (previous - current) / previous if previous else 0.0
        ordered[index]["relative_drop_from_previous"] = drop
    candidates = []
    for index in range(1, len(ordered)):
        drop = float(ordered[index]["relative_drop_from_previous"])
        if index + 1 < len(ordered):
            next_drop = float(ordered[index + 1]["relative_drop_from_previous"])
        else:
            next_drop = 0.0
        if drop >= threshold and next_drop < threshold:
            candidates.append(ordered[index])
    if candidates:
        # Силуэт не выбирает k: им сравнивают уже найденный локоть с соседом.
        chosen = max(candidates, key=lambda row: float(row["relative_drop_from_previous"]))
        reason = (
            f"k, после которого следующее падение WCSS меньше {threshold:.0%}, "
            f"а само падение к этому k не меньше порога; "
            "если таких точек несколько, берётся самая резкая"
        )
    else:
        best_index = 0
        best_curve = -math.inf
        for index in range(1, len(ordered) - 1):
            curve = (
                float(ordered[index - 1]["final_wcss"])
                - 2.0 * float(ordered[index]["final_wcss"])
                + float(ordered[index + 1]["final_wcss"])
            )
            if curve > best_curve:
                best_curve = curve
                best_index = index
        chosen = ordered[best_index]
        reason = "порог локтя не сработал, взят максимум дискретной кривизны WCSS"
    position = [row["k"] for row in ordered].index(chosen["k"])
    neighbors = [
        ordered[index]
        for index in (position - 1, position + 1)
        if 0 <= index < len(ordered)
    ]
    neighbor = max(neighbors, key=_silhouette_key)
    return {
        "chosen_k": int(chosen["k"]),
        "neighbor_k": int(neighbor["k"]),
        "reason": reason,
        "chosen_silhouette": chosen["silhouette"],
        "neighbor_silhouette": neighbor["silhouette"],
        "rows": ordered,
    }


def fit_spark_ml(frame, experiment: dict, *, k: int, seed: int, max_iter: int | None = None):
    estimator = SparkKMeans(
        k=k,
        seed=int(seed),
        maxIter=int(experiment["max_iter"] if max_iter is None else max_iter),
        tol=float(experiment["tol"]),
        initMode="k-means||",
        initSteps=2,
        featuresCol="features",
        predictionCol="prediction",
        distanceMeasure="euclidean",
    )
    return estimator.fit(frame)


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else float("nan")


def plot_elbow(rows: list[dict], chosen_k: int, path: Path) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    figure, axis = plt.subplots(figsize=(7, 4.5))
    ks = [row["k"] for row in rows]
    wcss = [row["final_wcss"] for row in rows]
    axis.plot(ks, wcss, marker="o")
    axis.axvline(chosen_k, linestyle="--", color="0.4")
    axis.set_xlabel("k")
    axis.set_ylabel("WCSS финальных центров")
    axis.set_title("Локоть WCSS\nисточник: results/elbow.csv")
    axis.set_xticks(ks)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_init(rows: list[dict], path: Path) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for method in ("random", "k-means++"):
        subset = [row for row in rows if row["init"] == method]
        axis.plot(
            [row["seed"] for row in subset],
            [row["final_wcss"] for row in subset],
            marker="o",
            label=method,
        )
    axis.set_xlabel("seed")
    axis.set_ylabel("WCSS")
    seeds = sorted({int(row["seed"]) for row in rows})
    axis.set_xticks(seeds)
    axis.set_title("Инициализация: WCSS по пяти seed\nисточник: results/init_comparison.csv")
    axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_silhouette(rows: list[dict], path: Path) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    figure, axis = plt.subplots(figsize=(7, 4.5))
    ks = [row["k"] for row in rows]
    scores = [row["silhouette"] for row in rows]
    axis.bar([str(k) for k in ks], scores)
    axis.set_xlabel("k")
    axis.set_ylabel("средний силуэт")
    axis.set_title("Силуэт на одной фиксированной выборке\nисточник: results/elbow.csv")
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def machine_resources(experiment: dict) -> dict:
    mem_total_kb = 0
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemTotal:"):
            mem_total_kb = int(line.split()[1])
    java = subprocess.check_output(["java", "-version"], stderr=subprocess.STDOUT, text=True).splitlines()[0]
    import pyspark

    return {
        "master": experiment["master"],
        "cpu_count": os.cpu_count(),
        "mem_total_mb": mem_total_kb / 1024,
        "driver_memory": experiment["driver_memory"],
        "executor_memory": experiment["executor_memory"],
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "numpy": np.__version__,
        "pyspark": pyspark.__version__,
        "java": java,
        "note": (
            "local[*] делит эти ядра между драйвером и локальными исполнителями. "
            "Обе реализации получают один DataFrame, одно k, один seed, "
            "одни maxIter, tol, число разделов и один и тот же процесс JVM."
        ),
    }


def run(smoke: bool) -> None:
    experiment = load_experiment()
    data_config = load_data_config()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    log("контрольный набор")
    write_control_set(data_config)
    prep_started = time.perf_counter()
    log(f"генерация рабочего набора N={data_config.n_objects}")
    raw = generate_raw(data_config.n_objects, data_config)
    prepared = prepare_matrix(
        raw,
        data_config,
        n_partitions=int(experiment["num_partitions"]),
        nn_sample_size=int(experiment["nn_sample_size"]),
        nn_kth=int(experiment["nn_kth"]),
        nn_seed=int(experiment["nn_seed"]),
    )
    del raw
    ids = np.array(prepared.cleaned.ids, copy=True)
    component = np.array(prepared.cleaned.component, copy=True)
    is_noise = np.array(prepared.cleaned.is_noise, copy=True)
    scaler_mean = np.array(prepared.cleaned.scaler_mean, copy=True)
    scaler_std = np.array(prepared.cleaned.scaler_std, copy=True)
    profile = prepared.profile
    feature_names = list(prepared.config.feature_names)
    mode_names = [mode.name for mode in prepared.config.modes]
    scaled = prepared.cleaned.scaled
    spark = create_spark(
        app_name="homework05-kmeans",
        master=str(experiment["master"]),
        driver_memory=str(experiment["driver_memory"]),
        executor_memory=str(experiment["executor_memory"]),
        shuffle_partitions=int(experiment["num_partitions"]),
        show_progress=not smoke,
    )
    try:
        frame = matrix_to_frame(spark, ids, scaled)
        del scaled
        del prepared
        gc.collect()
        frame = frame.repartition(int(experiment["num_partitions"]), "id").persist(StorageLevel.MEMORY_AND_DISK)
        n_rows = int(frame.count())
        reject_non_finite(frame)
        prep_seconds = time.perf_counter() - prep_started
        profile["n_rows"] = n_rows
        profile["n_partitions"] = int(frame.rdd.getNumPartitions())
        profile["n_partitions_source"] = "spark_repartition_by_id"
        profile["n_rows_spark"] = n_rows
        write_profile(profile)
        log(
            f"подготовка {prep_seconds:.1f} с, n={n_rows}, "
            f"разделы={profile['n_partitions']}, "
            f"сбои={profile['generator']['noise_fraction_realized']:.4f}"
        )
        cache_started = time.perf_counter()
        matrices = cache_feature_matrices(frame)
        matrix_cache_seconds = time.perf_counter() - cache_started
        if matrices.n != n_rows:
            raise RuntimeError("кэш матриц потерял строки")
        log(f"кэш матриц разделов {matrix_cache_seconds:.1f} с, d={matrices.d}")
        sample = matrices.sample_matrix(
            int(experiment["silhouette_sample_size"]),
            int(experiment["silhouette_seed"]),
        )
        np.savetxt(
            RESULTS_DIR / "silhouette_sample.csv",
            sample,
            delimiter=",",
            header=",".join(feature_names),
            comments="",
        )
        if smoke:
            config = make_config(experiment, k=4, seed=int(experiment["timing_seed"]), init="k-means++", max_iter=2)
            own_started = time.perf_counter()
            own = fit(frame, config, matrices=matrices, n=n_rows, validate=False, repartition=False)
            own_seconds = time.perf_counter() - own_started
            ml_started = time.perf_counter()
            model = fit_spark_ml(frame, experiment, k=4, seed=int(experiment["timing_seed"]), max_iter=2)
            ml_seconds = time.perf_counter() - ml_started
            log(
                f"smoke own {own_seconds:.2f} с, итераций {own.iterations}, "
                f"WCSS {own.final_wcss:.2f}; mllib {ml_seconds:.2f} с, "
                f"итераций {model.summary.numIter}, cost {model.summary.trainingCost:.2f}"
            )
            return

        raw_path = RESULTS_DIR / "raw_measurements.csv"
        if raw_path.exists():
            raw_path.unlink()
        resources = machine_resources(experiment)
        dump_json(RESULTS_DIR / "resources.json", resources)

        elbow_rows = []
        for k in experiment["elbow_ks"]:
            log(f"локоть k={k}")
            config = make_config(
                experiment,
                k=int(k),
                seed=int(experiment["elbow_seed"]),
                init=str(experiment["elbow_init"]),
            )
            with PeakMemory() as peak:
                started_fit = time.perf_counter()
                result = fit(frame, config, matrices=matrices, n=n_rows, validate=False, repartition=False)
                elapsed = time.perf_counter() - started_fit
            score = silhouette_of(sample, result.centers)
            elbow_rows.append(
                {
                    "k": int(k),
                    "final_wcss": result.final_wcss,
                    "last_history_wcss": result.history[-1]["WCSS"],
                    "iterations": result.iterations,
                    "elapsed_seconds": elapsed,
                    "stop_reason": result.stop_reason.value,
                    "center_shift": result.history[-1]["center_shift"],
                    "silhouette": score,
                    "peak_memory_mb": peak.peak_mb,
                    "seed": int(experiment["elbow_seed"]),
                    "init": str(experiment["elbow_init"]),
                }
            )
            log(f"  WCSS={result.final_wcss:.2f} силуэт={score:.4f} итераций={result.iterations}")
        decision = choose_k(elbow_rows, float(experiment["elbow_drop_threshold"]))
        elbow_rows = decision["rows"]
        locked = experiment.get("k")
        chosen_k = int(locked) if locked is not None else int(decision["chosen_k"])
        log(
            f"выбор k: авто={decision['chosen_k']}, сосед={decision['neighbor_k']}, "
            f"в прогоне k={chosen_k}. {decision['reason']}"
        )
        write_csv(
            RESULTS_DIR / "elbow.csv",
            elbow_rows,
            [
                "k",
                "final_wcss",
                "last_history_wcss",
                "iterations",
                "elapsed_seconds",
                "stop_reason",
                "center_shift",
                "silhouette",
                "relative_drop_from_previous",
                "seed",
                "init",
                "peak_memory_mb",
            ],
        )

        init_rows = []
        for method in experiment["init_methods"]:
            for seed in experiment["init_seeds"]:
                log(f"инициализация {method} seed={seed}")
                config = make_config(experiment, k=chosen_k, seed=int(seed), init=str(method))
                with PeakMemory() as peak:
                    started_fit = time.perf_counter()
                    result = fit(frame, config, matrices=matrices, n=n_rows, validate=False, repartition=False)
                    elapsed = time.perf_counter() - started_fit
                score = silhouette_of(sample, result.centers)
                row = {
                    "init": str(method),
                    "seed": int(seed),
                    "final_wcss": result.final_wcss,
                    "iterations": result.iterations,
                    "elapsed_seconds": elapsed,
                    "stop_reason": result.stop_reason.value,
                    "silhouette": score,
                    "peak_memory_mb": peak.peak_mb,
                    "k": chosen_k,
                }
                init_rows.append(row)
                if method == "k-means++":
                    append_raw(
                        raw_path,
                        {
                            "implementation": "pyspark_without_mllib",
                            "purpose": "quality_seed",
                            "repeat_index": "",
                            "is_warmup": False,
                            "seed": int(seed),
                            "init": "k-means++",
                            "k": chosen_k,
                            "n": n_rows,
                            "d": matrices.d,
                            "partitions": int(experiment["num_partitions"]),
                            "max_iter": int(experiment["max_iter"]),
                            "tol": float(experiment["tol"]),
                            "iterations": result.iterations,
                            "stop_reason": result.stop_reason.value,
                            "wcss": result.final_wcss,
                            "mllib_training_cost": "",
                            "silhouette": score,
                            "prep_seconds": prep_seconds,
                            "matrix_cache_seconds": matrix_cache_seconds,
                            "train_seconds": elapsed,
                            "assign_seconds": "",
                            "peak_memory_mb": peak.peak_mb,
                        },
                    )
                log(f"  WCSS={result.final_wcss:.2f} итераций={result.iterations} {elapsed:.1f} с")
        write_csv(
            RESULTS_DIR / "init_comparison.csv",
            init_rows,
            [
                "init",
                "seed",
                "k",
                "final_wcss",
                "iterations",
                "elapsed_seconds",
                "stop_reason",
                "silhouette",
                "peak_memory_mb",
            ],
        )

        for seed in experiment["quality_seeds"]:
            log(f"MLlib качество seed={seed}")
            with PeakMemory() as peak:
                started_fit = time.perf_counter()
                model = fit_spark_ml(frame, experiment, k=chosen_k, seed=int(seed))
                train_seconds = time.perf_counter() - started_fit
                assign_started = time.perf_counter()
                assigned = int(model.transform(frame).select("id", "prediction").count())
                assign_seconds = time.perf_counter() - assign_started
            if assigned != n_rows:
                raise RuntimeError("MLlib назначил не все объекты")
            centers = [[float(value) for value in center] for center in model.clusterCenters()]
            wcss, _counts = matrices.cost(centers)
            score = silhouette_of(sample, centers)
            append_raw(
                raw_path,
                {
                    "implementation": "spark_mllib",
                    "purpose": "quality_seed",
                    "repeat_index": "",
                    "is_warmup": False,
                    "seed": int(seed),
                    "init": "k-means||",
                    "k": chosen_k,
                    "n": n_rows,
                    "d": matrices.d,
                    "partitions": int(experiment["num_partitions"]),
                    "max_iter": int(experiment["max_iter"]),
                    "tol": float(experiment["tol"]),
                    "iterations": int(model.summary.numIter),
                    "stop_reason": "",
                    "wcss": wcss,
                    "mllib_training_cost": float(model.summary.trainingCost),
                    "silhouette": score,
                    "prep_seconds": prep_seconds,
                    "matrix_cache_seconds": matrix_cache_seconds,
                    "train_seconds": train_seconds,
                    "assign_seconds": assign_seconds,
                    "peak_memory_mb": peak.peak_mb,
                },
            )
            log(f"  WCSS={wcss:.2f} trainingCost={float(model.summary.trainingCost):.2f} {train_seconds:.1f} с")

        official = None
        official_centers: list[list[float]] | None = None
        repeats = int(experiment["warmup_repeats"]) + int(experiment["measured_repeats"])
        for implementation in ("pyspark_without_mllib", "spark_mllib"):
            for index in range(repeats):
                is_warmup = index < int(experiment["warmup_repeats"])
                repeat_index = index
                log(f"замер {implementation} повтор={index} прогрев={is_warmup}")
                with PeakMemory() as peak:
                    if implementation == "pyspark_without_mllib":
                        config = make_config(
                            experiment,
                            k=chosen_k,
                            seed=int(experiment["timing_seed"]),
                            init=str(experiment["init"]),
                        )
                        started_fit = time.perf_counter()
                        result = fit(
                            frame,
                            config,
                            matrices=matrices,
                            n=n_rows,
                            validate=False,
                            repartition=False,
                        )
                        train_seconds = time.perf_counter() - started_fit
                        assign_started = time.perf_counter()
                        predicted = matrices.assign(spark, result.centers).persist(StorageLevel.MEMORY_AND_DISK)
                        assigned = int(predicted.count())
                        assign_seconds = time.perf_counter() - assign_started
                        centers = result.centers
                        iterations = result.iterations
                        stop_reason = result.stop_reason.value
                        wcss = result.final_wcss
                        library_cost = ""
                        init_name = str(experiment["init"])
                        if official is None and not is_warmup:
                            official = result
                            official_centers = centers
                            predicted.write.mode("overwrite").parquet(
                                str(RESULTS_DIR / "predictions.parquet")
                            )
                        predicted.unpersist()
                    else:
                        started_fit = time.perf_counter()
                        model = fit_spark_ml(
                            frame,
                            experiment,
                            k=chosen_k,
                            seed=int(experiment["timing_seed"]),
                        )
                        train_seconds = time.perf_counter() - started_fit
                        assign_started = time.perf_counter()
                        assigned = int(model.transform(frame).select("id", "prediction").count())
                        assign_seconds = time.perf_counter() - assign_started
                        centers = [[float(value) for value in center] for center in model.clusterCenters()]
                        iterations = int(model.summary.numIter)
                        stop_reason = ""
                        wcss, _counts = matrices.cost(centers)
                        library_cost = float(model.summary.trainingCost)
                        init_name = "k-means||"
                if assigned != n_rows:
                    raise RuntimeError("назначение потеряло объекты")
                score = silhouette_of(sample, centers)
                append_raw(
                    raw_path,
                    {
                        "implementation": implementation,
                        "purpose": "timing",
                        "repeat_index": repeat_index,
                        "is_warmup": is_warmup,
                        "seed": int(experiment["timing_seed"]),
                        "init": init_name,
                        "k": chosen_k,
                        "n": n_rows,
                        "d": matrices.d,
                        "partitions": int(experiment["num_partitions"]),
                        "max_iter": int(experiment["max_iter"]),
                        "tol": float(experiment["tol"]),
                        "iterations": iterations,
                        "stop_reason": stop_reason,
                        "wcss": wcss,
                        "mllib_training_cost": library_cost,
                        "silhouette": score,
                        "prep_seconds": prep_seconds,
                        "matrix_cache_seconds": matrix_cache_seconds,
                        "train_seconds": train_seconds,
                        "assign_seconds": assign_seconds,
                        "peak_memory_mb": peak.peak_mb,
                    },
                )
                log(f"  обучение {train_seconds:.1f} с, назначение {assign_seconds:.1f} с, WCSS {wcss:.2f}")

        if official is None or official_centers is None:
            raise RuntimeError("нет замерного прогона своей реализации")
        write_history(RESULTS_DIR / "history.csv", official.history)
        write_diagnostics(RESULTS_DIR / "iteration_diagnostics.csv", official.diagnostics)
        original = (np.asarray(official_centers) * scaler_std) + scaler_mean
        centers_payload = {
            "author": "Пелагея Пашинская",
            "k": chosen_k,
            "seed": int(experiment["timing_seed"]),
            "init": str(experiment["init"]),
            "max_iter": int(experiment["max_iter"]),
            "tol": float(experiment["tol"]),
            "wcss_increase_tol": float(experiment["wcss_increase_tol"]),
            "empty_cluster_policy": "keep",
            "stop_reason": official.stop_reason.value,
            "stop_reason_text": describe_stop(official.stop_reason),
            "n": official.n,
            "d": official.d,
            "n_partitions": int(experiment["num_partitions"]),
            "iterations": official.iterations,
            "wcss_definition": official.wcss_definition,
            "final_wcss": official.final_wcss,
            "final_counts": official.final_counts,
            "empty_clusters": official.empty_clusters,
            "feature_names": feature_names,
            "initial_centers_scaled": official.initial_centers,
            "centers_scaled": official_centers,
            "centers_original_units": original.tolist(),
            "scaler_mean": scaler_mean.tolist(),
            "scaler_std": scaler_std.tolist(),
        }
        dump_json(RESULTS_DIR / "centers.json", centers_payload)
        contingency = cluster_contingency(
            spark,
            matrices,
            official_centers,
            ids,
            component,
            is_noise,
            mode_names,
        )
        write_csv(
            RESULTS_DIR / "cluster_contingency.csv",
            contingency,
            ["cluster", "generator_mode", "is_noise", "count"],
        )
        plot_elbow(elbow_rows, chosen_k, FIGURES / "elbow.png")
        plot_init(init_rows, FIGURES / "init_comparison.png")
        plot_silhouette(elbow_rows, FIGURES / "silhouette.png")
        summary = {
            "chosen_k": chosen_k,
            "auto_choice": {
                "chosen_k": decision["chosen_k"],
                "neighbor_k": decision["neighbor_k"],
                "reason": decision["reason"],
                "chosen_silhouette": decision["chosen_silhouette"],
                "neighbor_silhouette": decision["neighbor_silhouette"],
            },
            "prep_seconds": prep_seconds,
            "matrix_cache_seconds": matrix_cache_seconds,
            "wall_seconds": time.perf_counter() - started,
            "official_final_wcss": official.final_wcss,
            "official_iterations": official.iterations,
            "official_stop": official.stop_reason.value,
            "official_counts": official.final_counts,
            "resources": resources,
            "comparison": comparison_table(raw_path, prep_seconds),
        }
        dump_json(RESULTS_DIR / "summary.json", summary)
        log(f"готово за {(time.perf_counter() - started) / 60:.1f} мин, k={chosen_k}")
    finally:
        spark.stop()


def write_history(path: Path, history: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["iteration", "WCSS", "center_shift", "elapsed_seconds"])
        for row in history:
            writer.writerow(
                [
                    int(row["iteration"]),
                    f"{float(row['WCSS']):.10f}",
                    f"{float(row['center_shift']):.10f}",
                    f"{float(row['elapsed_seconds']):.6f}",
                ]
            )


def write_diagnostics(path: Path, diagnostics: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["iteration", "count_sum", "n_empty", "counts"])
        for row in diagnostics:
            counts = " ".join(str(value) for value in row["counts"])
            writer.writerow([row["iteration"], row["count_sum"], row["n_empty"], counts])


def cluster_contingency(spark, matrices, centers, ids, component, is_noise, mode_names) -> list[dict]:
    """Метки генератора не входят в признаки. Они нужны только для интерпретации."""

    if int(ids.max()) > 5_000_000:
        raise RuntimeError("слишком большой идентификатор для таблицы сопряжённости")
    component_by_id = np.full(int(ids.max()) + 1, -1, dtype=np.int16)
    noise_by_id = np.zeros(int(ids.max()) + 1, dtype=np.int8)
    component_by_id[ids] = component.astype(np.int16)
    noise_by_id[ids] = is_noise.astype(np.int8)
    predicted = matrices.assign(spark, centers)
    component_broadcast = spark.sparkContext.broadcast(component_by_id)
    noise_broadcast = spark.sparkContext.broadcast(noise_by_id)

    def keys(row, component_broadcast=component_broadcast, noise_broadcast=noise_broadcast):
        object_id = int(row.id)
        return (
            int(row.prediction),
            int(component_broadcast.value[object_id]),
            int(noise_broadcast.value[object_id]),
        )

    counted = predicted.rdd.map(keys).countByValue()
    component_broadcast.destroy()
    noise_broadcast.destroy()
    rows = []
    if sum(counted.values()) != len(ids):
        raise RuntimeError("таблица сопряжённости собрала не все объекты")
    for (cluster, mode_index, noise_flag), count in sorted(counted.items()):
        mode_name = mode_names[mode_index] if mode_index >= 0 else "unknown"
        rows.append(
            {
                "cluster": cluster,
                "generator_mode": mode_name,
                "is_noise": int(noise_flag),
                "count": int(count),
            }
        )
    return rows


def comparison_table(raw_path: Path, prep_seconds: float) -> list[dict]:
    with raw_path.open(encoding="utf-8") as handle:
        timing = [
            row
            for row in csv.DictReader(handle)
            if row["purpose"] == "timing" and row["is_warmup"] == "False"
        ]
    grouped: dict[str, list[dict]] = {}
    for row in timing:
        grouped.setdefault(row["implementation"], []).append(row)
    summary = []
    for implementation, rows in grouped.items():
        summary.append(
            {
                "implementation": implementation,
                "n": int(rows[0]["n"]),
                "d": int(rows[0]["d"]),
                "k": int(rows[0]["k"]),
                "partitions": int(rows[0]["partitions"]),
                "iterations_mean": mean([float(row["iterations"]) for row in rows]),
                "wcss_mean": mean([float(row["wcss"]) for row in rows]),
                "silhouette_mean": mean([float(row["silhouette"]) for row in rows]),
                "train_seconds_mean": mean([float(row["train_seconds"]) for row in rows]),
                "assign_seconds_mean": mean([float(row["assign_seconds"]) for row in rows]),
                "peak_memory_mb_mean": mean([float(row["peak_memory_mb"]) for row in rows]),
                "prep_seconds": prep_seconds,
                "repeats": len(rows),
            }
        )
    write_csv(
        RESULTS_DIR / "comparison_table.csv",
        summary,
        [
            "implementation",
            "n",
            "d",
            "k",
            "partitions",
            "iterations_mean",
            "wcss_mean",
            "silhouette_mean",
            "train_seconds_mean",
            "assign_seconds_mean",
            "peak_memory_mb_mean",
            "prep_seconds",
            "repeats",
        ],
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Полный расчёт домашнего задания 5")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="один короткий прогон на полном N, без итоговых таблиц",
    )
    args = parser.parse_args()
    run(smoke=args.smoke)


if __name__ == "__main__":
    main()
