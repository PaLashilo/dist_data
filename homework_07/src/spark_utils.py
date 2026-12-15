"""Сессия Spark. Память драйвера задаётся до старта JVM, как в домашнем задании 6."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from pyspark.sql import SparkSession

from src.paths import ROOT


def _ensure_pythonpath() -> None:
    root = str(ROOT)
    current = os.environ.get("PYTHONPATH", "")
    parts = [part for part in current.split(os.pathsep) if part]
    if root not in parts:
        os.environ["PYTHONPATH"] = root if not current else root + os.pathsep + current


def build_spark(resources: dict, *, app_suffix: str = "", enable_ui: bool | None = None) -> SparkSession:
    """Одна локальная JVM. Исполнители Python — тот же интерпретатор, что и драйвер."""
    _ensure_pythonpath()
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    driver_memory = resources.get("driver_memory", "4g")
    os.environ["PYSPARK_SUBMIT_ARGS"] = f"--driver-memory {driver_memory} pyspark-shell"

    ui_enabled = resources.get("ui_enabled", False) if enable_ui is None else enable_ui
    local_dir = Path("/tmp/spark-local-hw7")
    local_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path("/tmp/spark-checkpoint-hw7")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    app_name = resources.get("app_name", "hw7-als")
    if app_suffix:
        app_name = f"{app_name}-{app_suffix}"

    builder = (
        SparkSession.builder.master(resources.get("master", "local[2]"))
        .appName(app_name)
        .config("spark.driver.memory", driver_memory)
        .config("spark.driver.maxResultSize", resources.get("driver_max_result_size", "2g"))
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", str(resources.get("shuffle_partitions", 16)))
        .config("spark.default.parallelism", str(resources.get("data_partitions", 16)))
        .config("spark.ui.enabled", "true" if ui_enabled else "false")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.task.maxFailures", str(resources.get("task_max_failures", 2)))
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.memory.fraction", "0.7")
        .config("spark.local.dir", str(local_dir))
        .config("spark.python.worker.reuse", "true")
        .config("spark.eventLog.enabled", "false")
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark.sparkContext.setCheckpointDir(str(checkpoint_dir))
    return spark


def _java_map_items(java_map) -> list[tuple[str, tuple[int, int]]]:
    items: list[tuple[str, tuple[int, int]]] = []
    for key in list(java_map.keySet()):
        value = java_map.get(key)
        items.append((str(key), (int(value._1()), int(value._2()))))
    return items


def resource_snapshot(spark: SparkSession, resources: dict) -> dict:
    sc = spark.sparkContext
    memory = []
    try:
        status = sc._jsc.sc().getExecutorMemoryStatus()
        for executor_id, (max_bytes, remaining_bytes) in _java_map_items(status):
            memory.append(
                {
                    "executor_id": executor_id,
                    "max_memory_mb": round(max_bytes / (1024 * 1024), 1),
                    "remaining_memory_mb": round(remaining_bytes / (1024 * 1024), 1),
                }
            )
    except Exception as exc:
        memory.append({"error": str(exc)})
    try:
        runtime_mb = spark._jvm.java.lang.Runtime.getRuntime().maxMemory() / (1024 * 1024)
    except Exception:
        runtime_mb = None
    return {
        "spark_version": spark.version,
        "python": sys.version.split()[0],
        "master": sc.master,
        "app_id": sc.applicationId,
        "cpu_count": os.cpu_count(),
        "configured_master": resources.get("master"),
        "configured_driver_memory": resources.get("driver_memory"),
        "configured_data_partitions": resources.get("data_partitions"),
        "shuffle_partitions": resources.get("shuffle_partitions"),
        "local_mode_single_jvm": sc.master.startswith("local"),
        "jvm_max_memory_mb": None if runtime_mb is None else round(runtime_mb, 1),
        "executor_memory": memory,
        "captured_at_unix": time.time(),
    }
