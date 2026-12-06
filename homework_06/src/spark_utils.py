"""Сессия Spark и снимок ресурсов. UI нужен, чтобы забрать стадии запуска программно."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path
from urllib.parse import quote

from pyspark.sql import SparkSession

from src.paths import ROOT


def _ensure_pythonpath() -> None:
    root = str(ROOT)
    current = os.environ.get("PYTHONPATH", "")
    parts = [part for part in current.split(os.pathsep) if part]
    if root not in parts:
        os.environ["PYTHONPATH"] = root if not current else root + os.pathsep + current


def build_spark(resources: dict, *, app_suffix: str = "", enable_ui: bool | None = None) -> SparkSession:
    """Стартует JVM. Память драйвера задаётся через PYSPARK_SUBMIT_ARGS до запуска контекста."""
    _ensure_pythonpath()
    driver_memory = resources.get("driver_memory", "4g")
    os.environ["PYSPARK_SUBMIT_ARGS"] = f"--driver-memory {driver_memory} pyspark-shell"

    ui_enabled = resources.get("ui_enabled", True) if enable_ui is None else enable_ui
    event_log = bool(resources.get("event_log_enabled", False)) and ui_enabled
    event_dir = ROOT / "results" / "spark-events"
    if event_log:
        event_dir.mkdir(parents=True, exist_ok=True)

    app_name = resources.get("app_name", "hw6")
    if app_suffix:
        app_name = f"{app_name}-{app_suffix}"

    builder = (
        SparkSession.builder.master(resources.get("master", "local[2]"))
        .appName(app_name)
        .config("spark.driver.memory", driver_memory)
        .config("spark.driver.maxResultSize", resources.get("driver_max_result_size", "2g"))
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", str(resources.get("shuffle_partitions", 32)))
        .config("spark.default.parallelism", str(resources.get("data_partitions", 32)))
        .config("spark.ui.enabled", "true" if ui_enabled else "false")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.task.maxFailures", str(resources.get("task_max_failures", 2)))
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.local.dir", "/tmp/spark-local-hw6")
        .config("spark.python.worker.reuse", "true")
    )
    if event_log:
        builder = (
            builder.config("spark.eventLog.enabled", "true")
            .config("spark.eventLog.dir", event_dir.as_uri())
            .config("spark.eventLog.compress", "false")
        )
    else:
        builder = builder.config("spark.eventLog.enabled", "false")

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def _java_map_items(java_map) -> list[tuple[str, tuple[int, int]]]:
    items: list[tuple[str, tuple[int, int]]] = []
    keys = list(java_map.keySet())
    for key in keys:
        value = java_map.get(key)
        items.append((str(key), (int(value._1()), int(value._2()))))
    return items


def _as_millis(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip()
    try:
        return int(float(text))
    except ValueError:
        return None


def resource_snapshot(spark: SparkSession, resources: dict, partitions: dict | None = None) -> dict:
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
    except Exception as exc:  # диагностика ресурса не должна ронять обучение
        memory.append({"error": str(exc)})
    try:
        runtime_mb = spark._jvm.java.lang.Runtime.getRuntime().maxMemory() / (1024 * 1024)
    except Exception:
        runtime_mb = None

    # В local[*] отдельного исполнителя нет: единственная запись — драйвер.
    worker_rows = [row for row in memory if "executor_id" in row and "driver" not in row["executor_id"]]
    driver_rows = [row for row in memory if "executor_id" in row and "driver" in row["executor_id"]]
    if not driver_rows and len(memory) == 1 and "executor_id" in memory[0]:
        driver_rows = memory
        worker_rows = []

    driver_memory_mb = None
    if driver_rows:
        driver_memory_mb = driver_rows[0]["max_memory_mb"]
    elif runtime_mb is not None:
        driver_memory_mb = round(runtime_mb, 1)

    return {
        "spark_version": spark.version,
        "master": sc.master,
        "app_id": sc.applicationId,
        "ui_url": sc.uiWebUrl,
        "default_parallelism": sc.defaultParallelism,
        "cpu_count": os.cpu_count(),
        "configured_master": resources.get("master"),
        "configured_driver_memory": resources.get("driver_memory"),
        "configured_data_partitions": resources.get("data_partitions"),
        "shuffle_partitions": resources.get("shuffle_partitions"),
        "workers_excluding_driver": len(worker_rows),
        "local_mode_single_jvm": sc.master.startswith("local"),
        "cores": os.cpu_count(),
        "driver_memory_mb": driver_memory_mb,
        "jvm_max_memory_mb": None if runtime_mb is None else round(runtime_mb, 1),
        "executor_memory": memory,
        "partitions": partitions or {},
        "captured_at_unix": time.time(),
    }


def _http_json(url: str):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_completed_stages(spark: SparkSession) -> list[dict]:
    """Читает завершённые стадии из REST UI. Это те же стадии, что показывает Spark UI."""
    ui = spark.sparkContext.uiWebUrl
    if not ui:
        return []
    try:
        app_id = quote(spark.sparkContext.applicationId, safe="")
        payload = _http_json(f"{ui}/api/v1/applications/{app_id}/stages?status=complete")
    except Exception as exc:
        print(f"Не удалось прочитать стадии Spark UI: {exc}")
        return []
    if isinstance(payload, dict):
        return []
    compact = []
    for stage in payload:
        submission = _as_millis(stage.get("submissionTime"))
        completion = _as_millis(stage.get("completionTime"))
        duration_ms = None
        if submission is not None and completion is not None:
            duration_ms = completion - submission
        compact.append(
            {
                "stage_id": stage.get("stageId"),
                "attempt_id": stage.get("attemptId"),
                "name": stage.get("name"),
                "num_tasks": stage.get("numTasks"),
                "status": stage.get("status"),
                "submission_time": submission,
                "completion_time": completion,
                "duration_ms": duration_ms,
                "executor_run_time_ms": stage.get("executorRunTime"),
                "input_records": stage.get("inputRecords"),
                "output_records": stage.get("outputRecords"),
                "shuffle_read_bytes": stage.get("shuffleReadBytes"),
                "shuffle_write_bytes": stage.get("shuffleWriteBytes"),
                "memory_bytes_spilled": stage.get("memoryBytesSpilled"),
                "disk_bytes_spilled": stage.get("diskBytesSpilled"),
                "failure_reason": stage.get("failureReason"),
            }
        )
    return compact


def stage_ids(stages: list[dict]) -> set[tuple]:
    return {(stage.get("stage_id"), stage.get("attempt_id")) for stage in stages}


def summarize_stages(stages: list[dict], limit: int = 12) -> dict:
    durations = [stage.get("duration_ms") or 0 for stage in stages]

    def total(key: str) -> int:
        return int(sum(stage.get(key) or 0 for stage in stages))

    ranked = sorted(stages, key=lambda stage: stage.get("duration_ms") or 0, reverse=True)
    return {
        "stage_count": len(stages),
        "duration_ms_sum": int(sum(durations)),
        "executor_run_time_ms_sum": total("executor_run_time_ms"),
        "shuffle_read_bytes": total("shuffle_read_bytes"),
        "shuffle_write_bytes": total("shuffle_write_bytes"),
        "memory_bytes_spilled": total("memory_bytes_spilled"),
        "disk_bytes_spilled": total("disk_bytes_spilled"),
        "failed_stages": [
            {"stage_id": stage.get("stage_id"), "name": stage.get("name"), "failure_reason": stage.get("failure_reason")}
            for stage in stages
            if stage.get("failure_reason")
        ],
        "top_stages": ranked[:limit],
    }


def stages_since(spark: SparkSession, known_ids: set[tuple]) -> list[dict]:
    return [stage for stage in fetch_completed_stages(spark) if (stage.get("stage_id"), stage.get("attempt_id")) not in known_ids]


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
