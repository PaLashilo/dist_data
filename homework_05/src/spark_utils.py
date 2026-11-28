"""Локальная сессия Spark и перенос матрицы в DataFrame.

На драйвере на время старта ещё лежит numpy-матрица: она только что
сгенерирована. После ``cache`` и ``count`` эксперимент удаляет её,
и обучение видит только распределённый набор.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import (
    ArrayType,
    DoubleType,
    LongType,
    StructField,
    StructType,
)

FEATURE_SCHEMA = StructType(
    [
        StructField("id", LongType(), nullable=False),
        StructField("features", ArrayType(DoubleType(), containsNull=False), nullable=False),
    ]
)

os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")


def create_spark(
    *,
    app_name: str,
    master: str,
    driver_memory: str,
    executor_memory: str,
    shuffle_partitions: int,
    show_progress: bool,
) -> SparkSession:
    warehouse = Path("/tmp/homework05-spark-warehouse")
    warehouse.mkdir(parents=True, exist_ok=True)
    local_dir = Path("/tmp/homework05-spark-local")
    local_dir.mkdir(parents=True, exist_ok=True)
    session = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.driver.memory", driver_memory)
        .config("spark.executor.memory", executor_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.default.parallelism", str(shuffle_partitions))
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "true" if show_progress else "false")
        .config("spark.sql.warehouse.dir", str(warehouse))
        .config("spark.local.dir", str(local_dir))
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .config("spark.sql.adaptive.enabled", "false")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    return session


def matrix_to_frame(spark: SparkSession, ids: np.ndarray, matrix: np.ndarray) -> DataFrame:
    """Переносит уже подготовленную матрицу в DataFrame с колонками id и features."""

    n_rows = int(len(ids))
    if n_rows != len(matrix):
        raise ValueError("длина id не совпадает с числом строк матрицы")
    n_slices = min(8, n_rows) if n_rows else 1
    if n_rows == 0:
        return spark.createDataFrame([], FEATURE_SCHEMA)
    edges = np.linspace(0, n_rows, n_slices + 1, dtype=np.int64)

    def chunks():
        for start, stop in zip(edges[:-1], edges[1:]):
            if start == stop:
                continue
            yield (
                np.array(ids[start:stop], dtype=np.int64, copy=True),
                np.array(matrix[start:stop], dtype=np.float64, copy=True),
            )

    def to_rows(chunk: tuple[np.ndarray, np.ndarray]):
        chunk_ids, chunk_matrix = chunk
        for index in range(len(chunk_ids)):
            yield int(chunk_ids[index]), chunk_matrix[index].tolist()

    rdd = spark.sparkContext.parallelize(list(chunks()), numSlices=n_slices).flatMap(to_rows)
    return spark.createDataFrame(rdd, FEATURE_SCHEMA)
