"""Генерация 10 млн строк по семинару 9 и стабильное разбиение по xxhash64(id).

Признаки и метка — функции идентификатора. От числа разделов они не зависят.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.paths import CONFIGS, DATA, RESULTS
from src.results_io import read_json, write_json
from src.spark_utils import build_spark, resource_snapshot

FEATURE_NAMES = ["x1", "x2", "x3", "x4", "x5"]
SCHEMA_VERSION = "seminar9-v1"
LABEL_THRESHOLD = 0.7
TRAIN_END = 70
VALID_END = 85
HASH_MODULUS = 1_000_000


def unit_hash(column_name: str):
    return F.pmod(F.xxhash64(F.col("id"), F.lit(column_name)), F.lit(HASH_MODULUS)) / F.lit(float(HASH_MODULUS))


def build_frame(spark: SparkSession, n_rows: int, num_partitions: int) -> DataFrame:
    """Семинар 9: spark.range, хеш-признаки, метка по порогу score, бакет split."""
    base = spark.range(n_rows).repartition(num_partitions)
    data = base
    for name in FEATURE_NAMES + ["noise"]:
        data = data.withColumn(name, unit_hash(name))
    score = (
        2.0 * F.col("x1")
        - 1.3 * F.col("x2")
        + F.sin(6.0 * F.col("x3"))
        + 0.8 * F.col("x4") * F.col("x5")
        + 0.4 * (F.col("noise") - 0.5)
    )
    data = data.withColumn("label", (score > F.lit(LABEL_THRESHOLD)).cast("double"))
    bucket = F.pmod(F.xxhash64(F.col("id"), F.lit("split")), F.lit(100))
    return data.withColumn("split", bucket.cast("int"))


def split_frames(df: DataFrame, train_end: int = TRAIN_END, valid_end: int = VALID_END) -> tuple[DataFrame, DataFrame, DataFrame]:
    if not (0 < train_end < valid_end < 100):
        raise ValueError(f"Границы разбиения должны удовлетворять 0 < train < valid < 100, получено {train_end}, {valid_end}")
    train = df.where(F.col("split") < train_end).drop("split", "noise")
    valid = df.where((F.col("split") >= train_end) & (F.col("split") < valid_end)).drop("split", "noise")
    test = df.where(F.col("split") >= valid_end).drop("split", "noise")
    return train, valid, test


def overlap_count(left: DataFrame, right: DataFrame) -> int:
    return int(left.select("id").join(right.select("id"), "id", "inner").count())


def assert_no_overlap(train: DataFrame, valid: DataFrame, test: DataFrame, n_rows: int) -> dict:
    counts = {
        "train": int(train.count()),
        "valid": int(valid.count()),
        "test": int(test.count()),
    }
    total = counts["train"] + counts["valid"] + counts["test"]
    overlaps = {
        "train_valid": overlap_count(train, valid),
        "train_test": overlap_count(train, test),
        "valid_test": overlap_count(valid, test),
    }
    if total != n_rows:
        raise RuntimeError(f"Сумма частей {total} не равна числу строк {n_rows}")
    if any(value != 0 for value in overlaps.values()):
        raise RuntimeError(f"Части пересекаются: {overlaps}")
    return {"counts": counts, "overlaps": overlaps, "n_rows": n_rows}


def _split_stats(df: DataFrame) -> dict:
    row = df.agg(
        F.count(F.lit(1)).alias("n"),
        F.countDistinct("id").alias("n_distinct_id"),
        F.avg("label").alias("positive_rate"),
        F.sum("label").alias("positive_rows"),
        F.min("label").alias("label_min"),
        F.max("label").alias("label_max"),
    ).collect()[0]
    n = int(row["n"])
    distinct = int(row["n_distinct_id"])
    if distinct != n:
        raise RuntimeError(f"В части есть повторяющиеся id: строк {n}, различных {distinct}")
    return {
        "n_rows": n,
        "n_distinct_id": distinct,
        "positive_rate": float(row["positive_rate"]) if n else None,
        "positive_rows": None if row["positive_rows"] is None else int(round(float(row["positive_rows"]))),
        "label_min": float(row["label_min"]) if row["label_min"] is not None else None,
        "label_max": float(row["label_max"]) if row["label_max"] is not None else None,
    }


def feature_profile(df: DataFrame, feature_names: list[str]) -> dict:
    expressions = []
    for name in feature_names:
        expressions.extend(
            [
                F.min(name).alias(f"{name}_min"),
                F.max(name).alias(f"{name}_max"),
                F.avg(name).alias(f"{name}_mean"),
            ]
        )
    for index, left in enumerate(feature_names):
        for right in feature_names[index + 1 :]:
            expressions.append(F.corr(left, right).alias(f"corr_{left}_{right}"))
    row = df.agg(*expressions).collect()[0]
    ranges = {}
    for name in feature_names:
        ranges[name] = {
            "min": float(row[f"{name}_min"]),
            "max": float(row[f"{name}_max"]),
            "mean": float(row[f"{name}_mean"]),
        }
    correlations = {}
    for index, left in enumerate(feature_names):
        for right in feature_names[index + 1 :]:
            value = row[f"corr_{left}_{right}"]
            correlations[f"{left},{right}"] = None if value is None else float(value)
    return {"ranges": ranges, "pairwise_correlation": correlations}


def manifest_matches(manifest: dict, data_config: dict, resources: dict) -> bool:
    keys = {
        "schema_version": data_config["schema_version"],
        "n_rows": int(data_config["n_rows"]),
        "train_end": int(data_config["train_end"]),
        "valid_end": int(data_config["valid_end"]),
        "data_partitions": int(resources["data_partitions"]),
        "feature_names": list(data_config["feature_names"]),
    }
    return all(manifest.get(key) == value for key, value in keys.items())


def prepare(data_config: dict, resources: dict, force: bool = False) -> dict:
    if data_config["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Код генератора закреплён за seminar9-v1. Версия в конфиге должна совпадать.")
    if data_config["feature_names"] != FEATURE_NAMES:
        raise ValueError("Список признаков должен совпадать с семинаром: x1..x5")
    if int(data_config["train_end"]) != TRAIN_END or int(data_config["valid_end"]) != VALID_END:
        raise ValueError("Границы 70/85 закреплены кодом семинара и тестами")
    if float(data_config["label_threshold"]) != LABEL_THRESHOLD:
        raise ValueError("Порог метки 0.7 закреплён семинаром")

    DATA.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA / "manifest.json"
    profile_path = RESULTS / "data_profile.json"
    if manifest_path.exists() and profile_path.exists() and not force:
        manifest = read_json(manifest_path)
        if manifest_matches(manifest, data_config, resources):
            print(f"Данные уже собраны: {profile_path}")
            return read_json(profile_path)

    spark = build_spark(resources, app_suffix="data")
    started = time.perf_counter()
    try:
        n_rows = int(data_config["n_rows"])
        partitions = int(resources["data_partitions"])
        frame = build_frame(spark, n_rows, partitions).cache()
        frame.count()
        train, valid, test = split_frames(frame)
        overlap = assert_no_overlap(train, valid, test, n_rows)
        stats = {
            "train": _split_stats(train),
            "valid": _split_stats(valid),
            "test": _split_stats(test),
        }
        features = feature_profile(frame, FEATURE_NAMES)
        for name, part in (("train", train), ("valid", valid), ("test", test)):
            path = DATA / f"{name}.parquet"
            part.repartition(partitions).write.mode("overwrite").parquet(str(path))
            stats[name]["parquet"] = str(path)
            stats[name]["partitions"] = partitions

        profile = {
            "schema_version": SCHEMA_VERSION,
            "n_rows": n_rows,
            "generator": data_config["generator"],
            "generator_seed_note": data_config["generator_seed_note"],
            "feature_names": FEATURE_NAMES,
            "noise_used_as_feature": False,
            "label_threshold": LABEL_THRESHOLD,
            "score_formula": data_config["score_formula"],
            "split": {
                "modulus": 100,
                "salt": "split",
                "train": f"split < {TRAIN_END}",
                "valid": f"{TRAIN_END} <= split < {VALID_END}",
                "test": f"split >= {VALID_END}",
            },
            "parts": stats,
            "overlap": overlap["overlaps"],
            "features": features,
            "generation_seconds": time.perf_counter() - started,
            "resources": resource_snapshot(
                spark,
                resources,
                {"train": partitions, "valid": partitions, "test": partitions},
            ),
            "prepared_at": datetime.now(timezone.utc).isoformat(),
        }
        write_json(profile_path, profile)
        write_json(
            manifest_path,
            {
                "schema_version": SCHEMA_VERSION,
                "n_rows": n_rows,
                "train_end": TRAIN_END,
                "valid_end": VALID_END,
                "data_partitions": partitions,
                "feature_names": FEATURE_NAMES,
            },
        )
        frame.unpersist()
        print(
            "Строки: train={train} valid={valid} test={test}; доля класса 1: "
            "train={ptr:.4f} valid={pv:.4f} test={pt:.4f}".format(
                train=stats["train"]["n_rows"],
                valid=stats["valid"]["n_rows"],
                test=stats["test"]["n_rows"],
                ptr=stats["train"]["positive_rate"],
                pv=stats["valid"]["positive_rate"],
                pt=stats["test"]["positive_rate"],
            )
        )
        return profile
    finally:
        spark.stop()


def load_split(spark: SparkSession, name: str) -> DataFrame:
    path = DATA / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Нет {path}. Сначала выполните python -m src.data")
    return spark.read.parquet(str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовка данных семинара 9")
    parser.add_argument("--data-config", default=str(CONFIGS / "data.json"))
    parser.add_argument("--resource-config", default=str(CONFIGS / "resources.json"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare(read_json(args.data_config), read_json(args.resource_config), force=args.force)


if __name__ == "__main__":
    main()
