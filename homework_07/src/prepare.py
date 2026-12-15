"""Загрузка MovieLens 20M и временное разбиение 70/15/15 внутри пользователя.

Тестовая часть здесь только записывается. Обучение её не открывает.
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, LongType, StringType, StructField, StructType

from src.io_utils import load_config, read_json, sha256_file, write_json
from src.paths import DATA, RESULTS, THIRD_PARTY
from src.spark_utils import build_spark, resource_snapshot
from src.split_spark import assign_splits, check_labeled_split, cold_start_profile, example_user, global_time_overlap

RATINGS_SCHEMA = StructType(
    [
        StructField("userId", LongType(), False),
        StructField("movieId", LongType(), False),
        StructField("rating", DoubleType(), False),
        StructField("timestamp", LongType(), False),
    ]
)
MOVIES_SCHEMA = StructType(
    [
        StructField("movieId", LongType(), False),
        StructField("title", StringType(), True),
        StructField("genres", StringType(), True),
    ]
)


def ensure_dataset(data_cfg: dict) -> Path:
    """Кладёт распакованный ml-20m в data/ и копирует README набора в third_party.

    Сами рейтинги в git не попадают: лицензия GroupLens запрещает перераздачу
    без отдельного разрешения. README и текст лицензии задание просит сохранить.
    """
    target = DATA / "ml-20m"
    ratings = target / data_cfg["ratings_file"]
    zip_path = DATA / "ml-20m.zip"
    DATA.mkdir(parents=True, exist_ok=True)
    if not ratings.exists():
        if not zip_path.exists():
            url = data_cfg["source_url"]
            print(f"скачиваю {url}", flush=True)
            urllib.request.urlretrieve(url, zip_path)
        _verify_zip(zip_path, data_cfg["zip_sha256"])
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(DATA)
    elif zip_path.exists():
        _verify_zip(zip_path, data_cfg["zip_sha256"])
    if not ratings.exists():
        raise FileNotFoundError(f"после распаковки нет {ratings}")
    readme = target / data_cfg["readme_file"]
    if readme.exists():
        THIRD_PARTY.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(readme, THIRD_PARTY / "ml-20m-README.txt")
    return target


def _verify_zip(path: Path, expected: str) -> None:
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"sha256 архива {actual} не совпал с {expected}")
    print(f"sha256 архива совпал: {actual}", flush=True)


def _sample_users(ratings, percent: int):
    if percent == 100:
        return ratings
    if not 1 <= percent < 100:
        raise ValueError(f"user_sample_percent должен быть от 1 до 100, получено {percent}")
    # pmod гасит отрицательный xxhash64. Правило зафиксировано в configs/data.json.
    bucket = F.pmod(F.xxhash64(F.col("userId").cast("string")), F.lit(100))
    return ratings.filter(bucket < F.lit(int(percent)))


def _write_part(labeled, name: str, partitions: int) -> None:
    path = DATA / "parquet" / f"{name}.parquet"
    (
        labeled.filter(F.col("split") == name)
        .select("userId", "movieId", "rating", "timestamp")
        .repartition(partitions, "userId")
        .write.mode("overwrite")
        .parquet(str(path))
    )


def _history_stats(frame) -> dict:
    counts = frame.groupBy("userId").agg(F.count(F.lit(1)).alias("n"))
    summary = counts.agg(
        F.min("n").alias("min"),
        F.max("n").alias("max"),
        F.avg("n").alias("avg"),
        F.expr("percentile_approx(n, array(0.5, 0.9), 100)").alias("pct"),
    ).collect()[0]
    pct = summary["pct"]
    return {
        "min": int(summary["min"]),
        "p50": int(pct[0]),
        "p90": int(pct[1]),
        "max": int(summary["max"]),
        "avg": float(summary["avg"]),
    }


def run_prepare(spark: SparkSession, *, force: bool) -> dict:
    data_cfg = load_config("data.json")
    resources = load_config("resources.json")
    percent = int(data_cfg["user_sample_percent"])
    profile_path = RESULTS / "split_profile.json"
    if profile_path.exists() and not force:
        existing = read_json(profile_path)
        if int(existing.get("user_sample_percent", -1)) == percent and existing.get("checks", {}).get("passed") is True:
            print("разбиение уже собрано, пропускаю. Повтор: python3 -m src.prepare --force", flush=True)
            return existing

    dataset = ensure_dataset(data_cfg)
    ratings = spark.read.csv(str(dataset / data_cfg["ratings_file"]), header=True, schema=RATINGS_SCHEMA)
    n_raw = ratings.count()
    if percent == 100 and n_raw != int(data_cfg["expected_rating_rows"]):
        raise RuntimeError(f"ожидалось {data_cfg['expected_rating_rows']} рейтингов, прочитано {n_raw}")
    n_users_raw = ratings.select("userId").distinct().count()
    if percent == 100 and n_users_raw != int(data_cfg["expected_users"]):
        raise RuntimeError(f"ожидалось {data_cfg['expected_users']} пользователей, найдено {n_users_raw}")

    movies = spark.read.csv(str(dataset / data_cfg["movies_file"]), header=True, schema=MOVIES_SCHEMA)
    n_movies_file = movies.count()
    movies.repartition(1).write.mode("overwrite").parquet(str(DATA / "parquet" / "movies.parquet"))

    sampled = _sample_users(ratings, percent).persist()
    n_sampled = sampled.count()
    duplicate_pairs = (
        sampled.groupBy("userId", "movieId").count().filter(F.col("count") > 1).count()
    )
    history = _history_stats(sampled)

    labeled = assign_splits(spark, sampled).persist()
    labeled.count()
    sampled.unpersist()
    checks = check_labeled_split(labeled)
    if not checks["passed"]:
        write_json(RESULTS / "split_checks.json", checks)
        raise RuntimeError(f"проверки разбиения не прошли: {checks}")

    partitions = int(resources.get("data_partitions", 16))
    for name in ("train", "valid", "test"):
        _write_part(labeled, name, partitions)

    train = spark.read.parquet(str(DATA / "parquet" / "train.parquet"))
    valid = spark.read.parquet(str(DATA / "parquet" / "valid.parquet"))
    test = spark.read.parquet(str(DATA / "parquet" / "test.parquet"))
    cold = cold_start_profile(train, valid, test)
    overlap = global_time_overlap(train, valid, test)
    example = example_user(labeled)
    train_history = _history_stats(train)

    def part_stats(frame) -> dict:
        row = frame.agg(
            F.count(F.lit(1)).alias("rows"),
            F.countDistinct("userId").alias("users"),
            F.countDistinct("movieId").alias("movies"),
        ).collect()[0]
        return {"rows": int(row["rows"]), "users": int(row["users"]), "movies": int(row["movies"])}

    profile = {
        "user_sample_percent": percent,
        "user_sample_rule": data_cfg["user_sample_rule"],
        "split_formula": data_cfg["split"]["formula"],
        "order": data_cfg["split"]["order"],
        "n_rows_raw": n_raw,
        "n_users_raw": n_users_raw,
        "n_rows_after_sample": n_sampled,
        "n_movies_file": n_movies_file,
        "duplicate_user_movie_pairs": duplicate_pairs,
        "history_length_before_split": history,
        "train_history_length": train_history,
        "splits": {
            "train": part_stats(train),
            "valid": part_stats(valid),
            "test": part_stats(test),
        },
        "checks": checks,
        "cold_start": cold,
        "global_time_overlap": overlap,
        "example_user": example,
        "resources": resource_snapshot(spark, resources),
        "zip_sha256": data_cfg["zip_sha256"],
    }
    write_json(profile_path, profile)
    write_json(RESULTS / "split_checks.json", checks)
    sampled.unpersist()
    labeled.unpersist()
    print(
        f"готово: train {profile['splits']['train']['rows']}, "
        f"valid {profile['splits']['valid']['rows']}, test {profile['splits']['test']['rows']}",
        flush=True,
    )
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Скачать MovieLens 20M и разрезать истории по времени")
    parser.add_argument("--force", action="store_true", help="пересобрать parquet, даже если профиль уже есть")
    args = parser.parse_args()
    resources = load_config("resources.json")
    spark = build_spark(resources, app_suffix="prepare")
    try:
        run_prepare(spark, force=args.force)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
