"""Временное разбиение на Spark. Границы считает split_sizes, та же функция, что в тестах."""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from src.split_rules import split_sizes


def assign_splits(spark: SparkSession, ratings: DataFrame) -> DataFrame:
    """Колонка split: train, valid или test.

    Порядок внутри пользователя: timestamp, movieId, row_id.
    row_id нужен только чтобы одинаковые пары (время, фильм) не прыгали между запусками.
    Границы по пользователям считаются в Python функцией split_sizes и возвращаются
    широковещательным соединением: так целочисленное правило не переписывается на SQL.
    """
    if "row_id" not in ratings.columns:
        ratings = ratings.withColumn("row_id", F.monotonically_increasing_id())

    counts = ratings.groupBy("userId").count().collect()
    boundary_rows = []
    for row in counts:
        n = int(row["count"])
        n_train, n_valid, _n_test = split_sizes(n)
        boundary_rows.append((int(row["userId"]), n, n_train, n_train + n_valid))
    bounds = spark.createDataFrame(boundary_rows, "userId long, n long, train_end long, valid_end long")

    window = Window.partitionBy("userId").orderBy(
        F.col("timestamp").asc(),
        F.col("movieId").asc(),
        F.col("row_id").asc(),
    )
    ordered = ratings.withColumn("rn", F.row_number().over(window))
    joined = ordered.join(F.broadcast(bounds), "userId", "inner")
    split_name = (
        F.when(F.col("rn") <= F.col("train_end"), F.lit("train"))
        .when(F.col("rn") <= F.col("valid_end"), F.lit("valid"))
        .otherwise(F.lit("test"))
    )
    return joined.withColumn("split", split_name)


def _part(labeled: DataFrame, name: str) -> DataFrame:
    return labeled.filter(F.col("split") == name)


def check_labeled_split(labeled: DataFrame) -> dict:
    """Инварианты задания 1. Нарушение не прячется: вызывающий код смотрит на passed."""
    total = labeled.count()
    train = _part(labeled, "train")
    valid = _part(labeled, "valid")
    test = _part(labeled, "test")
    n_train = train.count()
    n_valid = valid.count()
    n_test = test.count()

    distinct_ids = labeled.select("row_id").distinct().count()
    train_valid_overlap = train.join(valid, "row_id", "inner").count()
    train_test_overlap = train.join(test, "row_id", "inner").count()
    valid_test_overlap = valid.join(test, "row_id", "inner").count()

    def order_violations(left: DataFrame, right: DataFrame, left_name: str, right_name: str) -> tuple[int, int]:
        left_bounds = left.groupBy("userId").agg(F.max("timestamp").alias(f"{left_name}_max"))
        right_bounds = right.groupBy("userId").agg(F.min("timestamp").alias(f"{right_name}_min"))
        both = left_bounds.join(right_bounds, "userId", "inner")
        checked = both.count()
        violations = both.filter(F.col(f"{left_name}_max") > F.col(f"{right_name}_min")).count()
        return checked, violations

    checked_tv, bad_tv = order_violations(train, valid, "train", "valid")
    checked_vt, bad_vt = order_violations(valid, test, "valid", "test")
    checked_tt, bad_tt = order_violations(train, test, "train", "test")

    equal_boundary = (
        train.groupBy("userId")
        .agg(F.max("timestamp").alias("train_max"))
        .join(valid.groupBy("userId").agg(F.min("timestamp").alias("valid_min")), "userId", "inner")
        .filter(F.col("train_max") == F.col("valid_min"))
        .count()
    )

    user_parts = (
        labeled.groupBy("userId")
        .pivot("split", ["train", "valid", "test"])
        .count()
        .na.fill(0)
        .collect()
    )
    size_mismatch = 0
    users_without_valid = 0
    users_without_test = 0
    for row in user_parts:
        n_user_train = int(row["train"])
        n_user_valid = int(row["valid"])
        n_user_test = int(row["test"])
        expected = split_sizes(n_user_train + n_user_valid + n_user_test)
        if (n_user_train, n_user_valid, n_user_test) != expected:
            size_mismatch += 1
        if n_user_valid == 0:
            users_without_valid += 1
        if n_user_test == 0:
            users_without_test += 1

    passed = (
        n_train + n_valid + n_test == total
        and distinct_ids == total
        and train_valid_overlap == 0
        and train_test_overlap == 0
        and valid_test_overlap == 0
        and bad_tv == 0
        and bad_vt == 0
        and bad_tt == 0
        and size_mismatch == 0
    )
    return {
        "n_rows": total,
        "n_train": n_train,
        "n_valid": n_valid,
        "n_test": n_test,
        "rows_conserved": n_train + n_valid + n_test == total,
        "distinct_row_ids": distinct_ids,
        "row_ids_unique": distinct_ids == total,
        "overlap_train_valid_rows": train_valid_overlap,
        "overlap_train_test_rows": train_test_overlap,
        "overlap_valid_test_rows": valid_test_overlap,
        "users_checked_train_valid": checked_tv,
        "users_with_train_after_valid": bad_tv,
        "users_checked_valid_test": checked_vt,
        "users_with_valid_after_test": bad_vt,
        "users_checked_train_test": checked_tt,
        "users_with_train_after_test": bad_tt,
        "users_with_equal_train_valid_timestamp": equal_boundary,
        "users_with_size_mismatch": size_mismatch,
        "users_without_valid": users_without_valid,
        "users_without_test": users_without_test,
        "n_users": len(user_parts),
        "passed": passed,
    }


def cold_start_profile(train: DataFrame, valid: DataFrame, test: DataFrame) -> dict:
    """Доли пользователей и фильмов, которых не было в обучении.

    На этом разбиении пользователь холодного старта внутри датасета почти невозможен:
    у каждого есть хотя бы одна обучающая строка. Объекты холодного старта возможны:
    фильм может встретиться только в поздней части историй.
    """

    def fraction(part: DataFrame, known: DataFrame, column: str) -> dict:
        part_ids = part.select(column).distinct()
        known_ids = known.select(column).distinct()
        n_part = part_ids.count()
        n_cold = part_ids.join(known_ids, column, "left_anti").count()
        return {
            "n": n_part,
            "n_cold": n_cold,
            "fraction": (n_cold / n_part) if n_part else None,
        }

    return {
        "valid_users": fraction(valid, train, "userId"),
        "test_users": fraction(test, train, "userId"),
        "valid_movies": fraction(valid, train, "movieId"),
        "test_movies": fraction(test, train, "movieId"),
        "definition": "Холодный id — это id части, которого нет среди id обучающей части.",
    }


def global_time_overlap(train: DataFrame, valid: DataFrame, test: DataFrame) -> dict:
    """Пер-пользовательский разрез не является одним глобальным отсечением по времени."""
    train_max = train.agg(F.max("timestamp").alias("value")).collect()[0]["value"]
    valid_min = valid.agg(F.min("timestamp").alias("value")).collect()[0]["value"]
    test_min = test.agg(F.min("timestamp").alias("value")).collect()[0]["value"]
    n_valid = valid.count()
    n_test = test.count()
    n_valid_not_after_all_train = valid.filter(F.col("timestamp") <= F.lit(int(train_max))).count()
    n_test_not_after_all_train = test.filter(F.col("timestamp") <= F.lit(int(train_max))).count()
    return {
        "global_train_max_timestamp": int(train_max),
        "global_valid_min_timestamp": int(valid_min),
        "global_test_min_timestamp": int(test_min),
        "n_valid": n_valid,
        "n_valid_timestamp_le_global_train_max": n_valid_not_after_all_train,
        "fraction_valid_not_after_all_train": n_valid_not_after_all_train / n_valid if n_valid else None,
        "n_test": n_test,
        "n_test_timestamp_le_global_train_max": n_test_not_after_all_train,
        "fraction_test_not_after_all_train": n_test_not_after_all_train / n_test if n_test else None,
        "note": "Большая доля означает, что чужое будущее одного пользователя попадает в обучение другого. Внутри одного пользователя порядок train <= valid <= test сохранён.",
    }


def example_user(labeled: DataFrame) -> dict:
    """Самый маленький userId, у которого есть все три части. В отчёт уходят границы, не вся история."""
    counts = (
        labeled.groupBy("userId")
        .pivot("split", ["train", "valid", "test"])
        .count()
        .na.fill(0)
        .filter((F.col("train") > 0) & (F.col("valid") > 0) & (F.col("test") > 0))
        .orderBy("userId")
        .limit(1)
        .collect()
    )
    if not counts:
        return {"available": False}
    user_id = int(counts[0]["userId"])
    rows = (
        labeled.filter(F.col("userId") == user_id)
        .orderBy("rn")
        .select("movieId", "rating", "timestamp", "rn", "split")
        .collect()
    )
    parts = {}
    for name in ("train", "valid", "test"):
        part_rows = [row for row in rows if row["split"] == name]
        parts[name] = {
            "n": len(part_rows),
            "first_movie_id": int(part_rows[0]["movieId"]) if part_rows else None,
            "last_movie_id": int(part_rows[-1]["movieId"]) if part_rows else None,
            "min_timestamp": int(part_rows[0]["timestamp"]) if part_rows else None,
            "max_timestamp": int(part_rows[-1]["timestamp"]) if part_rows else None,
            "head": [
                {
                    "movieId": int(row["movieId"]),
                    "rating": float(row["rating"]),
                    "timestamp": int(row["timestamp"]),
                    "rn": int(row["rn"]),
                }
                for row in part_rows[:2]
            ],
        }
    return {
        "available": True,
        "userId": user_id,
        "n": len(rows),
        "expected_sizes": list(split_sizes(len(rows))),
        "parts": parts,
    }
