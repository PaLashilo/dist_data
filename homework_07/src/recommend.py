"""Первые 10 рекомендаций: избыточный ALS, фильтр истории, резервная популярность.

Тяжёлую работу делает Spark (факторы и соединения). Порядок внутри пользователя
считает ranking.py, поэтому тест на ничью и тест на просмотренный фильм бьют
в тот же код, что и полный прогон.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal

from pyspark.ml.recommendation import ALS, ALSModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, LongType, StringType, StructField, StructType

from src.ranking import RecommendMode, als_top_k, assert_never, hybrid_top_k, order_popular_movies, popularity_top_k

TOP10_SCHEMA = StructType(
    [
        StructField("userId", LongType(), False),
        StructField("movieId", LongType(), False),
        StructField("rank", IntegerType(), False),
        StructField("score", DoubleType(), False),
        StructField("source", StringType(), False),
    ]
)


def fit_als(train: DataFrame, params: dict, als_cfg: dict) -> ALSModel:
    """Явные рейтинги. implicitPrefs остаётся выключенным, даже если params его не повторяют."""
    level = als_cfg.get("intermediateStorageLevel", "MEMORY_AND_DISK")
    als = (
        ALS(
            rank=int(params["rank"]),
            maxIter=int(params["maxIter"]),
            regParam=float(params["regParam"]),
            implicitPrefs=False,
            nonnegative=bool(als_cfg.get("nonnegative", False)),
            seed=int(als_cfg["seed"]),
            userCol=als_cfg["userCol"],
            itemCol=als_cfg["itemCol"],
            ratingCol=als_cfg["ratingCol"],
            coldStartStrategy=als_cfg.get("coldStartStrategy", "drop"),
            numUserBlocks=int(als_cfg.get("numUserBlocks", 8)),
            numItemBlocks=int(als_cfg.get("numItemBlocks", 8)),
            checkpointInterval=int(als_cfg.get("checkpointInterval", 2)),
            intermediateStorageLevel=level,
            finalStorageLevel=als_cfg.get("finalStorageLevel", level),
        )
    )
    return als.fit(train.select("userId", "movieId", "rating"))


def movie_stats(train: DataFrame) -> list[dict]:
    rows = train.groupBy("movieId").agg(
        F.count(F.lit(1)).alias("rating_count"),
        F.avg("rating").alias("avg_rating"),
    ).collect()
    return [
        {"movieId": int(row["movieId"]), "rating_count": int(row["rating_count"]), "avg_rating": float(row["avg_rating"])}
        for row in rows
    ]


def popularity_table(train: DataFrame, min_ratings: int) -> list[dict]:
    """Популярность только по переданной таблице. Сюда нельзя отдавать valid или test."""
    return order_popular_movies(movie_stats(train), min_ratings)


def popularity_pairs(table: list[dict]) -> list[tuple[int, float]]:
    return [(int(row["movieId"]), float(row["avg_rating"])) for row in table]


def factor_size(model: ALSModel) -> dict:
    """Размер факторов: число double в userFactors и itemFactors, умноженное на 8 байт."""
    n_users = model.userFactors.count()
    n_items = model.itemFactors.count()
    rank = int(model.rank)
    value_count = (n_users + n_items) * rank
    return {
        "n_user_factors": n_users,
        "n_item_factors": n_items,
        "rank": rank,
        "factor_value_count": value_count,
        "factor_bytes": value_count * 8,
        "definition": "factor_bytes = (n_user_factors + n_item_factors) * rank * 8",
    }


def als_candidates(model: ALSModel, users: DataFrame, candidate_k: int) -> DataFrame:
    """Избыточный список только для пользователей, у которых есть фактор.

    recommendForUserSubset на неизвестном id не вызывается: такой пользователь
    уходит в резервную стратегию пустым списком кандидатов, а не исключением.
    """
    known = users.join(model.userFactors.select(F.col("id").cast("long").alias("userId")), "userId", "inner")
    if known.limit(1).count() == 0:
        return users.sparkSession.createDataFrame([], "userId long, movieId long, score double")
    recs = model.recommendForUserSubset(known.select("userId"), int(candidate_k))
    return recs.select(
        F.col("userId").cast("long").alias("userId"),
        F.explode("recommendations").alias("rec"),
    ).select(
        "userId",
        F.col("rec.movieId").cast("long").alias("movieId"),
        F.col("rec.rating").cast("double").alias("score"),
    )


def _rank_one(mode: RecommendMode, candidates: list[tuple[int, float]], seen: set[int], popularity: list[tuple[int, float]], k: int):
    if mode == "als":
        return [(movie_id, rank, score, "als") for movie_id, rank, score in als_top_k(candidates, seen, k)]
    if mode == "popularity":
        return [(movie_id, rank, score, "popularity") for movie_id, rank, score in popularity_top_k(seen, popularity, k)]
    if mode == "hybrid":
        return hybrid_top_k(candidates, seen, popularity, k)
    assert_never(mode)


def build_top10(
    spark: SparkSession,
    users: DataFrame,
    seen: DataFrame,
    candidates: DataFrame,
    popularity: list[tuple[int, float]],
    *,
    k: int,
    mode: RecommendMode,
) -> DataFrame:
    """Собирает top-10 по пользователям из users.

    seen — пары (userId, movieId) обучающей истории. Для неизвестного пользователя
    пар нет, и при mode=hybrid или popularity он получает голову популярности.
    При mode=als неизвестный пользователь в результат не попадает.
    """
    if "seen" in seen.columns:
        seen_lists = seen.select(F.col("userId").cast("long").alias("userId"), "seen")
    else:
        seen_lists = (
            seen.select(F.col("userId").cast("long").alias("userId"), F.col("movieId").cast("long").alias("movieId"))
            .dropDuplicates(["userId", "movieId"])
            .groupBy("userId")
            .agg(F.collect_set("movieId").alias("seen"))
        )
    cand_lists = candidates.groupBy("userId").agg(
        F.collect_list(F.struct(F.col("movieId").alias("movieId"), F.col("score").alias("score"))).alias("cands")
    )
    joined = (
        users.select(F.col("userId").cast("long").alias("userId"))
        .dropDuplicates(["userId"])
        .join(cand_lists, "userId", "left")
        .join(seen_lists, "userId", "left")
    )
    broadcast_pop = spark.sparkContext.broadcast(list(popularity))
    broadcast_k = k
    broadcast_mode: RecommendMode = mode

    def rows_of(partition: Iterator) -> Iterator[tuple]:
        pop = broadcast_pop.value
        for row in partition:
            raw_cands = row["cands"] or []
            raw_seen = row["seen"] or []
            parsed = [(int(item["movieId"]), float(item["score"])) for item in raw_cands]
            seen_ids = {int(movie_id) for movie_id in raw_seen}
            ranked = _rank_one(broadcast_mode, parsed, seen_ids, pop, broadcast_k)
            for movie_id, rank, score, source in ranked:
                yield (int(row["userId"]), int(movie_id), int(rank), float(score), source)

    output = joined.rdd.mapPartitions(rows_of)
    return spark.createDataFrame(output, TOP10_SCHEMA)


def recommend_top10(
    spark: SparkSession,
    model: ALSModel,
    users: DataFrame,
    train: DataFrame,
    popularity: list[dict],
    *,
    k: int,
    candidate_k: int,
    mode: Literal["als", "popularity", "hybrid"],
) -> DataFrame:
    """Публичная точка для тестов и оценки.

    mode=als — список после исключения истории, возможно короче k.
    mode=popularity — только резервный список.
    mode=hybrid — ALS, дополненный популярностью; новый пользователь получает полный резерв.
    """
    pairs = popularity_pairs(popularity)
    if mode == "als" or mode == "hybrid":
        candidates = als_candidates(model, users, candidate_k)
    elif mode == "popularity":
        candidates = spark.createDataFrame([], "userId long, movieId long, score double")
    else:
        assert_never(mode)
    seen = train.select(F.col("userId").cast("long").alias("userId"), F.col("movieId").cast("long").alias("movieId"))
    return build_top10(spark, users, seen, candidates, pairs, k=k, mode=mode)
