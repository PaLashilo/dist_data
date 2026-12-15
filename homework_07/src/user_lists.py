"""Списки рекомендаций и релевантные фильмы собираются в обычные словари.

Дальше их считает ranking.aggregate_ranking. Так проверочная и тестовая оценки
не могут разойтись в определении попадания.
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def collect_user_lists(
    top: DataFrame,
    eval_df: DataFrame,
    threshold: float,
    train_counts: dict[int, int] | None = None,
) -> list[dict]:
    users = [int(row["userId"]) for row in eval_df.select("userId").distinct().collect()]
    relevant_rows = (
        eval_df.filter(F.col("rating") >= F.lit(float(threshold)))
        .groupBy("userId")
        .agg(F.collect_set("movieId").alias("movies"))
        .collect()
    )
    relevant = {int(row["userId"]): {int(movie) for movie in row["movies"]} for row in relevant_rows}
    by_user: dict[int, list[tuple[int, int]]] = {}
    for row in top.select("userId", "movieId", "rank").collect():
        by_user.setdefault(int(row["userId"]), []).append((int(row["rank"]), int(row["movieId"])))
    payloads = []
    for user_id in users:
        ordered = [movie_id for _rank, movie_id in sorted(by_user.get(user_id, []))]
        n_train = 0 if train_counts is None else int(train_counts.get(user_id, 0))
        payloads.append(
            {
                "user_id": user_id,
                "recommended": ordered,
                "relevant": relevant.get(user_id, set()),
                "n_train": n_train,
            }
        )
    return payloads
