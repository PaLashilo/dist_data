"""Контракт списка на Spark: история, ранги, повтор и неизвестный пользователь."""

from pyspark.ml.recommendation import ALS

from src.ranking import order_popular_movies
from src.recommend import build_top10, fit_als, popularity_table, recommend_top10
from src.split_rules import label_interactions
from src.split_spark import assign_splits, check_labeled_split


def _frame(spark, rows, schema):
    return spark.createDataFrame(rows, schema)


def test_estimator_uses_explicit_feedback(spark):
    als = ALS(
        rank=4,
        maxIter=2,
        regParam=0.1,
        implicitPrefs=False,
        coldStartStrategy="drop",
        seed=42,
        userCol="userId",
        itemCol="movieId",
        ratingCol="rating",
    )
    assert als.getImplicitPrefs() is False
    assert als.getColdStartStrategy() == "drop"


def test_spark_split_matches_the_python_rule_and_passes_invariants(spark):
    rows = [
        (1, 5, 4.0, 10, 1),
        (1, 2, 5.0, 10, 2),
        (2, 1, 4.0, 3, 3),
        (2, 2, 5.0, 4, 4),
        (2, 3, 3.0, 5, 5),
        (2, 4, 5.0, 6, 6),
        (2, 5, 5.0, 7, 7),
        (2, 6, 5.0, 8, 8),
        (2, 7, 5.0, 9, 9),
    ]
    raw = [
        {"userId": user, "movieId": movie, "rating": rating, "timestamp": ts, "row_id": row_id}
        for user, movie, rating, ts, row_id in rows
    ]
    frame = _frame(spark, rows, "userId long, movieId long, rating double, timestamp long, row_id long")
    labeled = assign_splits(spark, frame)
    collected = labeled.select("userId", "row_id", "split", "rn").collect()
    expected = {(row["userId"], row["row_id"]): row for row in label_interactions(raw)}
    assert len(collected) == len(raw)
    for row in collected:
        target = expected[(int(row["userId"]), int(row["row_id"]))]
        assert row["split"] == target["split"]
        assert int(row["rn"]) == target["rn"]
    checks = check_labeled_split(labeled)
    assert checks["passed"] is True
    assert checks["rows_conserved"] is True
    assert checks["users_with_train_after_valid"] == 0
    assert checks["users_with_valid_after_test"] == 0


def test_distributed_ranker_drops_seen_movies_breaks_ties_and_repeats(spark):
    users = _frame(spark, [(1,), (99,)], "userId long")
    candidates = _frame(
        spark,
        [(1, 10, 5.0), (1, 12, 4.0), (1, 3, 4.0), (1, 11, 4.0)],
        "userId long, movieId long, score double",
    )
    seen = _frame(spark, [(1, 10)], "userId long, movieId long")
    popularity = [(10, 5.0), (3, 4.0), (8, 3.0), (9, 2.5), (7, 2.0), (6, 1.5), (5, 1.0), (4, 0.5)]
    first = build_top10(spark, users, seen, candidates, popularity, k=2, mode="als").orderBy("userId", "rank").collect()
    second = build_top10(spark, users, seen, candidates, popularity, k=2, mode="als").orderBy("userId", "rank").collect()
    assert [(int(row.userId), int(row.movieId), int(row.rank)) for row in first] == [(1, 3, 1), (1, 11, 2)]
    assert [(int(row.movieId), int(row.rank), float(row.score)) for row in first] == [
        (int(row.movieId), int(row.rank), float(row.score)) for row in second
    ]
    assert all(int(row.movieId) != 10 for row in first)
    ranks = [int(row.rank) for row in first if int(row.userId) == 1]
    assert ranks == list(range(1, len(ranks) + 1))
    assert len(set(ranks)) == len(ranks)

    hybrid = build_top10(spark, users, seen, candidates, popularity, k=4, mode="hybrid").orderBy("userId", "rank").collect()
    user1 = [int(row.movieId) for row in hybrid if int(row.userId) == 1]
    unknown = [int(row.movieId) for row in hybrid if int(row.userId) == 99]
    assert user1 == [3, 11, 12, 8]
    assert 10 not in user1
    assert unknown == [10, 3, 8, 9]
    assert unknown, "неизвестный пользователь не должен получать пустой список"


def test_popularity_table_ignores_movies_below_the_threshold(spark):
    train = _frame(
        spark,
        [(1, 1, 5.0), (2, 2, 3.0), (3, 2, 3.0), (4, 3, 4.0), (5, 3, 4.0), (6, 3, 5.0)],
        "userId long, movieId long, rating double",
    )
    table = popularity_table(train, min_ratings=2)
    assert [row["movieId"] for row in table] == [3, 2]
    assert order_popular_movies(
        [{"movieId": row["movieId"], "rating_count": row["rating_count"], "avg_rating": row["avg_rating"]} for row in table],
        min_ratings=2,
    )[0]["movieId"] == 3


def test_fitted_als_hides_history_and_serves_fallback_for_an_unknown_user(spark):
    rows = []
    for user in range(1, 9):
        for movie in range(1, 13):
            if (user + movie) % 4 == 0:
                continue
            rating = 5.0 if movie <= 4 else 3.0
            rows.append((user, movie, rating, 1000 + user * 20 + movie))
    train = _frame(spark, rows, "userId long, movieId long, rating double, timestamp long")
    als_cfg = {
        "seed": 42,
        "userCol": "userId",
        "itemCol": "movieId",
        "ratingCol": "rating",
        "coldStartStrategy": "drop",
        "nonnegative": False,
        "numUserBlocks": 2,
        "numItemBlocks": 2,
        "checkpointInterval": 2,
        "intermediateStorageLevel": "MEMORY_AND_DISK",
        "finalStorageLevel": "MEMORY_AND_DISK",
    }
    model = fit_als(train, {"rank": 4, "regParam": 0.1, "maxIter": 3}, als_cfg)
    users = train.select("userId").distinct()
    popularity = popularity_table(train, min_ratings=1)
    first = recommend_top10(spark, model, users, train, popularity, k=10, candidate_k=20, mode="als")
    second = recommend_top10(spark, model, users, train, popularity, k=10, candidate_k=20, mode="als")
    left = [(int(row.userId), int(row.rank), int(row.movieId)) for row in first.orderBy("userId", "rank").collect()]
    right = [(int(row.userId), int(row.rank), int(row.movieId)) for row in second.orderBy("userId", "rank").collect()]
    assert left == right
    assert left
    seen = {(int(row.userId), int(row.movieId)) for row in train.select("userId", "movieId").collect()}
    assert not any((user_id, movie_id) in seen for user_id, _rank, movie_id in left)
    by_user: dict[int, list[int]] = {}
    for user_id, rank, _movie in left:
        by_user.setdefault(user_id, []).append(rank)
    for ranks in by_user.values():
        assert ranks == list(range(1, len(ranks) + 1))
        assert len(ranks) <= 10

    unknown_users = spark.createDataFrame([(-1,)], "userId long")
    fallback = recommend_top10(
        spark, model, unknown_users, train, popularity, k=10, candidate_k=20, mode="hybrid"
    ).orderBy("rank").collect()
    assert len(fallback) == 10
    assert [int(row.movieId) for row in fallback] == [int(row["movieId"]) for row in popularity[:10]]
    assert all(row.source == "popularity" for row in fallback)
