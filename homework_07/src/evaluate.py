"""Тестовая оценка уже зафиксированной конфигурации.

Модуль отказывается работать, пока train_als не записал selected_config.json.
Параметры здесь не перебираются.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Sequence

from pyspark.ml.recommendation import ALSModel
from pyspark.sql import functions as F

from src.io_utils import config_checksums, load_config, read_json, write_json
from src.paths import DATA, RESULTS, ROOT
from src.ranking import aggregate_ranking, history_group
from src.rating_eval import regression_summary
from src.recommend import fit_als, popularity_table, recommend_top10
from src.spark_utils import build_spark, resource_snapshot
from src.user_lists import collect_user_lists

METHOD_ORDER = ("als", "popularity", "als_with_fallback")
METHOD_MODE = {
    "als": "als",
    "popularity": "popularity",
    "als_with_fallback": "hybrid",
}


def _write_table(path, rows: list[dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def _write_top10(frame, path) -> None:
    (
        frame.select("userId", "movieId", "rank", "score")
        .repartition(4)
        .write.mode("overwrite")
        .parquet(str(path))
    )


def _group_table(payloads: list[dict], k: int, catalog_size: int, sufficient_min: int) -> dict:
    buckets: dict[str, list[dict]] = {"sufficient": [], "rare": [], "cold_start": []}
    for user in payloads:
        name = history_group(int(user["n_train"]), sufficient_min)
        buckets[name].append(user)
    report = {}
    for name, users in buckets.items():
        if not users:
            report[name] = {
                "n_users": 0,
                "metrics_applicable": False,
                "reason": "Группа пуста, поэтому P@10, R@10 и MAP@10 для неё не определены.",
            }
            continue
        stats = aggregate_ranking(users, k=k, catalog_size=catalog_size)
        stats["n_users"] = stats["n_eval_users"]
        stats["metrics_applicable"] = True
        report[name] = stats
    return report


def _titles_for(spark, movie_ids: list[int]) -> dict[int, str]:
    movies_path = DATA / "parquet" / "movies.parquet"
    if not movies_path.exists() or not movie_ids:
        return {}
    movies = spark.read.parquet(str(movies_path))
    rows = movies.filter(F.col("movieId").isin([int(movie_id) for movie_id in movie_ids])).select("movieId", "title").collect()
    return {int(row["movieId"]): row["title"] for row in rows}


def _examples(spark, model, train, test, popularity, lists_by_method, evaluation: dict) -> dict:
    k = int(evaluation["k"])
    als_lists = lists_by_method["als"]
    full_users = [user for user in als_lists if len(user["recommended"]) >= k and user["n_train"] > 0]
    full_users.sort(key=lambda user: (user["n_train"], user["user_id"]))
    known = full_users[len(full_users) // 2] if full_users else None
    known_block = None
    if known is not None:
        train_movies = [
            int(row["movieId"])
            for row in train.filter(F.col("userId") == int(known["user_id"])).select("movieId").limit(8).collect()
        ]
        recommended = list(known["recommended"])
        known_block = {
            "userId": known["user_id"],
            "n_train": known["n_train"],
            "train_movie_ids_sample": train_movies,
            "als_top10": recommended,
            "intersection_with_sampled_train_movies": sorted(set(recommended) & set(train_movies)),
            "note": "Полное пересечение со всей историей проверяется числом ниже, не только этой выборкой из восьми фильмов.",
        }
    intersection = (
        train.select("userId", "movieId")
        .join(
            spark.createDataFrame(
                [(int(user["user_id"]), int(movie_id)) for user in als_lists for movie_id in user["recommended"]],
                "userId long, movieId long",
            ),
            ["userId", "movieId"],
            "inner",
        )
        .count()
        if als_lists
        else 0
    )
    short = [user for user in als_lists if 0 < len(user["recommended"]) < k]
    empty = [user for user in als_lists if len(user["recommended"]) == 0]
    unknown_users = spark.createDataFrame([(-1,)], "userId long")
    unknown_started = time.perf_counter()
    unknown_frame = recommend_top10(
        spark,
        model,
        unknown_users,
        train,
        popularity,
        k=k,
        candidate_k=int(evaluation["candidate_k"]),
        mode="hybrid",
    )
    unknown_rows = unknown_frame.orderBy("rank").collect()
    unknown_seconds = time.perf_counter() - unknown_started
    head = popularity[:k]
    movie_ids = [int(row["movieId"]) for row in head]
    movie_ids.extend(int(row["movieId"]) for row in unknown_rows)
    if known_block is not None:
        movie_ids.extend(known_block["als_top10"])
    titles = _titles_for(spark, movie_ids)
    return {
        "known_user": known_block,
        "als_rows_that_repeat_train_history": intersection,
        "n_short_als_lists": len(short),
        "n_empty_als_lists": len(empty),
        "short_user_example": None
        if not short
        else {"userId": short[0]["user_id"], "n_train": short[0]["n_train"], "recommended": short[0]["recommended"]},
        "unknown_user": {
            "userId": -1,
            "n_recommendations": len(unknown_rows),
            "seconds": unknown_seconds,
            "list": [
                {
                    "rank": int(row["rank"]),
                    "movieId": int(row["movieId"]),
                    "score": float(row["score"]),
                    "source": row["source"],
                    "title": titles.get(int(row["movieId"])),
                }
                for row in unknown_rows
            ],
        },
        "popularity_head": [
            {
                "pop_rank": int(row["pop_rank"]),
                "movieId": int(row["movieId"]),
                "rating_count": int(row["rating_count"]),
                "avg_rating": float(row["avg_rating"]),
                "title": titles.get(int(row["movieId"])),
            }
            for row in head
        ],
        "titles_for_known_user": {}
        if known_block is None
        else {str(movie_id): titles.get(movie_id) for movie_id in known_block["als_top10"]},
    }


def run_evaluate(spark) -> dict:
    selected_path = RESULTS / "selected_config.json"
    if not selected_path.exists():
        raise SystemExit("нет results/selected_config.json: сначала python3 -m src.train_als")
    selected = read_json(selected_path)
    if selected.get("locked_before_test") is not True or selected.get("test_was_not_used") is not True:
        raise RuntimeError("конфигурация не зафиксирована до теста")
    evaluation = load_config("evaluation.json")
    als_cfg = load_config("als.json")
    k = int(evaluation["k"])
    catalog_definition = evaluation["catalog_definition"]

    train = spark.read.parquet(str(DATA / "parquet" / "train.parquet"))
    test = spark.read.parquet(str(DATA / "parquet" / "test.parquet")).persist()
    n_test = test.count()
    test_users = test.select("userId").distinct().persist()
    test_users.count()
    catalog_size = train.select("movieId").distinct().count()
    train_counts = {
        int(row["userId"]): int(row["n"])
        for row in train.groupBy("userId").agg(F.count(F.lit(1)).alias("n")).collect()
    }

    model_path = ROOT / selected["model_path"]
    refit_seconds = None
    if model_path.exists():
        model = ALSModel.load(str(model_path))
    else:
        started = time.perf_counter()
        model = fit_als(train, selected["params"], als_cfg)
        refit_seconds = time.perf_counter() - started
        model.write().overwrite().save(str(model_path))

    started = time.perf_counter()
    predictions = model.transform(test)
    regression = regression_summary(predictions, n_test)
    regression_seconds = time.perf_counter() - started

    popularity = popularity_table(train, int(evaluation["popularity_min_ratings"]))
    sufficient_min = int(evaluation["sufficient_min_train_ratings"])

    methods = {}
    lists_by_method = {}
    for name in METHOD_ORDER:
        mode = METHOD_MODE[name]
        started = time.perf_counter()
        frame = recommend_top10(
            spark,
            model,
            test_users,
            train,
            popularity,
            k=k,
            candidate_k=int(evaluation["candidate_k"]),
            mode=mode,
        )
        frame.persist()
        frame.count()
        seconds = time.perf_counter() - started
        payloads = collect_user_lists(frame, test, float(evaluation["relevance_threshold"]), train_counts)
        stats = aggregate_ranking(payloads, k=k, catalog_size=catalog_size)
        stats["top10_seconds"] = seconds
        stats["groups"] = _group_table(payloads, k, catalog_size, sufficient_min)
        methods[name] = stats
        lists_by_method[name] = payloads
        out_name = "top10.parquet" if name == "als" else f"top10_{name}.parquet"
        _write_top10(frame, RESULTS / out_name)
        frame.unpersist()

    cold_items = (
        test.select("movieId")
        .distinct()
        .join(train.select("movieId").distinct(), "movieId", "left_anti")
        .count()
    )
    n_test_movies = test.select("movieId").distinct().count()
    test_rows_cold_item = (
        test.join(train.select("movieId").distinct().withColumn("in_train", F.lit(1)), "movieId", "left")
        .filter(F.col("in_train").isNull())
        .count()
    )

    examples = _examples(spark, model, train, test, popularity, lists_by_method, evaluation)
    resources = resource_snapshot(spark, load_config("resources.json"))
    metrics = {
        "definitions": {
            "k": k,
            "relevance_threshold": evaluation["relevance_threshold"],
            "p_at_10": evaluation["p_at_10_formula"],
            "r_at_10": evaluation["r_at_10_formula"],
            "map_at_10": evaluation["map_at_10_formula"],
            "evaluation_users": evaluation["evaluation_users"],
            "catalog": catalog_definition,
            "factor_size": evaluation["factor_size_definition"],
            "rmse": "sqrt(mean((rating - prediction)^2)) по строкам тестовой части, которые coldStartStrategy=drop не отбросил.",
            "mae": "mean(|rating - prediction|) по тем же строкам, что и RMSE.",
            "dropped_fraction": "(n_rows - n_predicted) / n_rows, где n_rows — все строки тестовой части.",
            "top10_seconds": "Время получения списка первых 10 при уже обученной модели. В него не входит fit.",
            "history_groups": {
                "sufficient": f"n_train >= {sufficient_min}",
                "rare": f"1 <= n_train < {sufficient_min}",
                "cold_start": "n_train = 0, фактора пользователя нет",
            },
            "selected_config_id": selected["config_id"],
            "selected_on": "validation",
        },
        "selected_config": selected,
        "refit_seconds": refit_seconds,
        "regression_seconds": regression_seconds,
        "test_rating": regression,
        "test_cold_items": {
            "n_test_movies": n_test_movies,
            "n_test_movies_not_in_train": cold_items,
            "n_test_rows_whose_movie_is_not_in_train": test_rows_cold_item,
            "fraction_test_rows_whose_movie_is_not_in_train": test_rows_cold_item / n_test if n_test else None,
        },
        "methods": methods,
        "popularity": {
            "min_ratings": int(evaluation["popularity_min_ratings"]),
            "n_eligible_movies": len(popularity),
            "order": evaluation["popularity_order"],
        },
        "resources": resources,
        "configs_sha256": config_checksums(),
        "n_test_rows": n_test,
        "n_catalog": catalog_size,
    }
    coverage = {
        "catalog_definition": catalog_definition,
        "n_catalog": catalog_size,
        "user_coverage_definition": "n_users_with_list / n_eval_users. Пустой список в числитель не входит.",
        "list_coverage_definition": "n_users_with_full_list / n_eval_users. Полный список имеет ровно k позиций.",
        "catalog_coverage_definition": "n_movies_recommended / n_catalog. Фильм считается, если попал хотя бы в один список первых k.",
        "methods": {
            name: {
                "n_eval_users": methods[name]["n_eval_users"],
                "n_users_with_list": methods[name]["n_users_with_list"],
                "n_users_with_full_list": methods[name]["n_users_with_full_list"],
                "n_empty_lists": methods[name]["n_empty_lists"],
                "n_short_lists": methods[name]["n_short_lists"],
                "n_movies_recommended": methods[name]["n_movies_recommended"],
                "n_catalog": methods[name]["n_catalog"],
                "user_coverage": methods[name]["user_coverage"],
                "list_coverage": methods[name]["list_coverage"],
                "catalog_coverage": methods[name]["catalog_coverage"],
            }
            for name in METHOD_ORDER
        },
    }
    write_json(RESULTS / "metrics.json", metrics)
    write_json(RESULTS / "coverage.json", coverage)
    write_json(RESULTS / "examples.json", examples)

    comparison_fields = [
        "method",
        "p_at_10",
        "r_at_10",
        "map_at_10",
        "user_coverage",
        "list_coverage",
        "catalog_coverage",
        "top10_seconds",
        "n_eval_users",
        "n_users_no_relevant",
        "n_users_with_relevant",
        "n_short_lists",
        "n_empty_lists",
    ]
    _write_table(
        RESULTS / "comparison_table.csv",
        [{**{"method": name}, **{key: methods[name][key] for key in comparison_fields if key != "method"}} for name in METHOD_ORDER],
        comparison_fields,
    )
    group_rows = []
    for name in METHOD_ORDER:
        for group_name, stats in methods[name]["groups"].items():
            group_rows.append(
                {
                    "method": name,
                    "group": group_name,
                    "n_users": stats["n_users"],
                    "metrics_applicable": stats["metrics_applicable"],
                    "p_at_10": stats.get("p_at_10"),
                    "r_at_10": stats.get("r_at_10"),
                    "map_at_10": stats.get("map_at_10"),
                    "user_coverage": stats.get("user_coverage"),
                    "list_coverage": stats.get("list_coverage"),
                    "catalog_coverage": stats.get("catalog_coverage"),
                }
            )
    _write_table(
        RESULTS / "group_metrics.csv",
        group_rows,
        [
            "method",
            "group",
            "n_users",
            "metrics_applicable",
            "p_at_10",
            "r_at_10",
            "map_at_10",
            "user_coverage",
            "list_coverage",
            "catalog_coverage",
        ],
    )
    print(
        f"тест {selected['config_id']}: RMSE {regression['rmse']:.4f}, "
        f"отброшено {regression['dropped_fraction']:.4f}, "
        f"ALS P@10 {methods['als']['p_at_10']:.4f}",
        flush=True,
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Посчитать тестовые метрики зафиксированного ALS")
    parser.parse_args()
    resources = load_config("resources.json")
    spark = build_spark(resources, app_suffix="evaluate")
    try:
        run_evaluate(spark)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
