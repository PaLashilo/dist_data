"""Сетка ALS. Параметры фиксируются по проверочной части и записываются до теста.

Этот модуль читает только обучающий и проверочный parquet. Тестовую часть открывает evaluate.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from pyspark.sql import functions as F

from src.io_utils import config_checksums, load_config, read_json, write_json
from src.measurements import append_measurement, read_measurements
from src.paths import DATA, MODELS, RESULTS, ROOT
from src.ranking import aggregate_ranking
from src.rating_eval import regression_summary
from src.recommend import als_candidates, build_top10, factor_size, fit_als
from src.user_lists import collect_user_lists
from src.selection import choose_final, choose_stage2_pairs, config_id, rank_configs, total_seconds
from src.spark_utils import build_spark, resource_snapshot

METRIC_VERSION = "hw7-v1"
CHECKPOINT_DIR = Path("/tmp/spark-checkpoint-hw7")


def _clean_checkpoints() -> None:
    if not CHECKPOINT_DIR.exists():
        return
    for child in CHECKPOINT_DIR.iterdir():
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)


def _run_one(spark, train, valid, valid_users, seen_lists, spec: dict, als_cfg: dict, evaluation: dict, catalog_size: int) -> dict:
    params = {"rank": int(spec["rank"]), "regParam": float(spec["regParam"]), "maxIter": int(spec["maxIter"])}
    identifier = config_id(params["rank"], params["regParam"], params["maxIter"])
    print(f"старт {identifier}", flush=True)
    started = time.perf_counter()
    model = fit_als(train, params, als_cfg)
    fit_seconds = time.perf_counter() - started

    transform_started = time.perf_counter()
    predictions = model.transform(valid)
    regression = regression_summary(predictions, valid.count())
    transform_seconds = time.perf_counter() - transform_started

    recommend_started = time.perf_counter()
    candidates = als_candidates(model, valid_users, int(evaluation["candidate_k"]))
    top = build_top10(
        spark,
        valid_users,
        seen_lists,
        candidates,
        popularity=[],
        k=int(evaluation["k"]),
        mode="als",
    )
    top.persist()
    top.count()
    ranking = aggregate_ranking(
        collect_user_lists(top, valid, float(evaluation["relevance_threshold"])),
        k=int(evaluation["k"]),
        catalog_size=catalog_size,
    )
    recommend_seconds = time.perf_counter() - recommend_started
    factors = factor_size(model)
    model_path = MODELS / identifier
    model.write().overwrite().save(str(model_path))
    top.unpersist()
    model.userFactors.unpersist()
    model.itemFactors.unpersist()
    _clean_checkpoints()

    row = {
        "metric_version": METRIC_VERSION,
        "config_id": identifier,
        "stage": spec["stage"],
        "rank": params["rank"],
        "regParam": params["regParam"],
        "maxIter": params["maxIter"],
        "seed": int(als_cfg["seed"]),
        "implicitPrefs": False,
        "coldStartStrategy": als_cfg.get("coldStartStrategy", "drop"),
        "fit_seconds": fit_seconds,
        "transform_seconds": transform_seconds,
        "recommend_seconds": recommend_seconds,
        "total_seconds": fit_seconds + transform_seconds + recommend_seconds,
        "rmse": regression["rmse"],
        "mae": regression["mae"],
        "n_rows": regression["n_rows"],
        "n_predicted": regression["n_predicted"],
        "n_dropped": regression["n_dropped"],
        "dropped_fraction": regression["dropped_fraction"],
        "p_at_10": ranking["p_at_10"],
        "r_at_10": ranking["r_at_10"],
        "map_at_10": ranking["map_at_10"],
        "n_eval_users": ranking["n_eval_users"],
        "n_users_no_relevant": ranking["n_users_no_relevant"],
        "n_users_with_relevant": ranking["n_users_with_relevant"],
        "user_coverage": ranking["user_coverage"],
        "list_coverage": ranking["list_coverage"],
        "catalog_coverage": ranking["catalog_coverage"],
        "n_catalog": ranking["n_catalog"],
        "n_movies_recommended": ranking["n_movies_recommended"],
        "n_user_factors": factors["n_user_factors"],
        "n_item_factors": factors["n_item_factors"],
        "factor_value_count": factors["factor_value_count"],
        "factor_bytes": factors["factor_bytes"],
        "n_short_lists": ranking["n_short_lists"],
        "n_empty_lists": ranking["n_empty_lists"],
        "n_users_with_list": ranking["n_users_with_list"],
        "n_users_with_full_list": ranking["n_users_with_full_list"],
        "candidate_k": int(evaluation["candidate_k"]),
        "k": int(evaluation["k"]),
        "relevance_threshold": float(evaluation["relevance_threshold"]),
        "status": "ok",
    }
    print(
        f"готово {identifier}: fit {fit_seconds:.1f}s, transform {transform_seconds:.1f}s, "
        f"recommend {recommend_seconds:.1f}s, RMSE {row['rmse']:.4f}, P@10 {row['p_at_10']:.4f}",
        flush=True,
    )
    return row


def _extrapolation(probe_seconds: float) -> dict:
    """Грубая оценка сетки: цена итерации растёт как rank^2, потому что на каждую оценку обновляется матрица rank x rank."""

    def units(rank: int, max_iter: int, repeats: int) -> float:
        return repeats * max_iter * (rank / 32.0) ** 2

    stage1 = units(32, 10, 2) + units(64, 10, 2) + units(128, 10, 2)
    stage2_cheap = units(32, 20, 2)
    stage2_expensive = units(128, 20, 2)
    return {
        "assumes": "время fit пропорционально maxIter * (rank/32)^2 относительно пробы rank 32, maxIter 1",
        "probe_fit_seconds": probe_seconds,
        "optimistic_grid_fit_hours": probe_seconds * (stage1 + stage2_cheap) / 3600.0,
        "pessimistic_grid_fit_hours": probe_seconds * (stage1 + stage2_expensive) / 3600.0,
        "pessimistic_note": "Пессимистичная оценка считает, что оба запуска maxIter 20 достанутся rank 128.",
    }


def run_probe(spark, train, als_cfg: dict) -> dict:
    params = {"rank": 32, "regParam": 0.1, "maxIter": 1}
    started = time.perf_counter()
    model = fit_als(train, params, als_cfg)
    fit_seconds = time.perf_counter() - started
    factors = factor_size(model)
    model.userFactors.unpersist()
    model.itemFactors.unpersist()
    _clean_checkpoints()
    payload = {
        "purpose": "Оценка стоимости полной сетки до таблицы результатов. В raw_measurements.csv проба не входит.",
        "params": params,
        "seed": int(als_cfg["seed"]),
        "implicitPrefs": False,
        "fit_seconds": fit_seconds,
        "factors": factors,
        "extrapolation": _extrapolation(fit_seconds),
    }
    write_json(RESULTS / "probe.json", payload)
    hours = payload["extrapolation"]
    print(
        f"проба rank 32, maxIter 1: {fit_seconds:.1f}s. "
        f"Оценка сетки {hours['optimistic_grid_fit_hours']:.2f}–{hours['pessimistic_grid_fit_hours']:.2f} ч только на fit.",
        flush=True,
    )
    return payload


def _lock_selection(rows: list[dict], als_cfg: dict) -> dict:
    epsilon = float(als_cfg["selection"]["tie_epsilon"])
    choice = choose_final(rows, epsilon)
    ordered = rank_configs(rows)
    winner = choice["row"]
    runner_up = ordered[1] if len(ordered) > 1 else None
    stage1 = [row for row in rows if row["stage"] == "stage1" and row["status"] == "ok"]
    pairs = choose_stage2_pairs(stage1, int(als_cfg["stage2"]["n_best_rank_reg_pairs"]))
    reason = (
        f"Лучший проверочный P@10 в журнале равен {choice['best_p_at_10']:.6f}. "
        f"В полосу {epsilon} попали {', '.join(choice['band_ids'])}. "
        f"Внутри полосы выбрана {winner['config_id']}: покрытие списков {float(winner['list_coverage']):.6f}, "
        f"покрытие пользователей {float(winner['user_coverage']):.6f}, "
        f"суммарное время {total_seconds(winner):.1f} с."
    )
    if runner_up is not None:
        reason += (
            f" Следующая по строгому P@10 — {runner_up['config_id']} "
            f"с P@10 {float(runner_up['p_at_10']):.6f}."
        )
    payload = {
        "locked_before_test": True,
        "test_was_not_used": True,
        "metric_version": METRIC_VERSION,
        "config_id": winner["config_id"],
        "params": {
            "rank": int(winner["rank"]),
            "regParam": float(winner["regParam"]),
            "maxIter": int(winner["maxIter"]),
            "seed": int(winner["seed"]),
            "implicitPrefs": False,
            "coldStartStrategy": winner["coldStartStrategy"],
        },
        "validation": {
            "p_at_10": float(winner["p_at_10"]),
            "r_at_10": None if winner["r_at_10"] is None else float(winner["r_at_10"]),
            "map_at_10": None if winner["map_at_10"] is None else float(winner["map_at_10"]),
            "rmse": None if winner["rmse"] is None else float(winner["rmse"]),
            "mae": None if winner["mae"] is None else float(winner["mae"]),
            "dropped_fraction": float(winner["dropped_fraction"]),
            "user_coverage": float(winner["user_coverage"]),
            "list_coverage": float(winner["list_coverage"]),
            "catalog_coverage": None if winner["catalog_coverage"] is None else float(winner["catalog_coverage"]),
            "fit_seconds": float(winner["fit_seconds"]),
            "transform_seconds": float(winner["transform_seconds"]),
            "recommend_seconds": float(winner["recommend_seconds"]),
            "factor_bytes": int(winner["factor_bytes"]),
            "n_user_factors": int(winner["n_user_factors"]),
            "n_item_factors": int(winner["n_item_factors"]),
        },
        "runner_up_config_id": None if runner_up is None else runner_up["config_id"],
        "band_ids": choice["band_ids"],
        "tie_epsilon": epsilon,
        "stage2_pairs": [{"rank": rank, "regParam": reg} for rank, reg in pairs],
        "rule": als_cfg["selection"]["description"],
        "reason": reason,
        "model_path": str((MODELS / winner["config_id"]).relative_to(ROOT)),
        "n_runs": len([row for row in rows if row["status"] == "ok"]),
        "configs_sha256": config_checksums(),
    }
    write_json(RESULTS / "selected_config.json", payload)
    return payload


def run_grid(spark, train, valid, als_cfg: dict, evaluation: dict) -> dict:
    journal = RESULTS / "raw_measurements.csv"
    existing = read_measurements(journal)
    versions = {row["metric_version"] for row in existing}
    if versions and versions != {METRIC_VERSION}:
        raise RuntimeError(f"журнал записан версией {versions}, ожидается {METRIC_VERSION}. Удалите raw_measurements.csv или не смешивайте определения метрик.")
    done = {row["config_id"] for row in existing if row["status"] == "ok"}

    valid_cached = valid.persist()
    n_valid = valid_cached.count()
    valid_users = valid_cached.select("userId").distinct().persist()
    valid_users.count()
    seen_lists = train.groupBy("userId").agg(F.collect_set("movieId").alias("seen")).persist()
    seen_lists.count()
    catalog_size = train.select("movieId").distinct().count()
    print(f"проверочных строк {n_valid}, каталог обучающих фильмов {catalog_size}", flush=True)

    stage1 = []
    for rank in als_cfg["stage1"]["ranks"]:
        for reg_param in als_cfg["stage1"]["regParams"]:
            stage1.append({"rank": rank, "regParam": reg_param, "maxIter": als_cfg["stage1"]["maxIter"], "stage": "stage1"})

    def ensure(spec: dict) -> None:
        identifier = config_id(int(spec["rank"]), float(spec["regParam"]), int(spec["maxIter"]))
        if identifier in done:
            print(f"уже есть {identifier}, пропускаю", flush=True)
            return
        row = _run_one(spark, train, valid_cached, valid_users, seen_lists, spec, als_cfg, evaluation, catalog_size)
        append_measurement(journal, row)
        done.add(identifier)

    for spec in stage1:
        ensure(spec)

    stage1_rows = [row for row in read_measurements(journal) if row["stage"] == "stage1" and row["status"] == "ok"]
    pairs = choose_stage2_pairs(stage1_rows, int(als_cfg["stage2"]["n_best_rank_reg_pairs"]))
    print(f"сочетания для maxIter {als_cfg['stage2']['maxIter']}: {pairs}", flush=True)
    for rank, reg_param in pairs:
        ensure({"rank": rank, "regParam": reg_param, "maxIter": als_cfg["stage2"]["maxIter"], "stage": "stage2"})

    rows = read_measurements(journal)
    selection = _lock_selection(rows, als_cfg)
    write_json(RESULTS / "environment.json", resource_snapshot(spark, load_config("resources.json")))
    print(f"зафиксирована {selection['config_id']} до тестовой оценки", flush=True)
    return selection


def main() -> None:
    parser = argparse.ArgumentParser(description="Подобрать ALS по проверочному P@10")
    parser.add_argument("--probe", action="store_true", help="один fit rank 32, maxIter 1, без записи в журнал сетки")
    args = parser.parse_args()
    profile_path = RESULTS / "split_profile.json"
    if not profile_path.exists():
        raise SystemExit("нет results/split_profile.json: сначала python3 -m src.prepare")
    als_cfg = load_config("als.json")
    evaluation = load_config("evaluation.json")
    resources = load_config("resources.json")
    spark = build_spark(resources, app_suffix="probe" if args.probe else "train")
    try:
        train = spark.read.parquet(str(DATA / "parquet" / "train.parquet"))
        if args.probe:
            run_probe(spark, train, als_cfg)
            return
        valid = spark.read.parquet(str(DATA / "parquet" / "valid.parquet"))
        run_grid(spark, train, valid, als_cfg, evaluation)
        # Профиль нужен отчёту как подтверждение, что выбор сделан на этих частях.
        profile = read_json(profile_path)
        if profile.get("checks", {}).get("passed") is not True:
            raise RuntimeError("разбиение не прошло проверки, выбор параметров недействителен")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
