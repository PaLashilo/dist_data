"""Журнал запусков ALS. Каждая строка дописывается сразу после прогона, чтобы обрыв не стирал сетку."""

from __future__ import annotations

import csv
from pathlib import Path

FIELDS = [
    "metric_version",
    "config_id",
    "stage",
    "rank",
    "regParam",
    "maxIter",
    "seed",
    "implicitPrefs",
    "coldStartStrategy",
    "fit_seconds",
    "transform_seconds",
    "recommend_seconds",
    "total_seconds",
    "rmse",
    "mae",
    "n_rows",
    "n_predicted",
    "n_dropped",
    "dropped_fraction",
    "p_at_10",
    "r_at_10",
    "map_at_10",
    "n_eval_users",
    "n_users_no_relevant",
    "n_users_with_relevant",
    "user_coverage",
    "list_coverage",
    "catalog_coverage",
    "n_catalog",
    "n_movies_recommended",
    "n_user_factors",
    "n_item_factors",
    "factor_value_count",
    "factor_bytes",
    "n_short_lists",
    "n_empty_lists",
    "n_users_with_list",
    "n_users_with_full_list",
    "candidate_k",
    "k",
    "relevance_threshold",
    "status",
]

INT_FIELDS = {
    "rank",
    "maxIter",
    "seed",
    "n_rows",
    "n_predicted",
    "n_dropped",
    "n_eval_users",
    "n_users_no_relevant",
    "n_users_with_relevant",
    "n_catalog",
    "n_movies_recommended",
    "n_user_factors",
    "n_item_factors",
    "factor_value_count",
    "factor_bytes",
    "n_short_lists",
    "n_empty_lists",
    "n_users_with_list",
    "n_users_with_full_list",
    "candidate_k",
    "k",
}
FLOAT_FIELDS = {
    "regParam",
    "fit_seconds",
    "transform_seconds",
    "recommend_seconds",
    "total_seconds",
    "rmse",
    "mae",
    "dropped_fraction",
    "p_at_10",
    "r_at_10",
    "map_at_10",
    "user_coverage",
    "list_coverage",
    "catalog_coverage",
    "relevance_threshold",
}


def append_measurement(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({key: _format(row.get(key)) for key in FIELDS})


def read_measurements(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return [_parse(row) for row in csv.DictReader(handle)]


def _format(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.8f}"
    return str(value)


def _parse(row: dict) -> dict:
    parsed: dict = {}
    for key in FIELDS:
        raw = (row.get(key) or "").strip()
        if raw == "":
            parsed[key] = None
        elif key in INT_FIELDS:
            parsed[key] = int(float(raw))
        elif key in FLOAT_FIELDS:
            parsed[key] = float(raw)
        elif key == "implicitPrefs":
            parsed[key] = raw.lower() == "true"
        else:
            parsed[key] = raw
    return parsed
