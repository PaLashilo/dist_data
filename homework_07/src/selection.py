"""Выбор конфигурации ALS только по проверочным строкам журнала."""

from __future__ import annotations


def config_id(rank: int, reg_param: float, max_iter: int) -> str:
    return f"rank{rank}_reg{reg_param:.2f}_iter{max_iter}"


def total_seconds(row: dict) -> float:
    return float(row["fit_seconds"]) + float(row["transform_seconds"]) + float(row["recommend_seconds"])


def _strict_key(row: dict) -> tuple:
    """Полный порядок: выше P@10 лучше. Дальше покрытие, потом дешевле и меньше."""
    return (
        -float(row["p_at_10"]),
        -float(row["list_coverage"]),
        -float(row["user_coverage"]),
        total_seconds(row),
        int(row["factor_bytes"]),
        int(row["rank"]),
        float(row["regParam"]),
        int(row["maxIter"]),
        str(row["config_id"]),
    )


def _tie_key(row: dict) -> tuple:
    return (
        -float(row["list_coverage"]),
        -float(row["user_coverage"]),
        total_seconds(row),
        int(row["factor_bytes"]),
        int(row["rank"]),
        float(row["regParam"]),
        int(row["maxIter"]),
        str(row["config_id"]),
    )


def rank_configs(rows: list[dict]) -> list[dict]:
    successful = [row for row in rows if row.get("status", "ok") == "ok"]
    return sorted(successful, key=_strict_key)


def choose_stage2_pairs(stage1_rows: list[dict], n_pairs: int) -> list[tuple[int, float]]:
    """Два лучших сочетания rank и regParam среди запусков с maxIter стадии 1."""
    ordered = rank_configs(stage1_rows)
    pairs: list[tuple[int, float]] = []
    seen: set[tuple[int, float]] = set()
    for row in ordered:
        pair = (int(row["rank"]), float(row["regParam"]))
        if pair in seen:
            continue
        seen.add(pair)
        pairs.append(pair)
        if len(pairs) == n_pairs:
            break
    if len(pairs) < n_pairs:
        raise RuntimeError(f"для maxIter 20 нужно {n_pairs} сочетания, нашлось {len(pairs)}")
    return pairs


def choose_final(rows: list[dict], tie_epsilon: float) -> dict:
    """Максимум проверочного P@10. Внутри полосы epsilon решают покрытие и время."""
    if tie_epsilon < 0:
        raise ValueError("epsilon не может быть отрицательным")
    ordered = rank_configs(rows)
    if not ordered:
        raise RuntimeError("нет успешных запусков для выбора")
    best_p = max(float(row["p_at_10"]) for row in ordered)
    band = [row for row in ordered if float(row["p_at_10"]) >= best_p - tie_epsilon]
    winner = sorted(band, key=_tie_key)[0]
    return {
        "config_id": winner["config_id"],
        "best_p_at_10": best_p,
        "tie_epsilon": tie_epsilon,
        "band_ids": [row["config_id"] for row in sorted(band, key=_tie_key)],
        "row": winner,
    }
