"""Выбор конфигурации смотрит только на переданные проверочные строки."""

from pathlib import Path

from src.selection import choose_final, choose_stage2_pairs, config_id, rank_configs


def _row(config, p_at_10, list_coverage=1.0, user_coverage=1.0, fit=10.0, rank=32, reg=0.05, max_iter=10, stage="stage1"):
    return {
        "config_id": config,
        "status": "ok",
        "stage": stage,
        "rank": rank,
        "regParam": reg,
        "maxIter": max_iter,
        "p_at_10": p_at_10,
        "list_coverage": list_coverage,
        "user_coverage": user_coverage,
        "fit_seconds": fit,
        "transform_seconds": 1.0,
        "recommend_seconds": 1.0,
        "factor_bytes": rank * 100,
    }


def test_config_id_formats_regularization_with_two_decimals():
    assert config_id(32, 0.05, 10) == "rank32_reg0.05_iter10"
    assert config_id(64, 0.1, 20) == "rank64_reg0.10_iter20"


def test_final_choice_uses_p_at_10_and_breaks_ties_inside_epsilon():
    clear_winner = _row("best", 0.20, list_coverage=0.1, fit=100.0)
    close_but_covered = _row("covered", 0.1995, list_coverage=0.9, fit=5.0)
    far = _row("far", 0.10, list_coverage=1.0, fit=1.0)
    choice = choose_final([far, clear_winner, close_but_covered], tie_epsilon=0.001)
    assert choice["config_id"] == "covered"
    assert choice["band_ids"][0] == "covered"
    strict = choose_final([far, clear_winner, close_but_covered], tie_epsilon=0.0)
    assert strict["config_id"] == "best"
    # Разрыв больше epsilon не отдаёт победу более быстрому запуску.
    outside = choose_final(
        [_row("slow", 0.30, fit=50.0), _row("fast", 0.28, fit=1.0)],
        tie_epsilon=0.001,
    )
    assert outside["config_id"] == "slow"


def test_stage2_takes_two_best_rank_regularization_pairs():
    rows = [
        _row("a", 0.11, rank=32, reg=0.05),
        _row("b", 0.15, rank=32, reg=0.10),
        _row("c", 0.14, rank=64, reg=0.05),
        _row("d", 0.13, rank=64, reg=0.10),
        _row("e", 0.12, rank=128, reg=0.05),
        _row("f", 0.10, rank=128, reg=0.10),
    ]
    pairs = choose_stage2_pairs(rows, 2)
    assert pairs == [(32, 0.10), (64, 0.05)]
    assert [row["config_id"] for row in rank_configs(rows)[:2]] == ["b", "c"]


def test_train_module_does_not_name_the_test_parquet():
    source = (Path(__file__).resolve().parents[1] / "src" / "train_als.py").read_text(encoding="utf-8")
    assert "test.parquet" not in source
