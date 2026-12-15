"""Рисунки отчёта. Все точки берутся из уже записанных CSV и JSON."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.io_utils import read_json
from src.measurements import read_measurements
from src.paths import RESULTS

plt.rcParams["font.family"] = "DejaVu Sans"


def _save(fig, name: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=120)
    plt.close(fig)


def make_plots() -> None:
    rows = [row for row in read_measurements(RESULTS / "raw_measurements.csv") if row["status"] == "ok"]
    if not rows:
        raise RuntimeError("нет успешных строк в raw_measurements.csv")
    labels = [row["config_id"].replace("_", "\n") for row in rows]
    fig, axis = plt.subplots(figsize=(11, 4.8))
    colors = {32: "#1b4f72", 64: "#148f77", 128: "#b9770e"}
    axis.bar(range(len(rows)), [row["p_at_10"] for row in rows], color=[colors[int(row["rank"])] for row in rows])
    axis.set_xticks(range(len(rows)))
    axis.set_xticklabels(labels, fontsize=7)
    axis.set_ylabel("P@10 на проверочной части")
    axis.set_title("Сетка ALS: проверочный P@10")
    _save(fig, "validation_p_at_10.png")

    fig, axis = plt.subplots(figsize=(7.2, 5.2))
    for row in rows:
        axis.scatter(row["rmse"], row["p_at_10"], s=40, color=colors[int(row["rank"])])
        axis.annotate(row["config_id"], (row["rmse"], row["p_at_10"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    axis.set_xlabel("RMSE на проверочной части")
    axis.set_ylabel("P@10 на проверочной части")
    axis.set_title("Ошибка рейтинга и качество списка")
    _save(fig, "validation_rmse_vs_p_at_10.png")

    fig, axis = plt.subplots(figsize=(7.2, 5.0))
    for reg_param, marker in ((0.05, "o"), (0.10, "s")):
        subset = [row for row in rows if abs(float(row["regParam"]) - reg_param) < 1e-9 and int(row["maxIter"]) == 10]
        subset.sort(key=lambda row: int(row["rank"]))
        if not subset:
            continue
        axis.plot(
            [row["rank"] for row in subset],
            [row["fit_seconds"] / 60.0 for row in subset],
            marker=marker,
            label=f"fit, reg={reg_param:.2f}, iter=10",
        )
    axis.set_xlabel("rank")
    axis.set_ylabel("fit, минуты")
    axis.set_title("Время обучения при maxIter 10")
    axis.legend(fontsize=8)
    _save(fig, "validation_time_and_factors.png")

    comparison_path = RESULTS / "metrics.json"
    if not comparison_path.exists():
        return
    methods = read_json(comparison_path)["methods"]
    names = ["als", "popularity", "als_with_fallback"]
    captions = ["ALS", "Популярность", "ALS +\nрезерв"]
    fig, axis = plt.subplots(figsize=(7.5, 4.8))
    index = np.arange(len(names))
    width = 0.25
    for offset, key, label in ((-width, "p_at_10", "P@10"), (0.0, "r_at_10", "R@10"), (width, "map_at_10", "MAP@10")):
        axis.bar(index + offset, [methods[name][key] for name in names], width=width, label=label)
    axis.set_xticks(index)
    axis.set_xticklabels(captions)
    axis.set_ylabel("Тестовая метрика")
    axis.set_title("Одно и то же множество тестовых пользователей")
    axis.legend()
    _save(fig, "test_method_comparison.png")
