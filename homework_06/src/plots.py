"""Рисунки по сырым рядам. Подписи на русском, шрифт DejaVu содержит кириллицу."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Sans"


def save_learning_curve(history: list[dict], best_iteration: int, path: Path, title: str) -> None:
    iterations = [row["iteration"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    valid_loss = [row["validation_loss"] for row in history]
    pr_auc = [row["PR-AUC"] for row in history]

    figure, axis_loss = plt.subplots(figsize=(8.2, 4.6))
    axis_loss.plot(iterations, train_loss, marker="o", color="#1f77b4", label="Обучающая потеря")
    axis_loss.plot(iterations, valid_loss, marker="o", color="#ff7f0e", label="Проверочная потеря")
    axis_loss.set_xlabel("Итерация")
    axis_loss.set_ylabel("Полная функция потерь")
    axis_loss.axvline(best_iteration, color="#2ca02c", linestyle="--", label=f"Лучшая итерация {best_iteration}")
    axis_pr = axis_loss.twinx()
    axis_pr.plot(iterations, pr_auc, marker="s", color="#9467bd", label="PR-AUC")
    axis_pr.set_ylabel("PR-AUC")
    axis_loss.set_title(title)
    lines_left, labels_left = axis_loss.get_legend_handles_labels()
    lines_right, labels_right = axis_pr.get_legend_handles_labels()
    axis_loss.legend(lines_left + lines_right, labels_left + labels_right, loc="best", fontsize=8)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def save_bars(labels: list[str], values: list[float], path: Path, title: str, ylabel: str) -> None:
    figure, axis = plt.subplots(figsize=(max(7.5, 0.55 * len(labels) + 2), 4.4))
    positions = list(range(len(labels)))
    axis.bar(positions, values, color="#4c78a8")
    axis.set_xticks(positions, labels, rotation=35, ha="right")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)
