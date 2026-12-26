#!/usr/bin/env python3
"""Собирает графики и PDF отчёта по фактическим артефактам прогона."""

from __future__ import annotations

import json
from pathlib import Path

import markdown
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from weasyprint import HTML

EXAM_ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def build_figures(summary: dict) -> None:
    figures = EXAM_ROOT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    models = summary["models"]
    profiles = summary["profiles"]
    october = summary["october"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ks = [str(m["k"]) for m in models]
    axes[0].bar(ks, [m["sse"] for m in models], color=["#4c78a8", "#f58518"])
    axes[0].set_title("SSE: меньше кластеров — обычно больше сумма квадратов")
    axes[0].set_xlabel("k")
    axes[1].bar(ks, [m["silhouette"] for m in models], color=["#4c78a8", "#f58518"])
    axes[1].set_title("Средний силуэт Spark, squaredEuclidean")
    axes[1].set_xlabel("k")
    fig.tight_layout()
    fig.savefig(figures / "model_comparison.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [f"{row['segment_id']}: {row['name']}" for row in profiles]
    ax.bar(labels, [row["n_customers"] for row in profiles], color="#4c78a8")
    ax.set_title("Размеры сегментов выбранной модели k=2")
    ax.set_ylabel("клиенты")
    fig.tight_layout()
    fig.savefig(figures / "segment_sizes.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    x = range(len(october))
    ax.bar([i - 0.2 for i in x], [row["return_share"] for row in october], width=0.4, label="доля вернувшихся")
    ax2 = ax.twinx()
    ax2.bar(
        [i + 0.2 for i in x],
        [row["oct_revenue_per_customer"] for row in october],
        width=0.4,
        color="#f58518",
        label="выручка на клиента",
    )
    ax.set_xticks(list(x), [str(row["segment_id"]) for row in october])
    ax.set_xlabel("segment_id")
    ax.set_ylabel("доля вернувшихся")
    ax2.set_ylabel("октябрьская выручка на клиента, руб.")
    ax.set_title("Октябрь: возврат и выручка на клиента")
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, loc="upper right")
    fig.tight_layout()
    fig.savefig(figures / "october_behavior.png", dpi=140)
    plt.close(fig)


def build_pdf() -> None:
    report_md = (EXAM_ROOT / "report_exam.md").read_text(encoding="utf-8")
    body = markdown.markdown(report_md, extensions=["tables", "fenced_code"])
    html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8"/>
  <style>
    @page {{ size: A4; margin: 16mm 14mm; }}
    body {{ font-family: "DejaVu Sans", sans-serif; font-size: 11px; line-height: 1.45; color: #1f2a44; }}
    h1 {{ font-size: 20px; }}
    h2 {{ font-size: 15px; margin-top: 18px; }}
    h3 {{ font-size: 13px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 8px 0 12px; }}
    th, td {{ border: 1px solid #c5c1b7; padding: 4px 6px; text-align: left; }}
    th {{ background: #f0ebe3; }}
    img {{ max-width: 100%; }}
    code {{ font-size: 10px; }}
    pre {{ background: #f7f4ee; padding: 8px; white-space: pre-wrap; }}
  </style>
</head>
<body>
{body}
</body>
</html>
"""
    HTML(string=html, base_url=str(EXAM_ROOT)).write_pdf(EXAM_ROOT / "report_exam.pdf")


def main() -> None:
    summary = load_json(EXAM_ROOT / "results" / "summary.json")
    build_figures(summary)
    build_pdf()
    print("wrote figures and report_exam.pdf")


if __name__ == "__main__":
    main()
