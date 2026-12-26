#!/usr/bin/env python3
"""SQL-эксперимент: VIEW без индекса vs материализованный снимок с покрывающим индексом."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

EXAM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAM_ROOT))

from src.db import connect, execute_sql_file, fetch_all


def run_query(sql: str) -> list[tuple]:
    return fetch_all(sql)


def explain(sql: str) -> str:
    rows = fetch_all("EXPLAIN (ANALYZE, BUFFERS, FORMAT TEXT) " + sql)
    return "\n".join(row[0] for row in rows)


def timed_explain(sql: str) -> tuple[str, float]:
    plan = explain(sql)
    exec_ms = None
    for line in plan.splitlines():
        if line.startswith("Execution Time:"):
            exec_ms = float(line.split(":")[1].strip().split()[0])
    if exec_ms is None:
        raise RuntimeError("в плане нет Execution Time")
    return plan, exec_ms


def main() -> None:
    out_dir = EXAM_ROOT / "results" / "sql_experiment"
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_sql = (EXAM_ROOT / "sql" / "05_explain_baseline.sql").read_text(encoding="utf-8")
    indexed_sql = (EXAM_ROOT / "sql" / "06_explain_indexed.sql").read_text(encoding="utf-8")

    execute_sql_file(EXAM_ROOT / "sql" / "07_index_variant.sql")

    baseline_answer = run_query(baseline_sql)
    indexed_answer = run_query(indexed_sql)
    answers_equal = baseline_answer == indexed_answer

    # Прогрев: по одному выполнению каждого варианта, планы не сохраняем.
    explain(baseline_sql)
    explain(indexed_sql)

    baseline_times = []
    indexed_times = []
    for i in range(1, 4):
        plan, ms = timed_explain(baseline_sql)
        (out_dir / f"baseline_explain_{i}.txt").write_text(plan + "\n", encoding="utf-8")
        baseline_times.append(ms)
        plan, ms = timed_explain(indexed_sql)
        (out_dir / f"indexed_explain_{i}.txt").write_text(plan + "\n", encoding="utf-8")
        indexed_times.append(ms)

    summary = {
        "baseline": {
            "variant": "VIEW dm.customer_segments без отдельного покрывающего индекса",
            "times_ms": baseline_times,
            "median_ms": statistics.median(baseline_times),
        },
        "indexed": {
            "variant": "таблица dm.customer_segments_pub + индекс (as_of, segment_id) INCLUDE (...)",
            "times_ms": indexed_times,
            "median_ms": statistics.median(indexed_times),
        },
        "answers_equal": answers_equal,
        "baseline_answer": [list(map(_jsonable, row)) for row in baseline_answer],
        "indexed_answer": [list(map(_jsonable, row)) for row in indexed_answer],
        "expected_effect": (
            "VIEW читает историю публикаций и соединяет её с указателем; "
            "снимок pub хранит только текущий срез, покрывающий индекс даёт Index Only Scan "
            "и меньше блоков shared hit/read. Ускорение не обязательно, равенство ответа обязательно."
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not answers_equal:
        raise SystemExit("ответы вариантов разошлись")


def _jsonable(value):
    if hasattr(value, "as_integer_ratio"):
        return float(value)
    return value


if __name__ == "__main__":
    main()
