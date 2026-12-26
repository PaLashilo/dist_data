#!/usr/bin/env python3
"""Сохраняет статусы задач Airflow, фрагменты логов и ответы проверочного SQL."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

EXAM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAM_ROOT))

from src.db import fetch_dicts, fetch_all


def airflow_cmd(args: list[str]) -> str:
    env = os.environ.copy()
    proc = subprocess.run(
        ["airflow", *args],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    return (proc.stdout or "") + (proc.stderr or "")


def latest_log_fragment(dag_id: str, run_id: str, task_id: str, lines: int = 40) -> str:
    log_root = Path(os.environ["AIRFLOW_HOME"]) / "logs" / f"dag_id={dag_id}" / f"run_id={run_id}"
    candidates = sorted(log_root.glob(f"task_id={task_id}/*.log"))
    if not candidates:
        # Airflow 2 иногда кладёт логи иначе.
        candidates = sorted((Path(os.environ["AIRFLOW_HOME"]) / "logs").rglob(f"*{task_id}*.log"))
        candidates = [path for path in candidates if run_id in str(path)]
    if not candidates:
        return f"лог {task_id} не найден"
    text = candidates[-1].read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(text[-lines:])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--airflow-run-id", required=True)
    parser.add_argument("--warehouse-run-id", required=True)
    args = parser.parse_args()
    out = EXAM_ROOT / "results" / args.label
    out.mkdir(parents=True, exist_ok=True)

    states = airflow_cmd(
        ["tasks", "states-for-dag-run", "exam_customer_segmentation", args.airflow_run_id]
    )
    (out / "airflow_task_states.txt").write_text(states, encoding="utf-8")

    dag_state = airflow_cmd(["dags", "list-runs", "-d", "exam_customer_segmentation", "-o", "plain"])
    (out / "airflow_dag_runs.txt").write_text(dag_state, encoding="utf-8")

    fragments = []
    for task_id in (
        "start_run",
        "load_raw",
        "build_ods",
        "build_dds",
        "spark_rfm_kmeans",
        "dq_pre_publish",
        "publish_mart",
    ):
        fragments.append(f"===== {task_id} =====\n{latest_log_fragment('exam_customer_segmentation', args.airflow_run_id, task_id)}\n")
    (out / "airflow_log_fragments.txt").write_text("\n".join(fragments), encoding="utf-8")

    check_sql = (EXAM_ROOT / "sql" / "02_check_publication.sql").read_text(encoding="utf-8")
    rows = fetch_dicts(check_sql)
    (out / "check_publication.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (out / "check_publication.sql").write_text(check_sql, encoding="utf-8")

    dq = fetch_dicts(
        "SELECT check_name, violation_count, details FROM dm.dq_checks WHERE run_id = %s ORDER BY check_name",
        (args.warehouse_run_id,),
    )
    (out / "dq_checks.json").write_text(json.dumps(dq, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    run_meta = fetch_dicts("SELECT * FROM meta.pipeline_runs WHERE run_id = %s", (args.warehouse_run_id,))
    (out / "pipeline_run.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    publication = fetch_dicts("SELECT * FROM dm.publication")
    (out / "publication_pointer.json").write_text(
        json.dumps(publication, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    conflicts = fetch_dicts(
        "SELECT * FROM ods.order_conflicts WHERE run_id = %s",
        (args.warehouse_run_id,),
    )
    (out / "order_conflicts.json").write_text(
        json.dumps(conflicts, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(f"artifacts written to {out}")


if __name__ == "__main__":
    main()
