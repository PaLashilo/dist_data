"""Единый DAG: Raw → ODS → DDS → PySpark → DQ → публикация витрины."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.python import PythonOperator

EXAM_ROOT = Path(__file__).resolve().parents[1]
if str(EXAM_ROOT) not in sys.path:
    sys.path.insert(0, str(EXAM_ROOT))

from src.config import DEFAULT_AS_OF, DEFAULT_CSV
from src.pipeline import (
    build_dds,
    build_ods,
    load_raw,
    mark_run,
    publish,
    run_pre_publish_checks,
    run_spark,
    start_run,
)


def _params(context) -> tuple[str, str, str]:
    params = context["params"]
    as_of = str(params.get("as_of") or DEFAULT_AS_OF.isoformat())
    csv_path = str(params.get("csv_path") or DEFAULT_CSV)
    ti = context["ti"]
    run_id = ti.xcom_pull(task_ids="start_run")
    return as_of, csv_path, run_id


def task_start_run(**context) -> str:
    params = context["params"]
    as_of = str(params.get("as_of") or DEFAULT_AS_OF.isoformat())
    csv_path = str(params.get("csv_path") or DEFAULT_CSV)
    airflow_run = context["run_id"]
    run_id = f"{as_of}_{airflow_run}".replace(":", "").replace("+", "")
    return start_run(as_of, csv_path, run_id=run_id)


def task_load_raw(**context) -> int:
    as_of, csv_path, run_id = _params(context)
    try:
        return load_raw(run_id, as_of, csv_path)
    except Exception as exc:
        mark_run(run_id, "failed", str(exc))
        raise


def task_build_ods(**context) -> int:
    as_of, _, run_id = _params(context)
    try:
        return build_ods(run_id, as_of)
    except Exception as exc:
        mark_run(run_id, "failed", str(exc))
        raise


def task_build_dds(**context) -> int:
    as_of, _, run_id = _params(context)
    try:
        return build_dds(run_id, as_of)
    except Exception as exc:
        mark_run(run_id, "failed", str(exc))
        raise


def task_spark(**context) -> str:
    as_of, _, run_id = _params(context)
    try:
        return str(run_spark(run_id, as_of))
    except Exception as exc:
        mark_run(run_id, "failed", str(exc))
        raise


def task_dq(**context) -> None:
    as_of, _, run_id = _params(context)
    try:
        run_pre_publish_checks(run_id, as_of)
    except Exception as exc:
        mark_run(run_id, "failed", str(exc))
        raise


def task_publish(**context) -> None:
    as_of, _, run_id = _params(context)
    try:
        publish(run_id, as_of)
    except Exception as exc:
        mark_run(run_id, "failed", str(exc))
        raise


with DAG(
    dag_id="exam_customer_segmentation",
    description="Хранилище заказов и сегментация покупателей KMeans",
    start_date=datetime(2026, 10, 1),
    schedule=None,
    catchup=False,
    params={
        "as_of": Param(DEFAULT_AS_OF.isoformat(), type="string"),
        "csv_path": Param(str(DEFAULT_CSV), type="string"),
    },
    tags=["exam", "dwh", "pyspark"],
) as dag:
    start = PythonOperator(task_id="start_run", python_callable=task_start_run)
    raw = PythonOperator(task_id="load_raw", python_callable=task_load_raw)
    ods = PythonOperator(task_id="build_ods", python_callable=task_build_ods)
    dds = PythonOperator(task_id="build_dds", python_callable=task_build_dds)
    spark = PythonOperator(task_id="spark_rfm_kmeans", python_callable=task_spark)
    dq = PythonOperator(task_id="dq_pre_publish", python_callable=task_dq)
    pub = PythonOperator(task_id="publish_mart", python_callable=task_publish)

    start >> raw >> ods >> dds >> spark >> dq >> pub
