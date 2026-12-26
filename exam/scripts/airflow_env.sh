#!/usr/bin/env bash
# Общие переменные Airflow для локального запуска.
EXAM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export EXAM_ROOT
export AIRFLOW_HOME="$EXAM_ROOT/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$EXAM_ROOT/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__EXECUTOR=SequentialExecutor
export AIRFLOW__DATABASE__SQL_ALCHEMY_CONN="postgresql+psycopg2://${USER}@/airflow_meta?host=/var/run/postgresql"
export PYTHONPATH="$EXAM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export EXAM_PG_DSN="dbname=exam_dwh user=${USER} host=/var/run/postgresql"
# shellcheck disable=SC1091
source "$EXAM_ROOT/.venv/bin/activate"
