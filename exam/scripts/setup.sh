#!/usr/bin/env bash
# Установка окружения экзамена с нуля на Ubuntu 24.04.
set -euo pipefail

EXAM_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$EXAM_ROOT"

if ! command -v psql >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq postgresql postgresql-contrib python3-venv python3-dev libpq-dev fonts-dejavu-core
fi

if ! command -v java >/dev/null 2>&1; then
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openjdk-21-jdk-headless
fi

sudo pg_ctlcluster 16 main start || sudo service postgresql start || true
sudo -u postgres createuser -s "$USER" 2>/dev/null || true
sudo -u postgres psql -tc "SELECT 1 FROM pg_database WHERE datname='exam_dwh'" | grep -q 1 \
  || sudo -u postgres createdb exam_dwh
sudo -u postgres psql -tc "SELECT 1 FROM pg_database WHERE datname='airflow_meta'" | grep -q 1 \
  || sudo -u postgres createdb airflow_meta

python3 -m venv "$EXAM_ROOT/.venv"
# shellcheck disable=SC1091
source "$EXAM_ROOT/.venv/bin/activate"
python -m pip install -U pip wheel setuptools
python -m pip install "apache-airflow==2.11.1" \
  --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.11.1/constraints-3.12.txt"
python -m pip install -r "$EXAM_ROOT/requirements.txt"

export AIRFLOW_HOME="$EXAM_ROOT/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$EXAM_ROOT/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__EXECUTOR=SequentialExecutor
export AIRFLOW__DATABASE__SQL_ALCHEMY_CONN="postgresql+psycopg2://${USER}@/airflow_meta?host=/var/run/postgresql"
export PYTHONPATH="$EXAM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$AIRFLOW_HOME"
airflow db migrate

psql -d exam_dwh -f "$EXAM_ROOT/sql/01_schema.sql"
echo "setup complete"
