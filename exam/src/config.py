"""Пути, параметры среза и подключение к PostgreSQL."""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

EXAM_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXAM_ROOT.parent
DEFAULT_CSV = EXAM_ROOT / "data" / "orders.csv"
DEFAULT_AS_OF = date(2026, 10, 1)
HISTORY_DAYS = 90
OCTOBER_DAYS = 31
EXPECTED_RAW_ROWS = 42878
EXPECTED_ODS_ROWS = 42778
EXPECTED_COHORT = 4952
K_CANDIDATES = (2, 4)
KMEANS_SEED = 42
KMEANS_MAX_ITER = 30
KMEANS_INIT_MODE = "k-means||"
KMEANS_DISTANCE = "euclidean"
N_PARTITIONS = 1
ALLOWED_STATUSES = ("paid", "cancelled")
EXPORT_MIN_DATE = date(2026, 7, 3)
EXPORT_MAX_DATE = date(2026, 10, 31)


def warehouse_dsn() -> str:
    """DSN витрины. Пароль не используется: локальный peer/trust."""
    return os.environ.get(
        "EXAM_PG_DSN",
        "dbname=exam_dwh user=ubuntu host=/var/run/postgresql",
    )


def parse_as_of(value: str | date) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def history_window(as_of: date) -> tuple[date, date]:
    """Полуинтервал истории: [as_of - 90 days, as_of)."""
    return as_of - timedelta(days=HISTORY_DAYS), as_of


def october_window(as_of: date) -> tuple[date, date]:
    """Полуинтервал октября: [as_of, as_of + 31 days)."""
    return as_of, as_of + timedelta(days=OCTOBER_DAYS)
