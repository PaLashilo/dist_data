"""Проверки окон дат, конфликта CSV и независимых RFM-правил без Spark."""

from __future__ import annotations

import csv
import sys
from datetime import date
from pathlib import Path

EXAM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAM_ROOT))
sys.path.insert(0, str(EXAM_ROOT / "scripts"))

from src.config import history_window, october_window
from independent_check import load_unique_orders, metrics_for_customer
from make_conflict_csv import make_conflict_csv


def test_windows_from_as_of() -> None:
    as_of = date(2026, 10, 1)
    assert history_window(as_of) == (date(2026, 7, 3), date(2026, 10, 1))
    assert october_window(as_of) == (date(2026, 10, 1), date(2026, 11, 1))


def test_r_equals_one_for_september_30() -> None:
    orders = load_unique_orders(EXAM_ROOT / "data" / "orders.csv")
    metrics = metrics_for_customer(orders, 2803, date(2026, 10, 1))
    assert metrics["last_paid_date"] == "2026-09-30"
    assert metrics["r_days"] == 1
    assert metrics["oct_orders"] >= 1


def test_customer_without_october_purchases() -> None:
    orders = load_unique_orders(EXAM_ROOT / "data" / "orders.csv")
    metrics = metrics_for_customer(orders, 4118, date(2026, 10, 1))
    assert metrics["oct_orders"] == 0
    assert metrics["oct_revenue_rub"] == 0


def test_conflict_csv_changes_first_order_amount(tmp_path: Path) -> None:
    target = tmp_path / "orders_conflict.csv"
    info = make_conflict_csv(EXAM_ROOT / "data" / "orders.csv", target)
    assert info["order_id"] == "26774"
    assert info["original_amount_rub"] == 1300
    assert info["conflict_amount_rub"] == 1301
    with target.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 42879
    assert rows[0]["order_id"] == rows[-1]["order_id"] == "26774"
    assert rows[-1]["amount_rub"] == "1301"
