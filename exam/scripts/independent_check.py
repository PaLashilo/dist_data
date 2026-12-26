#!/usr/bin/env python3
"""Независимый пересчёт R, F, M и октября прямо по orders.csv, без PostgreSQL и Spark."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import date, timedelta
from pathlib import Path

EXAM_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CUSTOMERS = (2803, 4118, 4)


def load_unique_orders(path: Path) -> dict[str, dict]:
    unique: dict[str, dict] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            unique[row["order_id"]] = row
    return unique


def metrics_for_customer(orders: dict[str, dict], customer_id: int, as_of: date) -> dict:
    hist_start = as_of - timedelta(days=90)
    oct_end = as_of + timedelta(days=31)
    paid_hist = []
    paid_oct = []
    for row in orders.values():
        if int(row["customer_id"]) != customer_id or row["status"] != "paid":
            continue
        order_date = date.fromisoformat(row["order_date"])
        amount = int(row["amount_rub"])
        if hist_start <= order_date < as_of:
            paid_hist.append((order_date, amount))
        if as_of <= order_date < oct_end:
            paid_oct.append(amount)
    if not paid_hist:
        raise SystemExit(f"клиент {customer_id} не входит в когорту")
    last_paid = max(item[0] for item in paid_hist)
    return {
        "customer_id": customer_id,
        "r_days": (as_of - last_paid).days,
        "f_orders": len(paid_hist),
        "m_rub": sum(item[1] for item in paid_hist),
        "oct_orders": len(paid_oct),
        "oct_revenue_rub": sum(paid_oct),
        "last_paid_date": last_paid.isoformat(),
        "in_cohort": True,
    }


def cohort_size(orders: dict[str, dict], as_of: date) -> int:
    hist_start = as_of - timedelta(days=90)
    customers = set()
    for row in orders.values():
        if row["status"] != "paid":
            continue
        order_date = date.fromisoformat(row["order_date"])
        if hist_start <= order_date < as_of:
            customers.add(int(row["customer_id"]))
    return len(customers)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(EXAM_ROOT / "data" / "orders.csv"))
    parser.add_argument("--as-of", default="2026-10-01")
    parser.add_argument("--customers", nargs="+", type=int, default=list(DEFAULT_CUSTOMERS))
    parser.add_argument("--out", default=str(EXAM_ROOT / "results" / "run1" / "independent_check.json"))
    args = parser.parse_args()
    as_of = date.fromisoformat(args.as_of)
    orders = load_unique_orders(Path(args.csv))
    payload = {
        "as_of": as_of.isoformat(),
        "history_window": [(as_of - timedelta(days=90)).isoformat(), as_of.isoformat()],
        "october_window": [as_of.isoformat(), (as_of + timedelta(days=31)).isoformat()],
        "ods_unique_orders": len(orders),
        "cohort_size": cohort_size(orders, as_of),
        "customers": [metrics_for_customer(orders, cid, as_of) for cid in args.customers],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
