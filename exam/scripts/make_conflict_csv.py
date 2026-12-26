#!/usr/bin/env python3
"""Создаёт orders_conflict.csv: копия исходника плюс первая строка с суммой +1 рубль."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

EXAM_ROOT = Path(__file__).resolve().parents[1]


def make_conflict_csv(source: Path, target: Path) -> dict:
    with source.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        rows = list(reader)
    if not rows:
        raise SystemExit("пустой CSV")
    first = dict(rows[0])
    original_amount = int(first["amount_rub"])
    conflict = dict(first)
    conflict["amount_rub"] = str(original_amount + 1)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(conflict)
    return {
        "source_rows": len(rows),
        "target_rows": len(rows) + 1,
        "order_id": first["order_id"],
        "original_amount_rub": original_amount,
        "conflict_amount_rub": original_amount + 1,
        "conflict_row": conflict,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(EXAM_ROOT / "data" / "orders.csv"))
    parser.add_argument("--target", default=str(EXAM_ROOT / "data" / "orders_conflict.csv"))
    args = parser.parse_args()
    info = make_conflict_csv(Path(args.source), Path(args.target))
    print(info)


if __name__ == "__main__":
    main()
