#!/usr/bin/env python3
"""Сравнивает две публикации: ключи, значения, перестановку segment_id, допуск float."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

EXAM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAM_ROOT))

from src.db import fetch_dicts

# Силуэт и SSE — суммы/средние по float64. При фиксированном seed и одном разделе
# ожидаем совпадение до машинного шума; допуск 1e-9 покрывает иное сложение Spark.
FLOAT_ATOL = 1e-9


def load_publication(run_id: str) -> dict:
    customers = fetch_dicts(
        """
        SELECT customer_id, k, segment_id, r_days, f_orders, m_rub, oct_orders, oct_revenue_rub
        FROM dm.customer_segments_hist
        WHERE run_id = %s
        ORDER BY customer_id
        """,
        (run_id,),
    )
    metrics = fetch_dicts(
        """
        SELECT k, sse, silhouette, is_selected, seed, max_iter, init_mode, n_partitions
        FROM dm.model_metrics_hist
        WHERE run_id = %s
        ORDER BY k
        """,
        (run_id,),
    )
    sizes = fetch_dicts(
        """
        SELECT k, segment_id, n_customers
        FROM dm.segment_sizes_hist
        WHERE run_id = %s
        ORDER BY k, segment_id
        """,
        (run_id,),
    )
    assignments = fetch_dicts(
        """
        SELECT k, customer_id, segment_id
        FROM dm.cluster_assignments_hist
        WHERE run_id = %s
        ORDER BY k, customer_id
        """,
        (run_id,),
    )
    return {
        "customers": customers,
        "metrics": metrics,
        "sizes": sizes,
        "assignments": assignments,
    }


def segment_mapping(left: list[dict], right: list[dict], k: int) -> dict[int, int] | None:
    """Ищет перестановку номеров: клиент слева → сегмент справа."""
    left_map = {int(row["customer_id"]): int(row["segment_id"]) for row in left if int(row["k"]) == k}
    right_map = {int(row["customer_id"]): int(row["segment_id"]) for row in right if int(row["k"]) == k}
    if set(left_map) != set(right_map):
        return None
    mapping: dict[int, int] = {}
    reverse: dict[int, int] = {}
    for customer_id, left_seg in left_map.items():
        right_seg = right_map[customer_id]
        if left_seg in mapping and mapping[left_seg] != right_seg:
            return None
        if right_seg in reverse and reverse[right_seg] != left_seg:
            return None
        mapping[left_seg] = right_seg
        reverse[right_seg] = left_seg
    return mapping


def compare(run_a: str, run_b: str) -> dict:
    a = load_publication(run_a)
    b = load_publication(run_b)
    keys_a = [int(row["customer_id"]) for row in a["customers"]]
    keys_b = [int(row["customer_id"]) for row in b["customers"]]
    value_fields = ("r_days", "f_orders", "m_rub", "oct_orders", "oct_revenue_rub", "k")
    value_mismatches = []
    by_b = {int(row["customer_id"]): row for row in b["customers"]}
    for row in a["customers"]:
        other = by_b.get(int(row["customer_id"]))
        if other is None:
            continue
        for field in value_fields:
            if int(row[field]) != int(other[field]):
                value_mismatches.append(
                    {"customer_id": int(row["customer_id"]), "field": field, "a": row[field], "b": other[field]}
                )

    maps = {}
    assignment_ok = True
    for k in (2, 4):
        mapping = segment_mapping(a["assignments"], b["assignments"], k)
        maps[str(k)] = mapping
        if mapping is None:
            assignment_ok = False

    metric_cmp = []
    metrics_ok = True
    by_k_b = {int(row["k"]): row for row in b["metrics"]}
    for row in a["metrics"]:
        other = by_k_b[int(row["k"])]
        sse_diff = abs(float(row["sse"]) - float(other["sse"]))
        sil_diff = abs(float(row["silhouette"]) - float(other["silhouette"]))
        ok = sse_diff <= FLOAT_ATOL and sil_diff <= FLOAT_ATOL and bool(row["is_selected"]) == bool(other["is_selected"])
        metrics_ok = metrics_ok and ok
        metric_cmp.append(
            {
                "k": int(row["k"]),
                "sse_a": float(row["sse"]),
                "sse_b": float(other["sse"]),
                "sse_abs_diff": sse_diff,
                "silhouette_a": float(row["silhouette"]),
                "silhouette_b": float(other["silhouette"]),
                "silhouette_abs_diff": sil_diff,
                "within_tolerance": ok,
            }
        )

    result = {
        "run_a": run_a,
        "run_b": run_b,
        "n_customers_a": len(keys_a),
        "n_customers_b": len(keys_b),
        "duplicate_keys_a": len(keys_a) - len(set(keys_a)),
        "duplicate_keys_b": len(keys_b) - len(set(keys_b)),
        "same_customer_keys": keys_a == keys_b,
        "value_mismatches": value_mismatches,
        "segment_permutation": maps,
        "assignments_equal_up_to_permutation": assignment_ok,
        "float_tolerance": FLOAT_ATOL,
        "float_tolerance_reason": (
            "SSE и силуэт считаются в float64; при seed=42, одном разделе и том же порядке строк "
            "расхождение должно быть нулевым или на уровне машинного эпсилон. Допуск 1e-9 "
            "оставляет запас на порядок сложения, но не скрывает другую модель."
        ),
        "metrics": metric_cmp,
        "metrics_ok": metrics_ok,
        "publications_equal": (
            keys_a == keys_b
            and not value_mismatches
            and assignment_ok
            and metrics_ok
            and len(keys_a) == len(set(keys_a))
            and len(keys_b) == len(set(keys_b))
        ),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-a", required=True)
    parser.add_argument("--run-b", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = compare(args.run_a, args.run_b)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    if not result["publications_equal"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
