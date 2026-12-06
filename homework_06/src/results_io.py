"""Запись JSON и сырых замеров. Числа не округляются: округление делает только отчёт."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

RAW_COLUMNS = [
    "timestamp",
    "model",
    "phase",
    "config_id",
    "repeat",
    "seconds",
    "learning_rate",
    "l2",
    "num_trees",
    "max_depth",
    "max_bins",
    "feature_subset_strategy",
    "subsampling_rate",
    "pr_auc",
    "roc_auc",
    "log_loss",
    "precision",
    "recall",
    "threshold",
    "split",
    "n_rows",
    "partitions",
    "workers",
    "cores",
    "driver_memory_mb",
    "stop_reason",
    "notes",
]


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(key): to_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return str(obj)


def read_json(path: Path | str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path | str, payload) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(to_jsonable(payload), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(destination)


def append_measurements(path: Path | str, rows: list[dict]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_header = not destination.exists() or destination.stat().st_size == 0
    with destination.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_COLUMNS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in RAW_COLUMNS})
