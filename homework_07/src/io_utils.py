"""Чтение конфигов и запись JSON. Отчёт и метрики берут числа только из этих файлов."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.paths import CONFIGS


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_config(name: str) -> dict:
    return read_json(CONFIGS / name)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_checksums() -> dict[str, str]:
    checksums = {}
    for path in sorted(CONFIGS.glob("*.json")):
        checksums[path.name] = sha256_file(path)
    return checksums
