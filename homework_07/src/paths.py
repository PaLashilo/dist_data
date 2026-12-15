"""Корневые пути сдачи. Все скрипты считают пути от каталога homework_07, а не от cwd."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"
DATA = ROOT / "data"
THIRD_PARTY = ROOT / "third_party"
MODELS = RESULTS / "models"
