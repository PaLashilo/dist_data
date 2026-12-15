"""Полный прогон: генерация, измерения, копия, MVCC, Patroni, снимки."""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "results"


def capture(command: list[str]) -> str:
    completed = subprocess.run(command, check=False, text=True, capture_output=True)
    return f"$ {' '.join(command)}\nexit={completed.returncode}\n{completed.stdout}{completed.stderr}\n"


def environment() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    parts = [
        capture(["uname", "-a"]),
        capture(["nproc"]),
        capture(["free", "-h"]),
        capture(["psql", "--version"]),
        capture(["pg_dump", "--version"]),
        capture(["patroni", "--version"]),
        capture(["etcd", "--version"]),
        capture([sys.executable, "--version"]),
        capture(["python3", "-c", "import numpy,psycopg2,PIL; print('numpy', numpy.__version__); print('psycopg2', psycopg2.__version__); print('PIL', PIL.__version__)"]),
        f"platform={platform.platform()}\n",
        "Docker: команда docker в PATH этой среды отсутствует, кластер Patroni запущен локальными процессами.\n",
    ]
    (RESULTS / "environment.txt").write_text("".join(parts), encoding="utf-8")


def run_step(name: str) -> None:
    print(f"=== {name} ===", flush=True)
    subprocess.run([sys.executable, str(SCRIPTS / name)], check=True)


def main() -> None:
    environment()
    run_step("generate_mart.py")
    run_step("load_mart.py")
    run_step("bench.py")
    run_step("backup_restore.py")
    run_step("mvcc_demo.py")
    run_step("patroni_demo.py")
    run_step("render_screenshots.py")
    print("Готово. Числа лежат в homework_03/results, снимки в homework_03/screenshots.")


if __name__ == "__main__":
    main()
