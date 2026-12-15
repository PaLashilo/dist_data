#!/usr/bin/env bash
# Останавливает etcd и узлы Patroni этого стенда и не удаляет их каталоги данных.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PID_FILE="$ROOT/runtime/patroni/pids.json"
if [[ ! -f "$PID_FILE" ]]; then
  echo "Файл $PID_FILE не найден: кластер этим скриптом не запускался."
  exit 0
fi
python3 - <<PY
import json, os, signal
from pathlib import Path
payload = json.loads(Path("$PID_FILE").read_text())
for pid in payload.get("pids", []):
    try:
        os.kill(pid, signal.SIGTERM)
        print(f"SIGTERM {pid}")
    except ProcessLookupError:
        print(f"уже нет {pid}")
PY
echo "Процессы остановлены. Данные Patroni оставлены в $ROOT/runtime/patroni/data"
echo "База измерений homework03 на локальном PostgreSQL этим скриптом не удаляется."
echo "Остановить и её, сохранив файлы кластера: sudo pg_ctlcluster 16 main stop"
