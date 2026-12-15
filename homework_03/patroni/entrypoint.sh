#!/bin/bash
# Имя узла приходит из PATRONI_NAME (patroni1, patroni2, patroni3).
set -euo pipefail
if [[ -z "${PATRONI_NAME:-}" ]]; then
  echo "Нужна переменная PATRONI_NAME" >&2
  exit 1
fi
sed "s/__NAME__/${PATRONI_NAME}/g" /etc/patroni.yml.template > /tmp/patroni.yml
exec patroni /tmp/patroni.yml
