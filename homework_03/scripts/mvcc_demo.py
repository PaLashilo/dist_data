"""Две сессии: видимость незафиксированной строки и ожидание блокировки.

Уровень изоляции обеих сессий — READ COMMITTED, уровень PostgreSQL по умолчанию.
Обе транзакции в каждом опыте завершаются, висящих idle in transaction не остаётся.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import psycopg2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mvcc"


def connect():
    connection = psycopg2.connect(dbname="homework03")
    connection.autocommit = False
    return connection


def fetch_all(cursor, sql: str, args=None):
    cursor.execute(sql, args)
    columns = [desc[0] for desc in cursor.description] if cursor.description else []
    rows = cursor.fetchall()
    return columns, rows


def format_table(columns, rows) -> str:
    if not columns:
        return "(нет результата)"
    lines = [" | ".join(columns)]
    for row in rows:
        lines.append(" | ".join("" if value is None else str(value) for value in row))
    return "\n".join(lines)


class Log:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def add(self, title: str, body: str) -> None:
        self.parts.append(f"## {title}\n{body.rstrip()}\n")

    def text(self) -> str:
        return "\n".join(self.parts)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log = Log()
    setup = psycopg2.connect(dbname="homework03")
    setup.autocommit = True
    with setup.cursor() as cursor:
        cursor.execute("DROP SCHEMA IF EXISTS demo CASCADE")
        cursor.execute("CREATE SCHEMA demo")
        cursor.execute(
            """
            CREATE TABLE demo.session_probe (
                id integer PRIMARY KEY,
                label text NOT NULL,
                amount_rub numeric(12, 2) NOT NULL
            )
            """
        )
        cursor.execute(
            "INSERT INTO demo.session_probe (id, label, amount_rub) VALUES (1, 'исходная', 100.00)"
        )
    setup.close()

    session_a = connect()
    session_b = connect()
    observer = psycopg2.connect(dbname="homework03")
    observer.autocommit = True
    cur_a = session_a.cursor()
    cur_b = session_b.cursor()
    cur_a.execute("BEGIN ISOLATION LEVEL READ COMMITTED")
    cur_b.execute("BEGIN ISOLATION LEVEL READ COMMITTED")
    cur_a.execute("SHOW transaction_isolation")
    cur_b.execute("SHOW transaction_isolation")
    log.add(
        "Уровень изоляции",
        f"сессия A: {cur_a.fetchone()[0]}\nсессия B: {cur_b.fetchone()[0]}",
    )
    cur_a.execute(
        """
        UPDATE demo.session_probe
        SET label = 'ещё не зафиксировано', amount_rub = 777.00
        WHERE id = 1
        """
    )
    columns, rows = fetch_all(
        cur_b,
        """
        SELECT id, label, amount_rub, xmin::text, xmax::text
        FROM demo.session_probe
        WHERE id = 1
        """,
    )
    log.add("Сессия B читает, пока транзакция A не завершена", format_table(columns, rows))
    session_a.commit()
    columns, rows = fetch_all(
        cur_b,
        """
        SELECT id, label, amount_rub, xmin::text, xmax::text
        FROM demo.session_probe
        WHERE id = 1
        """,
    )
    log.add("Сессия B читает ту же строку после COMMIT сессии A", format_table(columns, rows))
    session_b.commit()
    log.add("Завершение опыта видимости", "COMMIT выполнен в сессии A и в сессии B.")

    # Второй опыт. A держит изменённую строку, B пытается изменить её же.
    session_a = connect()
    session_b = connect()
    cur_a = session_a.cursor()
    cur_b = session_b.cursor()
    cur_a.execute("BEGIN ISOLATION LEVEL READ COMMITTED")
    cur_b.execute("BEGIN ISOLATION LEVEL READ COMMITTED")
    cur_a.execute(
        """
        UPDATE demo.session_probe
        SET label = 'держит блокировку', amount_rub = 501.00
        WHERE id = 1
        """
    )
    holder: dict[str, object] = {}

    def blocked_update() -> None:
        try:
            cur_b.execute(
                """
                UPDATE demo.session_probe
                SET label = 'вторая сессия дождалась', amount_rub = 888.00
                WHERE id = 1
                """
            )
            holder["updated"] = True
        except Exception as exc:  # noqa: BLE001 — в протокол нужен любой отказ драйвера
            holder["error"] = repr(exc)

    worker = threading.Thread(target=blocked_update)
    worker.start()
    time.sleep(1.5)
    with observer.cursor() as cursor:
        columns, rows = fetch_all(
            cursor,
            """
            SELECT pid, state, wait_event_type, wait_event, pg_blocking_pids(pid) AS blocked_by,
                   left(query, 180) AS query
            FROM pg_stat_activity
            WHERE datname = 'homework03'
              AND pid <> pg_backend_pid()
              AND state <> 'idle'
            ORDER BY pid
            """,
        )
        log.add("Ожидающая сессия в pg_stat_activity", format_table(columns, rows))
        columns, rows = fetch_all(
            cursor,
            """
            SELECT a.pid, l.locktype, l.mode, l.granted, l.relation::regclass::text AS relation
            FROM pg_locks AS l
            JOIN pg_stat_activity AS a ON a.pid = l.pid
            WHERE a.datname = 'homework03'
              AND a.pid <> pg_backend_pid()
              AND a.state <> 'idle'
            ORDER BY a.pid, l.granted, l.locktype, l.mode
            """,
        )
        log.add("pg_locks этих сессий", format_table(columns, rows))
    session_a.commit()
    worker.join(timeout=20)
    if worker.is_alive():
        raise RuntimeError("сессия B не дождалась блокировки за 20 секунд")
    log.add("Сессия B после снятия ожидания", str(holder))
    columns, rows = fetch_all(
        cur_b,
        "SELECT id, label, amount_rub FROM demo.session_probe WHERE id = 1",
    )
    log.add("Сессия B видит свою ещё не зафиксированную правку", format_table(columns, rows))
    with observer.cursor() as cursor:
        columns, rows = fetch_all(
            cursor,
            "SELECT id, label, amount_rub FROM demo.session_probe WHERE id = 1",
        )
    log.add(
        "Третье соединение до COMMIT сессии B всё ещё видит зафиксированное значение A",
        format_table(columns, rows),
    )
    session_b.commit()
    with observer.cursor() as cursor:
        columns, rows = fetch_all(
            cursor,
            "SELECT id, label, amount_rub FROM demo.session_probe WHERE id = 1",
        )
        log.add("После COMMIT сессии B", format_table(columns, rows))
        cursor.execute(
            """
            SELECT COUNT(*)
            FROM pg_stat_activity
            WHERE datname = 'homework03'
              AND state LIKE 'idle in transaction%'
            """
        )
        hanging = cursor.fetchone()[0]
    session_a.close()
    session_b.close()
    observer.close()
    log.add("Незавершённых транзакций в homework03", str(hanging))
    text = log.text()
    (OUT / "transcript.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
