"""Запись счётчиков нарушений качества."""

from __future__ import annotations

from src.db import connect


class DataQualityError(RuntimeError):
    """Нарушение правила качества: публикацию выполнять нельзя."""


def record_check(
    run_id: str,
    as_of: str,
    check_name: str,
    violation_count: int,
    details: str | None = None,
) -> None:
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO dm.dq_checks (run_id, as_of, check_name, violation_count, details)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (run_id, check_name) DO UPDATE
                SET violation_count = EXCLUDED.violation_count,
                    details = EXCLUDED.details,
                    checked_at = now()
                """,
                (run_id, as_of, check_name, violation_count, details),
            )


def fail_if_violations(run_id: str, check_name: str, violation_count: int, details: str) -> None:
    if violation_count > 0:
        raise DataQualityError(
            f"{check_name}: нарушений {violation_count}. {details}"
        )
