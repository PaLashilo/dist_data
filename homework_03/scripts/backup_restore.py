"""Логическая копия pg_dump -Fc и восстановление в отдельную базу."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import psycopg2

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "restore"
DUMP = RESULTS / "homework03.dump"

QUERIES = {
    "narrow": """
        SELECT t.zone_id, z.zone_name, t.tariff_id, tf.tariff_name,
               COUNT(*)::bigint, SUM(t.revenue_rub),
               ROUND(AVG(t.duration_min)::numeric, 2),
               ROUND(AVG(t.distance_km)::numeric, 2),
               SUM(t.overage_flag)::bigint
        FROM mart.fact_trip AS t
        JOIN mart.dim_zone AS z ON z.zone_id = t.zone_id
        JOIN mart.dim_tariff AS tf ON tf.tariff_id = t.tariff_id
        WHERE t.trip_date >= DATE '2025-01-06'
          AND t.trip_date < DATE '2025-01-13'
          AND t.zone_id = 3
        GROUP BY t.zone_id, z.zone_name, t.tariff_id, tf.tariff_name
        ORDER BY t.zone_id, t.tariff_id
    """,
    "wide": """
        SELECT t.zone_id, z.zone_name, t.tariff_id, tf.tariff_name,
               COUNT(*)::bigint, SUM(t.revenue_rub),
               ROUND(AVG(t.duration_min)::numeric, 2),
               ROUND(AVG(t.distance_km)::numeric, 2),
               SUM(t.overage_flag)::bigint
        FROM mart.fact_trip AS t
        JOIN mart.dim_zone AS z ON z.zone_id = t.zone_id
        JOIN mart.dim_tariff AS tf ON tf.tariff_id = t.tariff_id
        WHERE t.trip_date >= DATE '2025-01-01'
          AND t.trip_date < DATE '2025-04-01'
        GROUP BY t.zone_id, z.zone_name, t.tariff_id, tf.tariff_name
        ORDER BY t.zone_id, t.tariff_id
    """,
}


def run(command: list[str], output_path: Path | None = None) -> subprocess.CompletedProcess:
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    if output_path is not None:
        output_path.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    return completed


def recreate_restored() -> None:
    admin = psycopg2.connect(dbname="postgres")
    admin.autocommit = True
    with admin.cursor() as cursor:
        cursor.execute(
            """
            SELECT pg_terminate_backend(pid)
            FROM pg_stat_activity
            WHERE datname = 'homework03_restored' AND pid <> pg_backend_pid()
            """
        )
        cursor.execute("DROP DATABASE IF EXISTS homework03_restored")
        cursor.execute("CREATE DATABASE homework03_restored")
    admin.close()


def catalog(dbname: str) -> dict[str, object]:
    connection = psycopg2.connect(dbname=dbname)
    connection.autocommit = True
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT nspname FROM pg_namespace
            WHERE nspname NOT IN ('pg_catalog', 'information_schema')
              AND nspname NOT LIKE 'pg_toast%'
              AND nspname NOT LIKE 'pg_temp%'
            ORDER BY 1
            """
        )
        schemas = [row[0] for row in cursor.fetchall()]
        cursor.execute(
            """
            SELECT table_schema, table_name
            FROM information_schema.tables
            WHERE table_schema = 'mart'
            ORDER BY table_name
            """
        )
        tables = [f"{schema}.{name}" for schema, name in cursor.fetchall()]
        cursor.execute(
            """
            SELECT indexname, indexdef
            FROM pg_indexes
            WHERE schemaname = 'mart'
            ORDER BY indexname
            """
        )
        indexes = [f"{name}: {definition}" for name, definition in cursor.fetchall()]
        cursor.execute(
            """
            SELECT conrelid::regclass::text, conname, contype, pg_get_constraintdef(oid)
            FROM pg_constraint
            WHERE connamespace = 'mart'::regnamespace
            ORDER BY 1, 2
            """
        )
        constraints = [f"{rel} {name} {kind} {definition}" for rel, name, kind, definition in cursor.fetchall()]
        counts = {}
        for table in (
            "dim_zone",
            "dim_tariff",
            "dim_vehicle",
            "dim_date",
            "fact_trip",
            "fact_trip_idx",
            "fact_trip_part",
        ):
            cursor.execute(f"SELECT COUNT(*)::bigint, COUNT(DISTINCT trip_id)::bigint FROM mart.{table}" if table.startswith("fact") else f"SELECT COUNT(*)::bigint FROM mart.{table}")
            fetched = cursor.fetchone()
            if table.startswith("fact"):
                counts[table] = {"rows": int(fetched[0]), "distinct_trip_id": int(fetched[1])}
            else:
                counts[table] = {"rows": int(fetched[0])}
        cursor.execute(
            """
            SELECT COUNT(*)::bigint
            FROM mart.fact_trip
            WHERE revenue_rub IS NULL OR duration_min IS NULL
               OR distance_km IS NULL OR zone_id IS NULL OR trip_date IS NULL
            """
        )
        null_key_or_measure = int(cursor.fetchone()[0])
        digests = {}
        for name, sql in QUERIES.items():
            cursor.execute(sql)
            payload = "\n".join("|".join(str(cell) for cell in row) for row in cursor.fetchall())
            digests[name] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    connection.close()
    return {
        "schemas": schemas,
        "tables": tables,
        "indexes": indexes,
        "constraints": constraints,
        "counts": counts,
        "null_key_or_measure_on_fact": null_key_or_measure,
        "query_sha256": digests,
    }


def query_except(left_db: str, right_db: str) -> dict[str, dict[str, int]]:
    # Сравнение через dblink не требуется: выгружаем оба результата в Python.
    # Это точное совпадение строк, не count(*).
    outcome = {}
    rows = {}
    for dbname in (left_db, right_db):
        connection = psycopg2.connect(dbname=dbname)
        connection.autocommit = True
        rows[dbname] = {}
        with connection.cursor() as cursor:
            for name, sql in QUERIES.items():
                cursor.execute(sql)
                rows[dbname][name] = cursor.fetchall()
        connection.close()
    for name in QUERIES:
        left_rows = rows[left_db][name]
        right_rows = rows[right_db][name]
        outcome[name] = {
            "left_minus_right": _multiset_diff(left_rows, right_rows),
            "right_minus_left": _multiset_diff(right_rows, left_rows),
            "left_result_rows": len(left_rows),
            "right_result_rows": len(right_rows),
        }
    return outcome


def _multiset_diff(left, right) -> int:
    from collections import Counter

    left_counter = Counter(left)
    right_counter = Counter(right)
    missing = 0
    for key, count in left_counter.items():
        missing += max(0, count - right_counter.get(key, 0))
    return missing


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    if DUMP.exists():
        DUMP.unlink()
    version = run(["pg_dump", "--version"])
    started_dump = run(
        [
            "pg_dump",
            "--format=custom",
            "--no-owner",
            "--no-privileges",
            "--file",
            str(DUMP),
            "--dbname",
            "homework03",
        ]
    )
    listing = run(["pg_restore", "--list", str(DUMP)])
    (RESULTS / "pg_restore_list.txt").write_text(listing.stdout, encoding="utf-8")
    recreate_restored()
    restored = run(
        [
            "pg_restore",
            "--exit-on-error",
            "--no-owner",
            "--dbname",
            "homework03_restored",
            str(DUMP),
        ]
    )
    source = catalog("homework03")
    copy = catalog("homework03_restored")
    compared = query_except("homework03", "homework03_restored")
    digest = hashlib.sha256(DUMP.read_bytes()).hexdigest()
    report = {
        "pg_dump_version": version.stdout.strip(),
        "format": "custom (-Fc), двоичный архив pg_dump",
        "dump_command": "pg_dump --format=custom --no-owner --no-privileges --file results/restore/homework03.dump --dbname homework03",
        "restore_command": "pg_restore --exit-on-error --no-owner --dbname homework03_restored results/restore/homework03.dump",
        "dump_exit_code": started_dump.returncode,
        "restore_exit_code": restored.returncode,
        "dump_bytes": DUMP.stat().st_size,
        "dump_sha256": digest,
        "source_database_kept": "homework03",
        "restored_database": "homework03_restored",
        "schemas_equal": source["schemas"] == copy["schemas"],
        "tables_equal": source["tables"] == copy["tables"],
        "indexes_equal": source["indexes"] == copy["indexes"],
        "constraints_equal": source["constraints"] == copy["constraints"],
        "counts_equal": source["counts"] == copy["counts"],
        "query_sha256_equal": source["query_sha256"] == copy["query_sha256"],
        "null_measures_source": source["null_key_or_measure_on_fact"],
        "null_measures_restored": copy["null_key_or_measure_on_fact"],
        "query_multiset_diff": compared,
        "source_counts": source["counts"],
        "restored_counts": copy["counts"],
        "source_schemas": source["schemas"],
        "restored_schemas": copy["schemas"],
        "restored_tables": copy["tables"],
        "restored_index_count": len(copy["indexes"]),
        "restored_constraint_count": len(copy["constraints"]),
    }
    (RESULTS / "checks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        f"pg_dump: {report['pg_dump_version']}",
        f"формат: {report['format']}",
        f"команда копии: {report['dump_command']}",
        f"команда восстановления: {report['restore_command']}",
        f"код завершения pg_dump: {report['dump_exit_code']}",
        f"код завершения pg_restore: {report['restore_exit_code']}",
        f"размер файла, байт: {report['dump_bytes']}",
        f"sha256 файла: {report['dump_sha256']}",
        f"исходная база сохранена: {report['source_database_kept']}",
        f"схемы совпали: {report['schemas_equal']} {report['restored_schemas']}",
        f"таблицы совпали: {report['tables_equal']}",
        f"индексы совпали: {report['indexes_equal']} (в восстановленной: {report['restored_index_count']})",
        f"ограничения совпали: {report['constraints_equal']} (в восстановленной: {report['restored_constraint_count']})",
        f"числа строк совпали: {report['counts_equal']}",
        f"пустых мер в факте, исходная/копия: {report['null_measures_source']} / {report['null_measures_restored']}",
        f"хеши двух запросов совпали: {report['query_sha256_equal']}",
        f"разность мультимножеств запросов: {json.dumps(compared, ensure_ascii=False)}",
        "числа строк восстановленной базы:",
        json.dumps(copy["counts"], ensure_ascii=False, indent=2),
    ]
    text = "\n".join(lines) + "\n"
    (RESULTS / "checks.txt").write_text(text, encoding="utf-8")
    print(text)
    if restored.returncode != 0 or not report["counts_equal"] or not report["query_sha256_equal"]:
        raise SystemExit("восстановление не подтвердилось")
    for name, diff in compared.items():
        if diff["left_minus_right"] or diff["right_minus_left"]:
            raise SystemExit(f"результат запроса {name} после восстановления отличается")


if __name__ == "__main__":
    main()
