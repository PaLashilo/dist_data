"""Загрузка витрины и сборка трёх физических вариантов с раздельным временем."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import psycopg2

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql"
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def connect(dbname: str):
    connection = psycopg2.connect(dbname=dbname)
    connection.autocommit = True
    return connection


def recreate_database() -> None:
    admin = connect("postgres")
    with admin.cursor() as cursor:
        cursor.execute(
            """
            SELECT pg_terminate_backend(pid)
            FROM pg_stat_activity
            WHERE datname IN ('homework03', 'homework03_restored')
              AND pid <> pg_backend_pid()
            """
        )
        cursor.execute("DROP DATABASE IF EXISTS homework03_restored")
        cursor.execute("DROP DATABASE IF EXISTS homework03")
        cursor.execute("CREATE DATABASE homework03")
    admin.close()


def run_sql(cursor, statement: str) -> None:
    cursor.execute(statement)


def split_steps(text: str) -> list[tuple[str, str]]:
    parts = re.split(r"(?m)^-- STEP ([a-z0-9_]+)\s*$", text)
    if len(parts) < 3:
        raise RuntimeError("в sql/03_physical_variants.sql нет шагов -- STEP")
    steps = []
    index = 1
    while index < len(parts):
        name = parts[index]
        body = parts[index + 1].strip()
        if body:
            steps.append((name, body))
        index += 2
    return steps


def copy_csv(cursor, table: str, column_list: str, path: Path) -> None:
    with path.open("r", encoding="utf-8") as handle:
        cursor.copy_expert(
            f"COPY {table} ({column_list}) FROM STDIN WITH (FORMAT csv, HEADER true)",
            handle,
        )


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    recreate_database()
    timings: dict[str, float] = {}
    connection = connect("homework03")
    with connection.cursor() as cursor:
        started = time.perf_counter()
        run_sql(cursor, (SQL / "01_schema.sql").read_text(encoding="utf-8"))
        timings["ddl_baseline_s"] = time.perf_counter() - started

        started = time.perf_counter()
        copy_csv(cursor, "mart.dim_zone", "zone_id, zone_name, city", DATA / "dim_zone.csv")
        copy_csv(
            cursor,
            "mart.dim_tariff",
            "tariff_id, tariff_name, included_minutes, minute_price_rub, fixed_fee_rub",
            DATA / "dim_tariff.csv",
        )
        copy_csv(cursor, "mart.dim_vehicle", "vehicle_id, model, vehicle_class", DATA / "dim_vehicle.csv")
        copy_csv(
            cursor,
            "mart.dim_date",
            "date_key, year, month, day, dow, is_weekend",
            DATA / "dim_date.csv",
        )
        timings["copy_dimensions_s"] = time.perf_counter() - started

        started = time.perf_counter()
        copy_csv(
            cursor,
            "mart.fact_trip",
            "trip_id, trip_date, started_at, zone_id, tariff_id, vehicle_id, "
            "revenue_rub, duration_min, distance_km, overage_flag",
            DATA / "generated" / "fact_trip.csv",
        )
        timings["copy_fact_baseline_s"] = time.perf_counter() - started

        for name, body in split_steps((SQL / "03_physical_variants.sql").read_text(encoding="utf-8")):
            started = time.perf_counter()
            run_sql(cursor, body)
            timings[f"{name}_s"] = time.perf_counter() - started

        cursor.execute("SELECT COUNT(*) FROM mart.fact_trip")
        baseline_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM mart.fact_trip_idx")
        indexed_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM mart.fact_trip_part")
        part_count = cursor.fetchone()[0]
        cursor.execute("SELECT MIN(trip_date)::text, MAX(trip_date)::text FROM mart.fact_trip")
        date_min, date_max = cursor.fetchone()
    connection.close()

    payload = {
        "timings_seconds": timings,
        "note": (
            "Время загрузки и построения индекса измерено отдельно от времени запросов. "
            "Это длительность на стороне клиента вокруг одного SQL-шага, не медиана отчёта."
        ),
        "row_counts": {
            "fact_trip": baseline_count,
            "fact_trip_idx": indexed_count,
            "fact_trip_part": part_count,
        },
        "trip_date_min": date_min,
        "trip_date_max": date_max,
    }
    (RESULTS / "load_timings.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload["row_counts"], ensure_ascii=False))
    print(json.dumps(payload["timings_seconds"], ensure_ascii=False))


if __name__ == "__main__":
    main()
