"""Планы, пять повторов и проверка, что три физические организации дают один ответ."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
import time
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import psycopg2

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
PLANS = RESULTS / "plans"

VARIANTS = ("fact_trip", "fact_trip_idx", "fact_trip_part")
QUERY_NAMES = ("narrow", "wide")
REPEATS = 5
CENT = Decimal("0.01")


def load_queries() -> dict[str, str]:
    text = (SQL / "04_queries.sql").read_text(encoding="utf-8")
    found = dict(re.findall(r"(?ms)^-- QUERY (\w+)\n(.*?)-- END QUERY\n?", text))
    if set(found) != set(QUERY_NAMES):
        raise RuntimeError(f"ожидались запросы {QUERY_NAMES}, в файле {sorted(found)}")
    return {name: body.strip().rstrip(";") for name, body in found.items()}


def query_for(template: str, fact: str) -> str:
    return template.replace("mart.__FACT__", f"mart.{fact}")


def connect():
    connection = psycopg2.connect(dbname="homework03")
    connection.autocommit = True
    return connection


def apply_session(cursor) -> dict[str, str]:
    # jit выключен одинаково для всех вариантов, чтобы повтор измерял план,
    # а не компиляцию LLVM. Последовательное чтение не отключается.
    cursor.execute("SET jit = off")
    cursor.execute("SET enable_seqscan = on")
    cursor.execute("SET enable_indexscan = on")
    cursor.execute("SET enable_indexonlyscan = on")
    cursor.execute("SET enable_bitmapscan = on")
    cursor.execute("SET enable_partition_pruning = on")
    names = (
        "server_version",
        "shared_buffers",
        "work_mem",
        "maintenance_work_mem",
        "effective_cache_size",
        "random_page_cost",
        "seq_page_cost",
        "cpu_tuple_cost",
        "max_parallel_workers_per_gather",
        "max_parallel_workers",
        "jit",
        "enable_seqscan",
        "enable_indexscan",
        "enable_bitmapscan",
        "enable_partition_pruning",
        "TimeZone",
    )
    settings = {}
    for name in names:
        cursor.execute(f"SHOW {name}")
        settings[name] = cursor.fetchone()[0]
    return settings


def parse_plan(text: str) -> dict[str, object]:
    execution = re.findall(r"^Execution Time: ([0-9.]+) ms", text, flags=re.M)
    planning = re.findall(r"^Planning Time: ([0-9.]+) ms", text, flags=re.M)
    if len(execution) != 1 or len(planning) != 1:
        raise RuntimeError("в плане должно быть ровно одно Planning Time и одно Execution Time")
    costs = re.findall(r"cost=([0-9.]+)\.\.([0-9.]+)", text)
    scan_lines = [
        line.strip()
        for line in text.splitlines()
        if re.search(r"Seq Scan|Index Scan|Index Only Scan|Bitmap|Append|Partition", line)
    ]
    partitions = sorted(set(re.findall(r"fact_trip_part_2025_\d\d", text)))
    removed = re.findall(r"Subplans Removed: (\d+)", text)
    return {
        "execution_ms": float(execution[0]),
        "planning_ms": float(planning[0]),
        "top_cost_startup": float(costs[0][0]) if costs else None,
        "top_cost_total": float(costs[0][1]) if costs else None,
        "scan_lines": scan_lines,
        "partitions_in_plan": partitions,
        "subplans_removed": int(removed[0]) if removed else None,
    }


def fetch_explain(cursor, sql: str) -> tuple[str, dict[str, object]]:
    cursor.execute("EXPLAIN (ANALYZE, BUFFERS) " + sql)
    text = "\n".join(row[0] for row in cursor.fetchall()) + "\n"
    return text, parse_plan(text)


def run_client(cursor, sql: str):
    started = time.perf_counter()
    cursor.execute(sql)
    rows = cursor.fetchall()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return rows, elapsed_ms


def canonical_rows(rows) -> str:
    lines = []
    for row in rows:
        cells = []
        for value in row:
            if isinstance(value, Decimal):
                cells.append(f"{value.quantize(CENT)}")
            else:
                cells.append(str(value))
        lines.append("|".join(cells))
    return "\n".join(lines)


def load_dim_names() -> tuple[dict[int, str], dict[int, str]]:
    zones = {}
    with (DATA / "dim_zone.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            zones[int(row["zone_id"])] = row["zone_name"]
    tariffs = {}
    with (DATA / "dim_tariff.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            tariffs[int(row["tariff_id"])] = row["tariff_name"]
    return zones, tariffs


def independent_from_csv() -> dict[str, list[tuple]]:
    """Тот же отчёт, посчитанный по CSV, без PostgreSQL."""
    zones, tariffs = load_dim_names()
    buckets = {
        "narrow": defaultdict(lambda: [0, Decimal(0), 0, Decimal(0), 0]),
        "wide": defaultdict(lambda: [0, Decimal(0), 0, Decimal(0), 0]),
    }
    with (DATA / "generated" / "fact_trip.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            trip_date = row["trip_date"]
            zone_id = int(row["zone_id"])
            tariff_id = int(row["tariff_id"])
            targets = []
            if "2025-01-06" <= trip_date < "2025-01-13" and zone_id == 3:
                targets.append("narrow")
            if "2025-01-01" <= trip_date < "2025-04-01":
                targets.append("wide")
            if not targets:
                continue
            revenue = Decimal(row["revenue_rub"])
            duration = int(row["duration_min"])
            distance = Decimal(row["distance_km"])
            overage = int(row["overage_flag"])
            for name in targets:
                cell = buckets[name][(zone_id, tariff_id)]
                cell[0] += 1
                cell[1] += revenue
                cell[2] += duration
                cell[3] += distance
                cell[4] += overage
    results = {}
    for name, groups in buckets.items():
        rows = []
        for (zone_id, tariff_id) in sorted(groups):
            count, revenue, duration_sum, distance_sum, overage = groups[(zone_id, tariff_id)]
            avg_duration = (Decimal(duration_sum) / Decimal(count)).quantize(CENT, rounding=ROUND_HALF_UP)
            avg_distance = (distance_sum / Decimal(count)).quantize(CENT, rounding=ROUND_HALF_UP)
            rows.append(
                (
                    zone_id,
                    zones[zone_id],
                    tariff_id,
                    tariffs[tariff_id],
                    count,
                    revenue,
                    avg_duration,
                    avg_distance,
                    overage,
                )
            )
        results[name] = rows
    return results


def normalize_sql_row(row) -> tuple:
    zone_id, zone_name, tariff_id, tariff_name, trips, revenue, avg_duration, avg_distance, overage = row
    return (
        int(zone_id),
        zone_name,
        int(tariff_id),
        tariff_name,
        int(trips),
        Decimal(revenue),
        Decimal(avg_duration).quantize(CENT),
        Decimal(avg_distance).quantize(CENT),
        int(overage),
    )


def except_counts(cursor, left_sql: str, right_sql: str) -> dict[str, int]:
    cursor.execute(
        f"""
        WITH left_q AS ({left_sql}),
             right_q AS ({right_sql})
        SELECT
            (SELECT COUNT(*) FROM (SELECT * FROM left_q EXCEPT ALL SELECT * FROM right_q) d)::bigint,
            (SELECT COUNT(*) FROM (SELECT * FROM right_q EXCEPT ALL SELECT * FROM left_q) d)::bigint
        """
    )
    left_minus_right, right_minus_left = cursor.fetchone()
    return {"left_minus_right": int(left_minus_right), "right_minus_left": int(right_minus_left)}


def table_fingerprint(cursor, table: str) -> dict[str, object]:
    cursor.execute(
        f"""
        SELECT COUNT(*)::bigint,
               COUNT(DISTINCT trip_id)::bigint,
               SUM(revenue_rub),
               SUM(duration_min)::bigint,
               SUM(distance_km),
               SUM(overage_flag)::bigint,
               MIN(trip_date)::text,
               MAX(trip_date)::text,
               COUNT(*) FILTER (WHERE revenue_rub IS NULL OR duration_min IS NULL
                   OR distance_km IS NULL OR overage_flag IS NULL)::bigint
        FROM mart.{table}
        """
    )
    row = cursor.fetchone()
    return {
        "rows": int(row[0]),
        "distinct_trip_id": int(row[1]),
        "sum_revenue_rub": str(row[2]),
        "sum_duration_min": int(row[3]),
        "sum_distance_km": str(row[4]),
        "sum_overage_flag": int(row[5]),
        "min_trip_date": row[6],
        "max_trip_date": row[7],
        "null_measures": int(row[8]),
    }


def write_result_csv(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            (
                "zone_id",
                "zone_name",
                "tariff_id",
                "tariff_name",
                "trips_cnt",
                "revenue_rub",
                "avg_duration_min",
                "avg_distance_km",
                "overage_cnt",
            )
        )
        for row in rows:
            writer.writerow([str(value) for value in row])


def main() -> None:
    PLANS.mkdir(parents=True, exist_ok=True)
    templates = load_queries()
    connection = connect()
    with connection.cursor() as cursor:
        settings = apply_session(cursor)
        cursor.execute(
            """
            SELECT name, setting, unit
            FROM pg_settings
            WHERE name = ANY(%s)
            ORDER BY name
            """,
            (list(settings.keys()),),
        )
        filter_counts = {}
        cursor.execute(
            """
            SELECT COUNT(*)::bigint,
                   COUNT(*) FILTER (
                       WHERE trip_date >= DATE '2025-01-06'
                         AND trip_date < DATE '2025-01-13'
                         AND zone_id = 3
                   )::bigint,
                   COUNT(*) FILTER (
                       WHERE trip_date >= DATE '2025-01-01'
                         AND trip_date < DATE '2025-04-01'
                   )::bigint
            FROM mart.fact_trip
            """
        )
        total_rows, narrow_rows, wide_rows = (int(value) for value in cursor.fetchone())
        filter_counts = {
            "fact_rows": total_rows,
            "narrow_suitable_rows": narrow_rows,
            "wide_suitable_rows": wide_rows,
            "narrow_share": narrow_rows / total_rows,
            "wide_share": wide_rows / total_rows,
        }

        measurements = {}
        result_hashes = {}
        for variant in VARIANTS:
            measurements[variant] = {}
            result_hashes[variant] = {}
            for query_name in QUERY_NAMES:
                sql = query_for(templates[query_name], variant)
                run_client(cursor, sql)  # один прогрев, время не записываем
                server_ms = []
                client_ms = []
                plan_text = None
                parsed = None
                for repeat in range(1, REPEATS + 1):
                    text, parsed_now = fetch_explain(cursor, sql)
                    server_ms.append(parsed_now["execution_ms"])
                    if repeat == 1:
                        plan_text = text
                        parsed = parsed_now
                        (PLANS / f"{variant}_{query_name}.txt").write_text(text, encoding="utf-8")
                for _repeat in range(REPEATS):
                    _rows, elapsed = run_client(cursor, sql)
                    client_ms.append(elapsed)
                rows, _elapsed = run_client(cursor, sql)
                digest = hashlib.sha256(canonical_rows(rows).encode("utf-8")).hexdigest()
                result_hashes[variant][query_name] = digest
                if variant == "fact_trip":
                    write_result_csv(RESULTS / f"query_{query_name}_baseline.csv", rows)
                measurements[variant][query_name] = {
                    "server_execution_ms": server_ms,
                    "server_median_ms": statistics.median(server_ms),
                    "client_fetch_ms": client_ms,
                    "client_median_ms": statistics.median(client_ms),
                    "planning_ms_first_measured_explain": parsed["planning_ms"],
                    "planner_cost_startup": parsed["top_cost_startup"],
                    "planner_cost_total": parsed["top_cost_total"],
                    "result_rows": len(rows),
                    "scan_lines": parsed["scan_lines"],
                    "partitions_in_plan": parsed["partitions_in_plan"],
                    "subplans_removed": parsed["subplans_removed"],
                    "result_sha256": digest,
                    "warmup": "один SELECT отброшен до серии EXPLAIN ANALYZE и до серии получения ответа",
                    "server_time_meaning": "Execution Time из EXPLAIN (ANALYZE, BUFFERS), миллисекунды сервера",
                    "client_time_meaning": "perf_counter вокруг execute+fetchall бизнес-запроса, миллисекунды клиента",
                    "planner_cost_meaning": "оценка планировщика cost, не время",
                }

        equality = {}
        for query_name in QUERY_NAMES:
            base_sql = query_for(templates[query_name], "fact_trip")
            for other in ("fact_trip_idx", "fact_trip_part"):
                counts = except_counts(cursor, base_sql, query_for(templates[query_name], other))
                equality[f"{query_name}:fact_trip_vs_{other}"] = counts

        fingerprints = {variant: table_fingerprint(cursor, variant) for variant in VARIANTS}
        table_except = {}
        for other in ("fact_trip_idx", "fact_trip_part"):
            counts = except_counts(
                cursor,
                """
                SELECT trip_id, trip_date, zone_id, tariff_id, vehicle_id,
                       revenue_rub, duration_min, distance_km, overage_flag
                FROM mart.fact_trip
                """,
                f"""
                SELECT trip_id, trip_date, zone_id, tariff_id, vehicle_id,
                       revenue_rub, duration_min, distance_km, overage_flag
                FROM mart.{other}
                """,
            )
            table_except[f"fact_trip_vs_{other}"] = counts

        cursor.execute(
            """
            SELECT c.relname,
                   c.relkind,
                   pg_relation_size(c.oid)::bigint,
                   pg_total_relation_size(c.oid)::bigint
            FROM pg_class AS c
            JOIN pg_namespace AS n ON n.oid = c.relnamespace
            WHERE n.nspname = 'mart'
              AND c.relkind IN ('r', 'i', 'p')
            ORDER BY c.relname
            """
        )
        sizes = [
            {"name": name, "kind": kind, "relation_bytes": int(relation), "total_bytes": int(total)}
            for name, kind, relation, total in cursor.fetchall()
        ]
        cursor.execute(
            """
            SELECT relname, n_live_tup::bigint, n_dead_tup::bigint,
                   last_analyze::text, last_autoanalyze::text
            FROM pg_stat_user_tables
            WHERE schemaname = 'mart'
            ORDER BY relname
            """
        )
        stats = [
            {
                "relname": name,
                "n_live_tup": int(live),
                "n_dead_tup": int(dead),
                "last_analyze": analyzed,
                "last_autoanalyze": autoanalyzed,
            }
            for name, live, dead, analyzed, autoanalyzed in cursor.fetchall()
        ]
        cursor.execute(
            """
            SELECT tablename, attname, n_distinct, null_frac, correlation
            FROM pg_stats
            WHERE schemaname = 'mart'
              AND tablename IN ('fact_trip', 'fact_trip_idx')
              AND attname IN ('zone_id', 'trip_date')
            ORDER BY tablename, attname
            """
        )
        pg_stats = [
            {
                "table": table,
                "column": column,
                "n_distinct": None if n_distinct is None else float(n_distinct),
                "null_frac": None if null_frac is None else float(null_frac),
                "correlation": None if correlation is None else float(correlation),
            }
            for table, column, n_distinct, null_frac, correlation in cursor.fetchall()
        ]
        cursor.execute(
            """
            SELECT tableoid::regclass::text, COUNT(*)::bigint
            FROM mart.fact_trip_part
            GROUP BY tableoid
            ORDER BY 1
            """
        )
        partition_rows = [{"partition": name, "rows": int(count)} for name, count in cursor.fetchall()]
        cursor.execute(
            """
            SELECT indexname, indexdef
            FROM pg_indexes
            WHERE schemaname = 'mart'
            ORDER BY indexname
            """
        )
        indexes = [{"name": name, "def": definition} for name, definition in cursor.fetchall()]

    connection.close()

    independent = independent_from_csv()
    connection = connect()
    with connection.cursor() as cursor:
        apply_session(cursor)
        independent_match = {}
        for query_name in QUERY_NAMES:
            cursor.execute(query_for(templates[query_name], "fact_trip"))
            sql_rows = [normalize_sql_row(row) for row in cursor.fetchall()]
            py_rows = independent[query_name]
            independent_match[query_name] = {
                "sql_rows": len(sql_rows),
                "python_rows": len(py_rows),
                "equal": sql_rows == py_rows,
            }
            if sql_rows != py_rows:
                mismatch_path = RESULTS / f"independent_mismatch_{query_name}.txt"
                mismatch_path.write_text(
                    "SQL\n"
                    + "\n".join(map(str, sql_rows[:20]))
                    + "\nPYTHON\n"
                    + "\n".join(map(str, py_rows[:20]))
                    + "\n",
                    encoding="utf-8",
                )
                raise RuntimeError(f"независимый контроль не сошёлся: {query_name}")
    connection.close()

    payload = {
        "settings": settings,
        "filter_counts": filter_counts,
        "measurements": measurements,
        "result_hashes": result_hashes,
        "equality_queries": equality,
        "fingerprints": fingerprints,
        "equality_tables": table_except,
        "sizes": sizes,
        "analyze_stats": stats,
        "pg_stats": pg_stats,
        "partition_rows": partition_rows,
        "indexes": indexes,
        "independent_check": independent_match,
        "repeats": REPEATS,
    }
    (RESULTS / "bench.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_lines = []
    for variant in VARIANTS:
        for query_name in QUERY_NAMES:
            item = measurements[variant][query_name]
            summary_lines.append(
                f"{variant} {query_name}: server_ms={item['server_execution_ms']} "
                f"median={item['server_median_ms']} result_rows={item['result_rows']} "
                f"partitions={item['partitions_in_plan']} removed={item['subplans_removed']}"
            )
    (RESULTS / "bench_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("\n".join(summary_lines))


if __name__ == "__main__":
    main()
