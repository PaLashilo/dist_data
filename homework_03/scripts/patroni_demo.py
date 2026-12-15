"""Локальный кластер: etcd как DCS и три узла PostgreSQL под Patroni.

Docker в этой среде не установлен, поэтому тот же учебный кластер поднимается
процессами на localhost. docker-compose.yml остаётся способом поднять его там,
где Docker есть. Имя pg1 не считается признаком лидера: роль читается из Patroni.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import psycopg2

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime" / "patroni"
DATA_ROOT = RUNTIME / "data"
LOG_DIR = RUNTIME / "logs"
RESULTS = ROOT / "results" / "patroni"
TEMPLATE = (ROOT / "config" / "patroni.yml.template").read_text(encoding="utf-8")
NODES = (
    {"name": "pg1", "pg_port": 5433, "api_port": 8008},
    {"name": "pg2", "pg_port": 5434, "api_port": 8009},
    {"name": "pg3", "pg_port": 5435, "api_port": 8010},
)
LEADER_ROLES = {"leader", "primary", "master"}
REPLICA_ROLES = {"replica", "sync_standby", "quorum_standby"}


def log_path(name: str) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    return LOG_DIR / f"{name}.log"


def stop_previous() -> None:
    pid_file = RUNTIME / "pids.json"
    pids = []
    if pid_file.exists():
        pids = json.loads(pid_file.read_text(encoding="utf-8")).get("pids", [])
    for pid in pids:
        subprocess.run(["kill", str(pid)], check=False, capture_output=True)
    # Patroni поднимает postgres отдельным процессом. Его тоже нужно остановить,
    # иначе каталог данных нельзя пересоздать.
    subprocess.run(["pkill", "-f", str(DATA_ROOT)], check=False, capture_output=True)
    time.sleep(3)
    for pid in pids:
        subprocess.run(["kill", "-9", str(pid)], check=False, capture_output=True)
    subprocess.run(["pkill", "-9", "-f", str(DATA_ROOT)], check=False, capture_output=True)
    time.sleep(1)


def write_configs() -> dict[str, Path]:
    paths = {}
    for node in NODES:
        data_dir = DATA_ROOT / node["name"]
        text = (
            TEMPLATE.replace("__NAME__", node["name"])
            .replace("__API_PORT__", str(node["api_port"]))
            .replace("__PG_PORT__", str(node["pg_port"]))
            .replace("__DATA_DIR__", str(data_dir))
        )
        path = RUNTIME / f"{node['name']}.yml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        paths[node["name"]] = path
        (RESULTS / f"config-{node['name']}.yml").write_text(text, encoding="utf-8")
    return paths


def start_processes(configs: dict[str, Path]) -> list[int]:
    if DATA_ROOT.exists():
        shutil.rmtree(DATA_ROOT)
    DATA_ROOT.mkdir(parents=True)
    (DATA_ROOT / "etcd").mkdir()
    handles = []
    etcd_log = log_path("etcd").open("w", encoding="utf-8")
    etcd = subprocess.Popen(
        [
            "etcd",
            "--name",
            "hw3-etcd",
            "--data-dir",
            str(DATA_ROOT / "etcd"),
            "--listen-client-urls",
            "http://127.0.0.1:2379",
            "--advertise-client-urls",
            "http://127.0.0.1:2379",
            "--listen-peer-urls",
            "http://127.0.0.1:2380",
            "--initial-advertise-peer-urls",
            "http://127.0.0.1:2380",
            "--initial-cluster",
            "hw3-etcd=http://127.0.0.1:2380",
            "--initial-cluster-token",
            "hw3-token",
            "--initial-cluster-state",
            "new",
        ],
        stdout=etcd_log,
        stderr=subprocess.STDOUT,
    )
    handles.append(etcd_log)
    pids = [etcd.pid]
    for node in NODES:
        handle = log_path(node["name"]).open("w", encoding="utf-8")
        process = subprocess.Popen(
            ["patroni", str(configs[node["name"]])],
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        handles.append(handle)
        pids.append(process.pid)
    (RUNTIME / "pids.json").write_text(json.dumps({"pids": pids}), encoding="utf-8")
    # Дескрипторы логов держатся процессом до конца работы агента: кластер не гасим.
    RUNTIME.joinpath("log_handles_note.txt").write_text(
        "Кластер оставлен запущенным. Остановка без удаления данных: bash scripts/stop_keep_data.sh\n",
        encoding="utf-8",
    )
    return pids


def cluster_json() -> dict:
    last_error = None
    for node in NODES:
        url = f"http://127.0.0.1:{node['api_port']}/cluster"
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
    raise RuntimeError(f"API Patroni недоступен: {last_error}")


def members_ready(payload: dict) -> bool:
    members = payload.get("members") or []
    if len(members) < len(NODES):
        return False
    leaders = [item for item in members if item.get("role") in LEADER_ROLES]
    if len(leaders) != 1 or leaders[0].get("state") != "running":
        return False
    for item in members:
        if item.get("role") in LEADER_ROLES:
            continue
        if item.get("role") not in REPLICA_ROLES:
            return False
        if item.get("state") not in {"running", "streaming"}:
            return False
    return True


def wait_ready(timeout_s: float) -> dict:
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        try:
            last = cluster_json()
        except RuntimeError:
            time.sleep(2)
            continue
        if members_ready(last):
            return last
        time.sleep(2)
    raise RuntimeError(f"кластер не собрался за {timeout_s} с. Последний ответ: {last}")


def patronictl_list(config: Path) -> str:
    completed = subprocess.run(
        ["patronictl", "-c", str(config), "list"],
        check=True,
        text=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
    )
    return completed.stdout


@contextmanager
def connect(port: int, dbname: str = "postgres"):
    connection = psycopg2.connect(host="127.0.0.1", port=port, user="postgres", dbname=dbname)
    connection.autocommit = True
    try:
        yield connection
    finally:
        connection.close()


def sql_roles(payload: dict) -> str:
    blocks = []
    for member in payload["members"]:
        port = int(member["port"])
        with connect(port) as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT %s AS patroni_name,
                       %s AS patroni_role,
                       inet_server_port() AS server_port,
                       pg_is_in_recovery() AS in_recovery,
                       current_setting('transaction_read_only') AS transaction_read_only
                """,
                (member["name"], member["role"]),
            )
            row = cursor.fetchone()
            blocks.append(
                "patroni_name={0} patroni_role={1} server_port={2} in_recovery={3} transaction_read_only={4}".format(
                    *row
                )
            )
            if row[3]:
                cursor.execute(
                    """
                    SELECT status,
                           receive_start_lsn::text,
                           written_lsn::text,
                           flushed_lsn::text,
                           latest_end_lsn::text
                    FROM pg_stat_wal_receiver
                    """
                )
                receiver = cursor.fetchall()
                blocks.append(f"  pg_stat_wal_receiver: {receiver}")
            else:
                cursor.execute(
                    """
                    SELECT application_name, state, sync_state,
                           sent_lsn::text, replay_lsn::text
                    FROM pg_stat_replication
                    ORDER BY application_name
                    """
                )
                blocks.append(f"  pg_stat_replication: {cursor.fetchall()}")
    return "\n".join(blocks) + "\n"


def leader_of(payload: dict) -> dict:
    leaders = [item for item in payload["members"] if item.get("role") in LEADER_ROLES]
    if len(leaders) != 1:
        raise RuntimeError(f"ожидался один лидер, сейчас {leaders}")
    return leaders[0]


def replicas_of(payload: dict) -> list[dict]:
    return [item for item in payload["members"] if item.get("role") in REPLICA_ROLES]


def copy_csv(cursor, table: str, columns: str, path: Path) -> None:
    with path.open("r", encoding="utf-8") as handle:
        cursor.copy_expert(
            f"COPY {table} ({columns}) FROM STDIN WITH (FORMAT csv, HEADER true)",
            handle,
        )


def load_control(leader_port: int) -> str:
    with connect(leader_port) as admin, admin.cursor() as cursor:
        cursor.execute("DROP DATABASE IF EXISTS homework03")
        cursor.execute("CREATE DATABASE homework03")
    started = time.perf_counter()
    with connect(leader_port, "homework03") as connection, connection.cursor() as cursor:
        cursor.execute((ROOT / "sql" / "06_cluster_schema.sql").read_text(encoding="utf-8"))
        copy_csv(cursor, "mart.dim_zone", "zone_id, zone_name, city", ROOT / "data" / "dim_zone.csv")
        copy_csv(
            cursor,
            "mart.dim_tariff",
            "tariff_id, tariff_name, included_minutes, minute_price_rub, fixed_fee_rub",
            ROOT / "data" / "dim_tariff.csv",
        )
        copy_csv(
            cursor,
            "mart.dim_vehicle",
            "vehicle_id, model, vehicle_class",
            ROOT / "data" / "dim_vehicle.csv",
        )
        copy_csv(
            cursor,
            "mart.dim_date",
            "date_key, year, month, day, dow, is_weekend",
            ROOT / "data" / "dim_date.csv",
        )
        copy_csv(
            cursor,
            "mart.fact_trip",
            "trip_id, trip_date, started_at, zone_id, tariff_id, vehicle_id, "
            "revenue_rub, duration_min, distance_km, overage_flag",
            ROOT / "data" / "control_week.csv",
        )
        cursor.execute("SELECT COUNT(*) FROM mart.fact_trip")
        loaded = cursor.fetchone()[0]
        cursor.execute("SELECT inet_server_port(), pg_is_in_recovery()")
        port, recovery = cursor.fetchone()
    elapsed = time.perf_counter() - started
    return (
        "Куда загружен контрольный срез: TCP 127.0.0.1, "
        f"порт {port}, pg_is_in_recovery={recovery}.\n"
        "Команда загрузки: COPY mart.fact_trip ... FROM data/control_week.csv "
        "на текущем лидере, после CREATE DATABASE homework03.\n"
        f"Строк факта на лидере сразу после COPY: {loaded}.\n"
        f"Длительность загрузки на клиенте, с: {elapsed:.3f}.\n"
        "Это недельный срез того же генератора (все районы, 2025-01-06 включительно, "
        "2025-01-13 не входит), а не отдельный пустой кластер.\n"
    )


def wait_fact_count(payload: dict, expected: int, timeout_s: float) -> str:
    deadline = time.time() + timeout_s
    lines = []
    while time.time() < deadline:
        lines = []
        ready = True
        for member in payload["members"]:
            try:
                with connect(int(member["port"]), "homework03") as connection, connection.cursor() as cursor:
                    cursor.execute("SELECT COUNT(*) FROM mart.fact_trip")
                    count = cursor.fetchone()[0]
            except psycopg2.Error as exc:
                lines.append(f"{member['name']} port={member['port']} ещё не готов: {exc.pgerror or exc}")
                ready = False
                continue
            lines.append(f"{member['name']} role={member['role']} port={member['port']} fact_rows={count}")
            if count != expected:
                ready = False
        if ready:
            return "\n".join(lines) + "\n"
        time.sleep(1)
        payload = cluster_json()
    raise RuntimeError("срез не доехал до всех узлов:\n" + "\n".join(lines))


def insert_marker(port: int, code: str, note: str) -> str:
    with connect(port, "homework03") as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO mart.replication_marker
                (marker_code, note, writer_port, writer_is_in_recovery)
            VALUES (%s, %s, inet_server_port(), pg_is_in_recovery())
            RETURNING marker_code, note, written_at::text, writer_port, writer_is_in_recovery,
                      inet_server_port(), pg_is_in_recovery()
            """,
            (code, note),
        )
        row = cursor.fetchone()
    return (
        f"INSERT на порту соединения {port}: marker_code={row[0]} note={row[1]} "
        f"written_at={row[2]} writer_port={row[3]} writer_is_in_recovery={row[4]} "
        f"checked_port={row[5]} checked_recovery={row[6]}\n"
    )


def read_markers(port: int) -> str:
    with connect(port, "homework03") as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT marker_code, note, written_at::text, writer_port, writer_is_in_recovery
            FROM mart.replication_marker
            ORDER BY written_at, marker_code
            """
        )
        rows = cursor.fetchall()
    return "\n".join(str(row) for row in rows) + "\n"


def wait_marker(port: int, code: str, timeout_s: float) -> str:
    deadline = time.time() + timeout_s
    last = ""
    while time.time() < deadline:
        last = read_markers(port)
        if code in last:
            return last
        time.sleep(0.5)
    raise RuntimeError(f"маркер {code} не появился на порту {port}. Последнее чтение:\n{last}")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    stop_previous()
    time.sleep(1)
    versions = subprocess.run(["patroni", "--version"], check=True, text=True, capture_output=True)
    etcd_version = subprocess.run(["etcd", "--version"], check=True, text=True, capture_output=True)
    (RESULTS / "versions.txt").write_text(versions.stdout + etcd_version.stdout + etcd_version.stderr, encoding="utf-8")
    configs = write_configs()
    start_processes(configs)
    before = wait_ready(120)
    list_before = patronictl_list(configs["pg1"])
    (RESULTS / "list_before.txt").write_text(list_before, encoding="utf-8")
    (RESULTS / "cluster_before.json").write_text(json.dumps(before, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    roles_before = sql_roles(before)
    (RESULTS / "roles_sql_before.txt").write_text(roles_before, encoding="utf-8")

    leader = leader_of(before)
    load_text = load_control(int(leader["port"]))
    (RESULTS / "load_control.txt").write_text(load_text, encoding="utf-8")
    with connect(int(leader["port"]), "homework03") as connection, connection.cursor() as cursor:
        cursor.execute("SELECT COUNT(*) FROM mart.fact_trip")
        expected = int(cursor.fetchone()[0])
    replicated = wait_fact_count(cluster_json(), expected, 60)
    (RESULTS / "fact_counts_before.txt").write_text(replicated, encoding="utf-8")

    marker_before = insert_marker(
        int(leader["port"]),
        "hw3-before-switchover",
        "записано на лидере до switchover",
    )
    replica = replicas_of(cluster_json())[0]
    seen = wait_marker(int(replica["port"]), "hw3-before-switchover", 30)
    (RESULTS / "marker_before.txt").write_text(
        marker_before + f"\nЧтение с реплики {replica['name']} порт {replica['port']}:\n" + seen,
        encoding="utf-8",
    )

    with connect(int(leader["port"]), "homework03") as connection, connection.cursor() as cursor:
        cursor.execute("SELECT pg_current_wal_lsn()::text")
        leader_lsn = cursor.fetchone()[0]
        cursor.execute(
            """
            SELECT application_name, state, sync_state, sent_lsn::text, replay_lsn::text
            FROM pg_stat_replication
            ORDER BY application_name
            """
        )
        replication = cursor.fetchall()
    with connect(int(replica["port"]), "homework03") as connection, connection.cursor() as cursor:
        cursor.execute("SELECT pg_is_in_recovery(), pg_last_wal_replay_lsn()::text")
        replay = cursor.fetchone()
    (RESULTS / "wal_before.txt").write_text(
        f"leader_lsn={leader_lsn}\npg_stat_replication={replication}\n"
        f"replica {replica['name']} in_recovery={replay[0]} replay_lsn={replay[1]}\n",
        encoding="utf-8",
    )

    candidate = replicas_of(cluster_json())[0]
    switch = subprocess.run(
        [
            "patronictl",
            "-c",
            str(configs["pg1"]),
            "switchover",
            "--leader",
            leader["name"],
            "--candidate",
            candidate["name"],
            "--force",
        ],
        text=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=90,
        check=False,
    )
    (RESULTS / "switchover.txt").write_text(
        f"exit={switch.returncode}\n--- stdout ---\n{switch.stdout}\n--- stderr ---\n{switch.stderr}\n",
        encoding="utf-8",
    )
    if switch.returncode != 0:
        raise RuntimeError(f"switchover завершился с кодом {switch.returncode}")

    after = wait_ready(120)
    list_after = patronictl_list(configs["pg1"])
    (RESULTS / "list_after.txt").write_text(list_after, encoding="utf-8")
    (RESULTS / "cluster_after.json").write_text(json.dumps(after, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    roles_after = sql_roles(after)
    (RESULTS / "roles_sql_after.txt").write_text(roles_after, encoding="utf-8")

    new_leader = leader_of(after)
    if new_leader["name"] == leader["name"]:
        raise RuntimeError("после switchover лидер не сменился")
    old_marker_on_new = read_markers(int(new_leader["port"]))
    if "hw3-before-switchover" not in old_marker_on_new:
        raise RuntimeError("прежний маркер не читается на новом лидере")
    marker_after = insert_marker(
        int(new_leader["port"]),
        "hw3-after-switchover",
        "записано на новом лидере после switchover",
    )
    new_replica = next(item for item in replicas_of(cluster_json()) if item["name"] != new_leader["name"])
    seen_after = wait_marker(int(new_replica["port"]), "hw3-after-switchover", 30)
    (RESULTS / "marker_after.txt").write_text(
        f"Новый лидер по Patroni: {new_leader['name']} порт {new_leader['port']}\n"
        f"Прежний маркер на новом лидере:\n{old_marker_on_new}\n"
        f"{marker_after}\n"
        f"Текущая реплика {new_replica['name']} порт {new_replica['port']}:\n{seen_after}",
        encoding="utf-8",
    )

    with connect(int(new_replica["port"]), "homework03") as connection, connection.cursor() as cursor:
        cursor.execute("SELECT COUNT(*) FROM mart.replication_marker")
        before_count = int(cursor.fetchone()[0])
        try:
            cursor.execute(
                """
                INSERT INTO mart.replication_marker
                    (marker_code, note, writer_port, writer_is_in_recovery)
                VALUES ('hw3-rejected', 'эта запись не должна сохраниться', inet_server_port(), pg_is_in_recovery())
                """
            )
            rejection = "НЕОЖИДАННО: INSERT на реплике выполнен"
        except psycopg2.Error as exc:
            rejection = f"sqlstate={exc.pgcode}\n{exc.pgerror}"
        cursor.execute("SELECT COUNT(*) FROM mart.replication_marker")
        after_count = int(cursor.fetchone()[0])
        cursor.execute("SELECT COUNT(*) FROM mart.replication_marker WHERE marker_code = 'hw3-rejected'")
        rejected_rows = int(cursor.fetchone()[0])
    (RESULTS / "replica_reject.txt").write_text(
        f"Реплика {new_replica['name']} порт {new_replica['port']}\n"
        f"Маркеров до попытки записи: {before_count}\n"
        f"{rejection}\n"
        f"Маркеров после попытки: {after_count}\n"
        f"Строк с кодом hw3-rejected: {rejected_rows}\n",
        encoding="utf-8",
    )
    if after_count != before_count or rejected_rows != 0:
        raise RuntimeError("запись в реплику изменила данные")
    print(list_after)
    print(marker_after)
    print(rejection)


if __name__ == "__main__":
    main()
