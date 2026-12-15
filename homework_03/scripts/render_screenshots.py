"""Сборка PNG из реальных текстовых протоколов. Числа на картинке не придумываются."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "screenshots"
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size)


def trim_plan(text: str, head: int = 55, tail: int = 8) -> str:
    lines = text.splitlines()
    if len(lines) <= head + tail:
        return text.rstrip() + "\n"
    hidden = len(lines) - head - tail
    kept = lines[:head] + [f"... скрыто {hidden} строк, полный план в results/plans/ ..."] + lines[-tail:]
    return "\n".join(kept) + "\n"


def render(title: str, body: str, path: Path) -> None:
    wrapped = []
    for line in body.splitlines() or [""]:
        wrapped.extend(textwrap.wrap(line, width=150, replace_whitespace=False, drop_whitespace=False) or [""])
    header_font = font(22)
    body_font = font(14)
    line_height = 18
    margin = 28
    width = 1480
    header_height = 78
    height = header_height + margin + line_height * len(wrapped) + margin
    image = Image.new("RGB", (width, height), "#0d1117")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width, header_height), fill="#0b3d91")
    draw.text((margin, 16), title, font=header_font, fill="#ffffff")
    draw.text((margin, 48), "Проверка по реальному выводу команд, не по схеме.", font=font(14), fill="#d6e4ff")
    y = header_height + 16
    for line in wrapped:
        draw.text((margin, y), line, font=body_font, fill="#d6deeb")
        y += line_height
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")


def measurement_footer(variant: str, query_name: str) -> str:
    bench = json.loads((RESULTS / "bench.json").read_text(encoding="utf-8"))
    item = bench["measurements"][variant][query_name]
    suitable = bench["filter_counts"][f"{query_name}_suitable_rows"]
    lines = [
        "",
        f"Подходящих строк факта: {suitable}",
        f"Строк результата: {item['result_rows']}",
        f"Серверное Execution Time, 5 повторов после прогрева, мс: {item['server_execution_ms']}",
        f"Медиана серверного времени, мс: {item['server_median_ms']}",
        f"Время клиента на execute+fetchall, 5 повторов, мс: {item['client_fetch_ms']}",
        f"Медиана времени клиента, мс: {item['client_median_ms']}",
        f"Оценка планировщика cost (не время): {item['planner_cost_startup']}..{item['planner_cost_total']}",
        f"enable_seqscan в сессии: {bench['settings']['enable_seqscan']}",
        f"Секции в плане: {item['partitions_in_plan'] or '—'}",
        f"Subplans Removed: {item['subplans_removed']}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    narrow_before = trim_plan((RESULTS / "plans" / "fact_trip_narrow.txt").read_text(encoding="utf-8"))
    narrow_after = trim_plan((RESULTS / "plans" / "fact_trip_idx_narrow.txt").read_text(encoding="utf-8"))
    wide_before = trim_plan((RESULTS / "plans" / "fact_trip_wide.txt").read_text(encoding="utf-8"))
    wide_after = trim_plan((RESULTS / "plans" / "fact_trip_idx_wide.txt").read_text(encoding="utf-8"))
    part_narrow = trim_plan((RESULTS / "plans" / "fact_trip_part_narrow.txt").read_text(encoding="utf-8"))
    part_wide = trim_plan((RESULTS / "plans" / "fact_trip_part_wide.txt").read_text(encoding="utf-8"))
    render(
        "План узкого отчёта до и после составного индекса",
        "ДО: mart.fact_trip, без аналитического индекса\n"
        + narrow_before
        + measurement_footer("fact_trip", "narrow")
        + "\nПОСЛЕ: mart.fact_trip_idx, B-tree (zone_id, trip_date)\n"
        + narrow_after
        + measurement_footer("fact_trip_idx", "narrow"),
        OUT / "01_plan_narrow_before_after.png",
    )
    render(
        "План широкого отчёта до и после индекса",
        "ДО: mart.fact_trip\n"
        + wide_before
        + measurement_footer("fact_trip", "wide")
        + "\nПОСЛЕ: mart.fact_trip_idx. Последовательное чтение здесь не ошибка.\n"
        + wide_after
        + measurement_footer("fact_trip_idx", "wide"),
        OUT / "02_plan_wide_before_after.png",
    )
    render(
        "Какие секции остаются в узком и широком плане",
        "Узкий запрос, секционированная таблица с тем же индексом (zone_id, trip_date)\n"
        + part_narrow
        + measurement_footer("fact_trip_part", "narrow")
        + "\nШирокий запрос, та же таблица\n"
        + part_wide
        + measurement_footer("fact_trip_part", "wide"),
        OUT / "03_plan_partitions.png",
    )
    patroni = ROOT / "results" / "patroni"
    render(
        "Роли после switchover и маркер на новом лидере и реплике",
        "patronictl list после switchover\n"
        + (patroni / "list_after.txt").read_text(encoding="utf-8")
        + "\nSQL-роли после смены\n"
        + (patroni / "roles_sql_after.txt").read_text(encoding="utf-8")
        + "\nМаркер\n"
        + (patroni / "marker_after.txt").read_text(encoding="utf-8"),
        OUT / "04_patroni_roles_marker_after_switchover.png",
    )
    render(
        "Проверка базы, восстановленной из pg_dump",
        (ROOT / "results" / "restore" / "checks.txt").read_text(encoding="utf-8"),
        OUT / "05_restore_check.png",
    )


if __name__ == "__main__":
    main()
