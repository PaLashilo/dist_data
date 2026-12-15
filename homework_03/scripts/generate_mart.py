"""Генератор синтетической витрины. Один и тот же seed всегда даёт те же файлы."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from domain import (
    BUSINESS_TZ,
    CITY,
    DATE_END_EXCLUSIVE,
    DATE_START,
    DURATION_MAX_CLIP,
    DURATION_MEDIAN_MIN,
    DURATION_MIN_CLIP,
    DURATION_SIGMA,
    FACT_COLUMNS,
    HOUR_WEIGHTS_RAW,
    N_TRIPS,
    N_VEHICLES,
    NARROW_DATE_END_EXCLUSIVE,
    NARROW_DATE_START,
    NARROW_ZONE_ID,
    OPERATOR,
    SEED,
    SPEED_HUNDREDTHS_HIGH_EXCLUSIVE,
    SPEED_HUNDREDTHS_LOW,
    TARIFF_WEIGHTS,
    TARIFFS,
    VEHICLE_CLASSES,
    WIDE_DATE_END_EXCLUSIVE,
    WIDE_DATE_START,
    ZONE_WEIGHTS,
    ZONES,
    assert_weights_sum_to_one,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GENERATED = DATA / "generated"
RESULTS = ROOT / "results"


def _money_from_cents(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    cents = abs(int(cents))
    return f"{sign}{cents // 100}.{cents % 100:02d}"


def _write_csv(path: Path, header: tuple[str, ...], rows) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)
            digest.update(",".join(str(cell) for cell in row).encode("utf-8"))
            digest.update(b"\n")
    return digest.hexdigest()


def write_dimensions() -> dict[str, str]:
    zone_rows = [(zone_id, name, CITY) for zone_id, name in ZONES]
    tariff_rows = [
        (
            tariff_id,
            name,
            included,
            _money_from_cents(minute_cents),
            _money_from_cents(fixed_cents),
        )
        for tariff_id, name, included, minute_cents, fixed_cents in TARIFFS
    ]
    vehicle_rows = []
    for vehicle_id in range(1, N_VEHICLES + 1):
        class_index = (vehicle_id - 1) % len(VEHICLE_CLASSES)
        class_name, models = VEHICLE_CLASSES[class_index]
        model = models[((vehicle_id - 1) // len(VEHICLE_CLASSES)) % len(models)]
        vehicle_rows.append((vehicle_id, model, class_name))

    date_rows = []
    day = DATE_START
    while day < DATE_END_EXCLUSIVE:
        date_rows.append(
            (
                day.isoformat(),
                day.year,
                day.month,
                day.day,
                day.isoweekday(),
                "true" if day.isoweekday() >= 6 else "false",
            )
        )
        day += timedelta(days=1)

    hashes = {
        "dim_zone": _write_csv(DATA / "dim_zone.csv", ("zone_id", "zone_name", "city"), zone_rows),
        "dim_tariff": _write_csv(
            DATA / "dim_tariff.csv",
            ("tariff_id", "tariff_name", "included_minutes", "minute_price_rub", "fixed_fee_rub"),
            tariff_rows,
        ),
        "dim_vehicle": _write_csv(
            DATA / "dim_vehicle.csv",
            ("vehicle_id", "model", "vehicle_class"),
            vehicle_rows,
        ),
        "dim_date": _write_csv(
            DATA / "dim_date.csv",
            ("date_key", "year", "month", "day", "dow", "is_weekend"),
            date_rows,
        ),
    }
    return hashes


def generate_facts() -> dict[str, object]:
    assert_weights_sum_to_one()
    rng = np.random.default_rng(SEED)
    day_count = (DATE_END_EXCLUSIVE - DATE_START).days
    zone_ids_catalog = np.array([zone_id for zone_id, _name in ZONES], dtype=np.int16)
    zone_p = np.array([float(weight) for weight in ZONE_WEIGHTS], dtype=np.float64)
    zone_p = zone_p / zone_p.sum()
    tariff_ids_catalog = np.array([tariff[0] for tariff in TARIFFS], dtype=np.int16)
    tariff_p = np.array([float(weight) for weight in TARIFF_WEIGHTS], dtype=np.float64)
    tariff_p = tariff_p / tariff_p.sum()
    hour_raw = np.array(HOUR_WEIGHTS_RAW, dtype=np.float64)
    hour_p = hour_raw / hour_raw.sum()

    trip_id = np.arange(1, N_TRIPS + 1, dtype=np.int64)
    day_index = rng.integers(0, day_count, size=N_TRIPS, dtype=np.int32)
    hour = rng.choice(24, size=N_TRIPS, p=hour_p).astype(np.int16)
    minute = rng.integers(0, 60, size=N_TRIPS, dtype=np.int16)
    zone_id = rng.choice(zone_ids_catalog, size=N_TRIPS, p=zone_p).astype(np.int16)
    tariff_id = rng.choice(tariff_ids_catalog, size=N_TRIPS, p=tariff_p).astype(np.int16)
    vehicle_id = rng.integers(1, N_VEHICLES + 1, size=N_TRIPS, dtype=np.int32)

    tariff_index = tariff_id.astype(np.int32) - 1
    medians = np.array(DURATION_MEDIAN_MIN, dtype=np.float64)[tariff_index]
    duration = np.rint(rng.lognormal(np.log(medians), DURATION_SIGMA)).astype(np.int32)
    np.clip(duration, DURATION_MIN_CLIP, DURATION_MAX_CLIP, out=duration)

    included = np.array([tariff[2] for tariff in TARIFFS], dtype=np.int32)[tariff_index]
    minute_cents = np.array([tariff[3] for tariff in TARIFFS], dtype=np.int64)[tariff_index]
    fixed_cents = np.array([tariff[4] for tariff in TARIFFS], dtype=np.int64)[tariff_index]
    extra = np.maximum(duration - included, 0).astype(np.int64)
    revenue_cents = fixed_cents + extra * minute_cents
    overage = (duration > included).astype(np.int8)
    speed_hundredths = rng.integers(
        SPEED_HUNDREDTHS_LOW,
        SPEED_HUNDREDTHS_HIGH_EXCLUSIVE,
        size=N_TRIPS,
        dtype=np.int32,
    )
    distance_hundredths = duration.astype(np.int64) * speed_hundredths.astype(np.int64)

    # Физический порядок загрузки — по дате, как если бы поездки приходили по времени.
    # trip_id при этом не совпадает с порядком файла: идентификатор выдан при генерации.
    order = np.lexsort((trip_id, day_index))
    trip_id = trip_id[order]
    day_index = day_index[order]
    hour = hour[order]
    minute = minute[order]
    zone_id = zone_id[order]
    tariff_id = tariff_id[order]
    vehicle_id = vehicle_id[order]
    duration = duration[order]
    revenue_cents = revenue_cents[order]
    distance_hundredths = distance_hundredths[order]
    overage = overage[order]

    week_lo = (NARROW_DATE_START - DATE_START).days
    week_hi = (NARROW_DATE_END_EXCLUSIVE - DATE_START).days
    base_ordinal = DATE_START.toordinal()

    GENERATED.mkdir(parents=True, exist_ok=True)
    full_path = GENERATED / "fact_trip.csv"
    week_path = DATA / "control_week.csv"
    full_hash = hashlib.sha256()
    week_hash = hashlib.sha256()
    week_rows = 0
    narrow_rows = 0
    wide_rows = 0
    wide_lo = (WIDE_DATE_START - DATE_START).days
    wide_hi = (WIDE_DATE_END_EXCLUSIVE - DATE_START).days

    with full_path.open("w", encoding="utf-8", newline="") as full_handle, week_path.open(
        "w", encoding="utf-8", newline=""
    ) as week_handle:
        full_writer = csv.writer(full_handle, lineterminator="\n")
        week_writer = csv.writer(week_handle, lineterminator="\n")
        full_writer.writerow(FACT_COLUMNS)
        week_writer.writerow(FACT_COLUMNS)
        for index in range(N_TRIPS):
            trip_date = date.fromordinal(base_ordinal + int(day_index[index]))
            started = f"{trip_date.isoformat()} {int(hour[index]):02d}:{int(minute[index]):02d}:00+03"
            row = (
                int(trip_id[index]),
                trip_date.isoformat(),
                started,
                int(zone_id[index]),
                int(tariff_id[index]),
                int(vehicle_id[index]),
                _money_from_cents(int(revenue_cents[index])),
                int(duration[index]),
                _money_from_cents(int(distance_hundredths[index])),
                int(overage[index]),
            )
            full_writer.writerow(row)
            encoded = ",".join(str(cell) for cell in row).encode("utf-8") + b"\n"
            full_hash.update(encoded)
            day_value = int(day_index[index])
            if week_lo <= day_value < week_hi:
                week_writer.writerow(row)
                week_hash.update(encoded)
                week_rows += 1
                if int(zone_id[index]) == NARROW_ZONE_ID:
                    narrow_rows += 1
            if wide_lo <= day_value < wide_hi:
                wide_rows += 1

    return {
        "full_csv": str(full_path.relative_to(ROOT)),
        "control_week_csv": str(week_path.relative_to(ROOT)),
        "full_sha256_rows": full_hash.hexdigest(),
        "control_week_sha256_rows": week_hash.hexdigest(),
        "n_trips": N_TRIPS,
        "control_week_rows": week_rows,
        "narrow_filter_rows": narrow_rows,
        "wide_filter_rows": wide_rows,
        "date_start": DATE_START.isoformat(),
        "date_end_exclusive": DATE_END_EXCLUSIVE.isoformat(),
        "hour_weights_raw": list(HOUR_WEIGHTS_RAW),
        "hour_weights_normalized": [float(value) for value in hour_p],
        "zone_weights": [str(weight) for weight in ZONE_WEIGHTS],
        "tariff_weights": [str(weight) for weight in TARIFF_WEIGHTS],
        "duration_sigma": DURATION_SIGMA,
        "duration_median_min": list(DURATION_MEDIAN_MIN),
        "seed": SEED,
        "timezone": BUSINESS_TZ,
        "operator": OPERATOR,
        "synthetic": True,
    }


def main() -> None:
    dim_hashes = write_dimensions()
    fact_info = generate_facts()
    payload = {
        "synthetic": True,
        "label": "Синтетические поездки учебного оператора «Северск Драйв». Это не выгрузка реального источника.",
        "limitations": [
            "Нет отмен, простоев, штрафов, скидок и налогов.",
            "Дата равномерна по дням полугодия, сезонности нет.",
            "Район, тариф и автомобиль выбираются независимо.",
            "Пробег — длительность, умноженная на случайную скорость 0.20–0.55 км/мин, а не трек.",
            "Для тарифа «Поминутный» включённых минут 0, поэтому overage_flag у него всегда 1.",
        ],
        "dimensions_sha256_rows": dim_hashes,
        **fact_info,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "generation_params.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("n_trips", "control_week_rows", "narrow_filter_rows", "wide_filter_rows")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
