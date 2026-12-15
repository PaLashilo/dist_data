"""Предметная область витрины и правила синтетической генерации.

В репозитории PaLashilo/dist_data нет решения ДЗ 2 и нет готовой витрины
(на main только README, отдельные ветки homework_05 и homework_06 — это
кластеризация и распределённые модели, не звезда фактов). Поэтому витрина
спроектирована здесь и явно помечена как синтетическая: это не выгрузка
реального каршеринга.

Домен — учебный городской каршеринг «Северск Драйв».
Зерно факта — одна завершённая поездка.
Календарь отчёта — Europe/Moscow. Сервер может жить в UTC: дата поездки
записана отдельной колонкой и обязана совпадать с московской датой started_at.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

SEED = 20260315
N_TRIPS = 1_000_000

DATE_START = date(2025, 1, 1)
DATE_END_EXCLUSIVE = date(2025, 7, 1)

NARROW_DATE_START = date(2025, 1, 6)
NARROW_DATE_END_EXCLUSIVE = date(2025, 1, 13)
NARROW_ZONE_ID = 3

WIDE_DATE_START = date(2025, 1, 1)
WIDE_DATE_END_EXCLUSIVE = date(2025, 4, 1)

BUSINESS_TZ = "Europe/Moscow"

# Веса районов. Сумма ровно 1. Центр и университет встречаются чаще окраин.
# Это не оценка реального города, а зафиксированное распределение генератора.
ZONES = (
    (1, "Центральный"),
    (2, "Речной"),
    (3, "Университетский"),
    (4, "Вокзальный"),
    (5, "Северный порт"),
    (6, "Парковый"),
    (7, "Заводской"),
    (8, "Солнечный"),
    (9, "Нагорный"),
    (10, "Озёрный"),
    (11, "Аэропорт"),
    (12, "Южные ворота"),
)
ZONE_WEIGHTS = (
    Decimal("0.16"),
    Decimal("0.12"),
    Decimal("0.11"),
    Decimal("0.10"),
    Decimal("0.09"),
    Decimal("0.08"),
    Decimal("0.07"),
    Decimal("0.07"),
    Decimal("0.06"),
    Decimal("0.05"),
    Decimal("0.05"),
    Decimal("0.04"),
)

# id, название, включённые минуты, цена минуты сверх пакета в копейках,
# фиксированная часть в копейках (разблокировка или цена пакета).
# Выручка = фиксированная часть + max(0, длительность - включённые) * цена минуты.
TARIFFS = (
    (1, "Поминутный", 0, 1200, 4000),
    (2, "Пакет 60", 60, 900, 39000),
    (3, "Пакет 180", 180, 700, 99000),
    (4, "Экспресс", 20, 1800, 6000),
)
TARIFF_WEIGHTS = (
    Decimal("0.45"),
    Decimal("0.30"),
    Decimal("0.15"),
    Decimal("0.10"),
)

# Медиана длительности в минутах до округления и отсечения в [5, 240].
# lognormal, sigma фиксирована ниже.
DURATION_MEDIAN_MIN = (28, 50, 100, 16)
DURATION_SIGMA = 0.35
DURATION_MIN_CLIP = 5
DURATION_MAX_CLIP = 240

# Скорость в сотых долях км/мин, равномерно от 0.20 до 0.55 включительно.
SPEED_HUNDREDTHS_LOW = 20
SPEED_HUNDREDTHS_HIGH_EXCLUSIVE = 56

N_VEHICLES = 120
VEHICLE_CLASSES = (
    ("economy", ("Kia Rio", "Hyundai Solaris", "Volkswagen Polo")),
    ("comfort", ("Skoda Octavia", "Toyota Camry", "Kia K5")),
    ("business", ("BMW 5", "Mercedes E", "Audi A6")),
)

# Ненормированные веса часа старта (0..23). Генератор делит на сумму.
HOUR_WEIGHTS_RAW = (
    2, 1, 1, 1, 1, 2,
    6, 12, 16, 14, 10, 10,
    12, 12, 10, 10, 12, 16,
    18, 16, 10, 6, 4, 3,
)

CITY = "Северск"
OPERATOR = "Северск Драйв"

FACT_COLUMNS = (
    "trip_id",
    "trip_date",
    "started_at",
    "zone_id",
    "tariff_id",
    "vehicle_id",
    "revenue_rub",
    "duration_min",
    "distance_km",
    "overage_flag",
)


def assert_weights_sum_to_one() -> None:
    if sum(ZONE_WEIGHTS) != Decimal("1"):
        raise RuntimeError(f"веса районов должны давать 1, сейчас {sum(ZONE_WEIGHTS)}")
    if sum(TARIFF_WEIGHTS) != Decimal("1"):
        raise RuntimeError(f"веса тарифов должны давать 1, сейчас {sum(TARIFF_WEIGHTS)}")
    if len(ZONES) != len(ZONE_WEIGHTS):
        raise RuntimeError("число районов и весов не совпадает")
    if len(TARIFFS) != len(TARIFF_WEIGHTS) or len(TARIFFS) != len(DURATION_MEDIAN_MIN):
        raise RuntimeError("справочник тарифов расходится с весами или медианами")
    if sum(HOUR_WEIGHTS_RAW) <= 0:
        raise RuntimeError("веса часов пустые")
