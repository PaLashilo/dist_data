-- Схема контрольного среза на кластере Patroni.
-- Сюда попадают справочники и недельный срез факта той же витрины, не пустая база.
-- Секции и второй физический вариант на кластер не копируются: репликация
-- проверяется на этой схеме, оптимизация измерена на отдельном экземпляре.

CREATE SCHEMA IF NOT EXISTS mart;

CREATE TABLE mart.dim_zone (
    zone_id smallint PRIMARY KEY,
    zone_name text NOT NULL UNIQUE,
    city text NOT NULL
);

CREATE TABLE mart.dim_tariff (
    tariff_id smallint PRIMARY KEY,
    tariff_name text NOT NULL UNIQUE,
    included_minutes integer NOT NULL CHECK (included_minutes >= 0),
    minute_price_rub numeric(8, 2) NOT NULL CHECK (minute_price_rub >= 0),
    fixed_fee_rub numeric(8, 2) NOT NULL CHECK (fixed_fee_rub >= 0)
);

CREATE TABLE mart.dim_vehicle (
    vehicle_id integer PRIMARY KEY,
    model text NOT NULL,
    vehicle_class text NOT NULL CHECK (vehicle_class IN ('economy', 'comfort', 'business'))
);

CREATE TABLE mart.dim_date (
    date_key date PRIMARY KEY,
    year smallint NOT NULL,
    month smallint NOT NULL CHECK (month BETWEEN 1 AND 12),
    day smallint NOT NULL CHECK (day BETWEEN 1 AND 31),
    dow smallint NOT NULL CHECK (dow BETWEEN 1 AND 7),
    is_weekend boolean NOT NULL
);

CREATE TABLE mart.fact_trip (
    trip_id bigint PRIMARY KEY,
    trip_date date NOT NULL,
    started_at timestamptz NOT NULL,
    zone_id smallint NOT NULL REFERENCES mart.dim_zone (zone_id),
    tariff_id smallint NOT NULL REFERENCES mart.dim_tariff (tariff_id),
    vehicle_id integer NOT NULL REFERENCES mart.dim_vehicle (vehicle_id),
    revenue_rub numeric(12, 2) NOT NULL CHECK (revenue_rub >= 0),
    duration_min integer NOT NULL CHECK (duration_min BETWEEN 5 AND 240),
    distance_km numeric(8, 2) NOT NULL CHECK (distance_km >= 0),
    overage_flag smallint NOT NULL CHECK (overage_flag IN (0, 1)),
    CONSTRAINT fact_trip_date_is_moscow_calendar CHECK (
        trip_date = (started_at AT TIME ZONE 'Europe/Moscow')::date
    )
);

-- Маркер репликации не входит в отчёт по поездкам. Это отдельная служебная строка.
CREATE TABLE mart.replication_marker (
    marker_code text PRIMARY KEY,
    note text NOT NULL,
    written_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    writer_port integer NOT NULL,
    writer_is_in_recovery boolean NOT NULL
);
