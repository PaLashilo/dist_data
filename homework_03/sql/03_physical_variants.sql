-- Две другие физические организации тех же строк.
-- Сравнение честное только если текст запроса и набор строк не меняются:
--   mart.fact_trip       — исходная куча, без аналитического индекса;
--   mart.fact_trip_idx   — та же куча плюс составной B-tree (zone_id, trip_date);
--   mart.fact_trip_part  — секционирование по месяцу trip_date и тот же составной индекс.
-- Эффект индекса смотрим как idx против fact_trip.
-- Эффект секций смотрим как part против idx (индекс в обоих случаях один и тот же по определению).
-- Разницу part против fact_trip целиком секционированию не приписываем.

-- STEP clone_indexed
-- INCLUDING ALL захватил бы имя индекса первичного ключа fact_trip_pkey,
-- а имена индексов уникальны в схеме. Поэтому копируются только ограничения
-- CHECK и NOT NULL, а ключ и внешние ключи задаются заново.
CREATE TABLE mart.fact_trip_idx (LIKE mart.fact_trip INCLUDING DEFAULTS INCLUDING CONSTRAINTS);
ALTER TABLE mart.fact_trip_idx ADD PRIMARY KEY (trip_id);
ALTER TABLE mart.fact_trip_idx
    ADD FOREIGN KEY (zone_id) REFERENCES mart.dim_zone (zone_id),
    ADD FOREIGN KEY (tariff_id) REFERENCES mart.dim_tariff (tariff_id),
    ADD FOREIGN KEY (vehicle_id) REFERENCES mart.dim_vehicle (vehicle_id);

-- STEP load_indexed
INSERT INTO mart.fact_trip_idx
SELECT *
FROM mart.fact_trip;

-- Равенство zone_id впереди, диапазон trip_date следом.
-- Узкий отчёт: zone_id = константа AND trip_date >= d1 AND trip_date < d2.
-- B-tree хорошо обслуживает равенство по левому столбцу и диапазон по следующему.
-- Широкий отчёт фильтрует только trip_date. Левого zone_id в условии нет,
-- поэтому этот индекс для него не подходит, и последовательное чтение здесь уместно.
-- STEP index_indexed
CREATE INDEX fact_trip_idx_zone_date
    ON mart.fact_trip_idx (zone_id, trip_date);

-- STEP create_partitions
CREATE TABLE mart.fact_trip_part (
    trip_id bigint NOT NULL,
    trip_date date NOT NULL,
    started_at timestamptz NOT NULL,
    zone_id smallint NOT NULL REFERENCES mart.dim_zone (zone_id),
    tariff_id smallint NOT NULL REFERENCES mart.dim_tariff (tariff_id),
    vehicle_id integer NOT NULL REFERENCES mart.dim_vehicle (vehicle_id),
    revenue_rub numeric(12, 2) NOT NULL CHECK (revenue_rub >= 0),
    duration_min integer NOT NULL CHECK (duration_min BETWEEN 5 AND 240),
    distance_km numeric(8, 2) NOT NULL CHECK (distance_km >= 0),
    overage_flag smallint NOT NULL CHECK (overage_flag IN (0, 1)),
    CONSTRAINT fact_trip_part_date_is_moscow_calendar CHECK (
        trip_date = (started_at AT TIME ZONE 'Europe/Moscow')::date
    ),
    -- В секционированной таблице ключ уникальности обязан включать ключ секции.
    PRIMARY KEY (trip_id, trip_date)
) PARTITION BY RANGE (trip_date);

-- Обе границы заданы: левая входит, правая не входит.
CREATE TABLE mart.fact_trip_part_2025_01
    PARTITION OF mart.fact_trip_part
    FOR VALUES FROM ('2025-01-01') TO ('2025-02-01');

CREATE TABLE mart.fact_trip_part_2025_02
    PARTITION OF mart.fact_trip_part
    FOR VALUES FROM ('2025-02-01') TO ('2025-03-01');

CREATE TABLE mart.fact_trip_part_2025_03
    PARTITION OF mart.fact_trip_part
    FOR VALUES FROM ('2025-03-01') TO ('2025-04-01');

CREATE TABLE mart.fact_trip_part_2025_04
    PARTITION OF mart.fact_trip_part
    FOR VALUES FROM ('2025-04-01') TO ('2025-05-01');

CREATE TABLE mart.fact_trip_part_2025_05
    PARTITION OF mart.fact_trip_part
    FOR VALUES FROM ('2025-05-01') TO ('2025-06-01');

CREATE TABLE mart.fact_trip_part_2025_06
    PARTITION OF mart.fact_trip_part
    FOR VALUES FROM ('2025-06-01') TO ('2025-07-01');

-- STEP load_partitions
INSERT INTO mart.fact_trip_part
SELECT *
FROM mart.fact_trip;

-- Тот же составной индекс, что у fact_trip_idx. PostgreSQL строит локальный индекс на каждой секции.
-- STEP index_partitions
CREATE INDEX fact_trip_part_zone_date
    ON mart.fact_trip_part (zone_id, trip_date);

-- STEP analyze
ANALYZE mart.dim_zone;
ANALYZE mart.dim_tariff;
ANALYZE mart.dim_vehicle;
ANALYZE mart.dim_date;
ANALYZE mart.fact_trip;
ANALYZE mart.fact_trip_idx;
ANALYZE mart.fact_trip_part;
