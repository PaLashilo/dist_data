-- Слои хранилища экзамена: Raw → ODS → DDS → вход PySpark → витрина DM.
-- Смысл строки и ключ каждого набора описаны в README и в отчёте.

CREATE SCHEMA IF NOT EXISTS meta;
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS ods;
CREATE SCHEMA IF NOT EXISTS dds;
CREATE SCHEMA IF NOT EXISTS stg;
CREATE SCHEMA IF NOT EXISTS dm;

-- Журнал запусков DAG. Одна строка = один запуск; ключ run_id.
CREATE TABLE IF NOT EXISTS meta.pipeline_runs (
    run_id          TEXT PRIMARY KEY,
    as_of           DATE NOT NULL,
    csv_path        TEXT NOT NULL,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at     TIMESTAMPTZ,
    status          TEXT NOT NULL,
    failure_reason  TEXT
);

-- Указатель на последнюю успешную публикацию среза.
-- Одна строка = один as_of; ключ as_of. При ошибке строка не меняется.
CREATE TABLE IF NOT EXISTS dm.publication (
    as_of         DATE PRIMARY KEY,
    run_id        TEXT NOT NULL REFERENCES meta.pipeline_runs (run_id),
    published_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    k_selected    INTEGER NOT NULL,
    data_version  TEXT NOT NULL
);

-- Raw: одна строка = одна строка CSV как есть, включая точные повторы.
-- Ключ: (batch_id, source_row_number).
CREATE TABLE IF NOT EXISTS raw.orders (
    batch_id           TEXT NOT NULL,
    as_of              DATE NOT NULL,
    loaded_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    source_row_number  INTEGER NOT NULL,
    order_id           TEXT,
    customer_id        TEXT,
    order_date         TEXT,
    amount_rub         TEXT,
    status             TEXT,
    PRIMARY KEY (batch_id, source_row_number)
);

-- Конфликты order_id: одна строка = один проблемный заказ запуска.
CREATE TABLE IF NOT EXISTS ods.order_conflicts (
    run_id       TEXT NOT NULL,
    as_of        DATE NOT NULL,
    order_id     TEXT,
    variants     JSONB NOT NULL,
    recorded_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, order_id)
);

-- ODS: одна строка = один заказ после удаления точных дублей.
-- Ключ: (run_id, order_id). Внутри запуска order_id уникален.
CREATE TABLE IF NOT EXISTS ods.orders (
    run_id       TEXT NOT NULL,
    as_of        DATE NOT NULL,
    order_id     BIGINT NOT NULL,
    customer_id  BIGINT NOT NULL,
    order_date   DATE NOT NULL,
    amount_rub   INTEGER NOT NULL,
    status       TEXT NOT NULL,
    PRIMARY KEY (run_id, order_id),
    CHECK (order_id > 0),
    CHECK (customer_id > 0),
    CHECK (amount_rub > 0),
    CHECK (status IN ('paid', 'cancelled'))
);

-- DDS измерение: одна строка = один покупатель, встретившийся в очищенных заказах запуска.
-- Ключ: (run_id, customer_id).
CREATE TABLE IF NOT EXISTS dds.dim_customers (
    run_id       TEXT NOT NULL,
    as_of        DATE NOT NULL,
    customer_id  BIGINT NOT NULL,
    PRIMARY KEY (run_id, customer_id)
);

-- DDS факт: одна строка = один очищенный заказ.
-- Ключ: (run_id, order_id). Связь с клиентом: FK (run_id, customer_id).
CREATE TABLE IF NOT EXISTS dds.fct_orders (
    run_id       TEXT NOT NULL,
    as_of        DATE NOT NULL,
    order_id     BIGINT NOT NULL,
    customer_id  BIGINT NOT NULL,
    order_date   DATE NOT NULL,
    amount_rub   INTEGER NOT NULL,
    status       TEXT NOT NULL,
    PRIMARY KEY (run_id, order_id),
    FOREIGN KEY (run_id, customer_id)
        REFERENCES dds.dim_customers (run_id, customer_id)
);

-- Вход PySpark: одна строка = один покупатель с оплатой в [as_of-90d, as_of).
-- Ключ: (run_id, customer_id). Октябрьские поля сюда не входят.
CREATE TABLE IF NOT EXISTS dds.rfm_features (
    run_id          TEXT NOT NULL,
    as_of           DATE NOT NULL,
    customer_id     BIGINT NOT NULL,
    r_days          INTEGER NOT NULL,
    f_orders        INTEGER NOT NULL,
    m_rub           BIGINT NOT NULL,
    last_paid_date  DATE NOT NULL,
    PRIMARY KEY (run_id, customer_id),
    CHECK (r_days >= 1),
    CHECK (f_orders >= 1),
    CHECK (m_rub > 0)
);

-- Параметры z-score: одна строка = один признак запуска.
CREATE TABLE IF NOT EXISTS dds.scaler_params (
    run_id     TEXT NOT NULL,
    as_of      DATE NOT NULL,
    feature    TEXT NOT NULL,
    mean       DOUBLE PRECISION NOT NULL,
    stddev     DOUBLE PRECISION NOT NULL,
    n_rows     INTEGER NOT NULL,
    PRIMARY KEY (run_id, feature)
);

-- Черновик витрины текущего запуска. Публикация копирует его только после DQ.
CREATE TABLE IF NOT EXISTS stg.customer_segments (
    run_id            TEXT NOT NULL,
    as_of             DATE NOT NULL,
    data_version      TEXT NOT NULL,
    k                 INTEGER NOT NULL,
    customer_id       BIGINT NOT NULL,
    segment_id        INTEGER NOT NULL,
    r_days            INTEGER NOT NULL,
    f_orders          INTEGER NOT NULL,
    m_rub             BIGINT NOT NULL,
    oct_orders        INTEGER NOT NULL,
    oct_revenue_rub   BIGINT NOT NULL,
    PRIMARY KEY (run_id, customer_id)
);

CREATE TABLE IF NOT EXISTS stg.model_metrics (
    run_id       TEXT NOT NULL,
    as_of        DATE NOT NULL,
    data_version TEXT NOT NULL,
    k            INTEGER NOT NULL,
    seed         INTEGER NOT NULL,
    max_iter     INTEGER NOT NULL,
    init_mode    TEXT NOT NULL,
    distance     TEXT NOT NULL,
    n_partitions INTEGER NOT NULL,
    sse          DOUBLE PRECISION NOT NULL,
    silhouette   DOUBLE PRECISION NOT NULL,
    is_selected  BOOLEAN NOT NULL,
    PRIMARY KEY (run_id, k)
);

CREATE TABLE IF NOT EXISTS stg.segment_sizes (
    run_id       TEXT NOT NULL,
    as_of        DATE NOT NULL,
    k            INTEGER NOT NULL,
    segment_id   INTEGER NOT NULL,
    n_customers  INTEGER NOT NULL,
    PRIMARY KEY (run_id, k, segment_id)
);

-- Назначения обоих k нужны для размеров сегментов и сравнения запусков.
CREATE TABLE IF NOT EXISTS stg.cluster_assignments (
    run_id       TEXT NOT NULL,
    as_of        DATE NOT NULL,
    k            INTEGER NOT NULL,
    customer_id  BIGINT NOT NULL,
    segment_id   INTEGER NOT NULL,
    PRIMARY KEY (run_id, k, customer_id)
);

-- История успешных публикаций. Текущая витрина — VIEW на последний успех.
CREATE TABLE IF NOT EXISTS dm.customer_segments_hist (
    run_id            TEXT NOT NULL,
    as_of             DATE NOT NULL,
    data_version      TEXT NOT NULL,
    k                 INTEGER NOT NULL,
    customer_id       BIGINT NOT NULL,
    segment_id        INTEGER NOT NULL,
    r_days            INTEGER NOT NULL,
    f_orders          INTEGER NOT NULL,
    m_rub             BIGINT NOT NULL,
    oct_orders        INTEGER NOT NULL,
    oct_revenue_rub   BIGINT NOT NULL,
    PRIMARY KEY (run_id, as_of, customer_id)
);

CREATE TABLE IF NOT EXISTS dm.model_metrics_hist (
    run_id       TEXT NOT NULL,
    as_of        DATE NOT NULL,
    data_version TEXT NOT NULL,
    k            INTEGER NOT NULL,
    seed         INTEGER NOT NULL,
    max_iter     INTEGER NOT NULL,
    init_mode    TEXT NOT NULL,
    distance     TEXT NOT NULL,
    n_partitions INTEGER NOT NULL,
    sse          DOUBLE PRECISION NOT NULL,
    silhouette   DOUBLE PRECISION NOT NULL,
    is_selected  BOOLEAN NOT NULL,
    PRIMARY KEY (run_id, as_of, k)
);

CREATE TABLE IF NOT EXISTS dm.segment_sizes_hist (
    run_id       TEXT NOT NULL,
    as_of        DATE NOT NULL,
    k            INTEGER NOT NULL,
    segment_id   INTEGER NOT NULL,
    n_customers  INTEGER NOT NULL,
    PRIMARY KEY (run_id, as_of, k, segment_id)
);

CREATE TABLE IF NOT EXISTS dm.cluster_assignments_hist (
    run_id       TEXT NOT NULL,
    as_of        DATE NOT NULL,
    k            INTEGER NOT NULL,
    customer_id  BIGINT NOT NULL,
    segment_id   INTEGER NOT NULL,
    PRIMARY KEY (run_id, as_of, k, customer_id)
);

CREATE TABLE IF NOT EXISTS dm.scaler_params_hist (
    run_id     TEXT NOT NULL,
    as_of      DATE NOT NULL,
    feature    TEXT NOT NULL,
    mean       DOUBLE PRECISION NOT NULL,
    stddev     DOUBLE PRECISION NOT NULL,
    n_rows     INTEGER NOT NULL,
    PRIMARY KEY (run_id, as_of, feature)
);

-- Счётчики нарушений: одна строка = одно правило одного запуска.
CREATE TABLE IF NOT EXISTS dm.dq_checks (
    run_id           TEXT NOT NULL,
    as_of            DATE NOT NULL,
    check_name       TEXT NOT NULL,
    violation_count  BIGINT NOT NULL,
    details          TEXT,
    checked_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, check_name)
);

-- Материализованный снимок текущей витрины для аналитики и SQL-эксперимента.
CREATE TABLE IF NOT EXISTS dm.customer_segments_pub (
    as_of             DATE NOT NULL,
    run_id            TEXT NOT NULL,
    data_version      TEXT NOT NULL,
    k                 INTEGER NOT NULL,
    customer_id       BIGINT NOT NULL,
    segment_id        INTEGER NOT NULL,
    r_days            INTEGER NOT NULL,
    f_orders          INTEGER NOT NULL,
    m_rub             BIGINT NOT NULL,
    oct_orders        INTEGER NOT NULL,
    oct_revenue_rub   BIGINT NOT NULL,
    PRIMARY KEY (as_of, customer_id)
);

CREATE OR REPLACE VIEW dm.customer_segments AS
SELECT h.as_of,
       h.run_id,
       h.data_version,
       h.k,
       h.customer_id,
       h.segment_id,
       h.r_days,
       h.f_orders,
       h.m_rub,
       h.oct_orders,
       h.oct_revenue_rub
FROM dm.customer_segments_hist h
JOIN dm.publication p
  ON p.as_of = h.as_of
 AND p.run_id = h.run_id;

CREATE OR REPLACE VIEW dm.model_metrics AS
SELECT h.*
FROM dm.model_metrics_hist h
JOIN dm.publication p
  ON p.as_of = h.as_of
 AND p.run_id = h.run_id;

CREATE OR REPLACE VIEW dm.segment_sizes AS
SELECT h.*
FROM dm.segment_sizes_hist h
JOIN dm.publication p
  ON p.as_of = h.as_of
 AND p.run_id = h.run_id;

CREATE OR REPLACE VIEW dm.scaler_params AS
SELECT h.*
FROM dm.scaler_params_hist h
JOIN dm.publication p
  ON p.as_of = h.as_of
 AND p.run_id = h.run_id;

CREATE OR REPLACE VIEW ods.orders_current AS
SELECT o.*
FROM ods.orders o
JOIN dm.publication p
  ON p.run_id = o.run_id;

CREATE OR REPLACE VIEW dds.fct_orders_current AS
SELECT f.*
FROM dds.fct_orders f
JOIN dm.publication p
  ON p.run_id = f.run_id;

CREATE OR REPLACE VIEW dds.rfm_features_current AS
SELECT r.*
FROM dds.rfm_features r
JOIN dm.publication p
  ON p.run_id = r.run_id;
