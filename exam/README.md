# Экзамен. Построение хранилища данных и сегментация покупателей

**Пашинская Пелагея**, группа **МПМИИ251**.  
Курс «Современные технологии хранения данных», ВШЭ МИЭМ, осень 2026.

Один DAG Airflow `exam_customer_segmentation` загружает `orders.csv` в PostgreSQL, чистит ODS, строит DDS, считает RFM и KMeans в PySpark и публикует витрину только после проверок качества.

## Что перенесено из прошлых домашних работ

В `main` этого репозитория до экзамена был только пустой README. Соседние ветки содержат прошлые ДЗ; из них взяты приёмы, а не готовые пайплайны:

- из `homework_03` (`cursor/homework-03-postgres-df18`) — локальный PostgreSQL 16, `EXPLAIN (ANALYZE, BUFFERS)`, сравнение плана до и после индекса, фиксация `shared hit`;
- из `homework_05` (`cursor/homework-05-kmeans-16c2`) — локальная сессия PySpark 3.5.x, `spark.driver.host=127.0.0.1`, отключение UI, фиксированный seed;
- из `homework_06` / `homework_07` — раскладка `src/`, `tests/`, `results/` и pytest.

Слои Raw/ODS/DDS/DM, DAG Airflow, конфликт `order_id`, атомарная публикация и RFM-когорта написаны для этого экзамена. Своя реализация KMeans из ДЗ 5 здесь не используется: задание требует `pyspark.ml.clustering.KMeans`.

## Версии на стенде прогона

| Компонент | Версия |
| --- | --- |
| Ubuntu | 24.04 |
| Python | 3.12.3 |
| Java | OpenJDK 21.0.13 |
| PostgreSQL | 16.16 |
| Apache Airflow | 2.11.1, SequentialExecutor, metadata в БД `airflow_meta` |
| PySpark | 3.5.6, `local[2]` |
| pandas | 3.1.2 |
| numpy | 2.5.5 |

Параметры среза по умолчанию: `as_of=2026-10-01`, `csv_path=exam/data/orders.csv`.  
Окна: история `[2026-07-03, 2026-10-01)`, октябрь `[2026-10-01, 2026-11-01)`.

## Установка и запуск с нуля

Нужны права `sudo` для пакетов PostgreSQL и Java. Команды ниже рассчитаны на Ubuntu 24.04 и пользователя, который станет владельцем локальных БД через peer-аутентификацию. Пароль в репозиторий не кладётся.

```bash
cd exam
bash scripts/setup.sh
source scripts/airflow_env.sh
# планировщик в отдельном терминале
airflow scheduler
```

`setup.sh` ставит PostgreSQL при необходимости, создаёт базы `exam_dwh` и `airflow_meta`, собирает `.venv`, ставит Airflow 2.11.1 по constraints, PySpark и выполняет `airflow db migrate`.

Опционально Postgres можно поднять через `docker compose up -d` из `exam/docker-compose.yml`. Тогда задайте `EXAM_PG_DSN` и строку Airflow на пользователя `exam`. На стенде экзамена Docker не использовался: Postgres установлен пакетом Ubuntu.

### Три контрольных запуска

Во втором терминале, после старта scheduler:

```bash
cd exam
source scripts/airflow_env.sh
airflow dags unpause exam_customer_segmentation

# запуск 1
airflow dags trigger exam_customer_segmentation --run-id run1_normal \
  --conf '{"as_of":"2026-10-01","csv_path":"'"$PWD"'/data/orders.csv"}'

# запуск 2, те же параметры
airflow dags trigger exam_customer_segmentation --run-id run2_repeat \
  --conf '{"as_of":"2026-10-01","csv_path":"'"$PWD"'/data/orders.csv"}'

# конфликтный файл
python scripts/make_conflict_csv.py
airflow dags trigger exam_customer_segmentation --run-id run3_conflict \
  --conf '{"as_of":"2026-10-01","csv_path":"'"$PWD"'/data/orders_conflict.csv"}'
```

Дождитесь статуса `success` у первых двух запусков и `failed` у третьего:

```bash
airflow dags list-runs -d exam_customer_segmentation -o plain
airflow tasks states-for-dag-run exam_customer_segmentation run1_normal
```

Независимая сверка, сравнение публикаций и SQL-эксперимент:

```bash
python scripts/independent_check.py --out results/run1/independent_check.json
python scripts/compare_publications.py \
  --run-a 2026-10-01_run1_normal \
  --run-b 2026-10-01_run2_repeat \
  --out results/run2/compare_run1_run2.json
python scripts/sql_experiment.py
python -m pytest -q tests
```

`make_conflict_csv.py` копирует `data/orders.csv` и дописывает первую строку данных с тем же `order_id=26774` и суммой `1301` вместо `1300`.

## Проверочный SQL

Файл `sql/02_check_publication.sql` возвращает обе модели среза и размеры сегментов выбранной модели без размножения строк:

```sql
SELECT
    'model'::text AS row_kind,
    m.as_of, m.run_id, m.k,
    NULL::integer AS segment_id,
    NULL::integer AS n_customers,
    m.sse, m.silhouette, m.is_selected
FROM dm.model_metrics m
WHERE m.as_of = DATE '2026-10-01'
UNION ALL
SELECT
    'selected_segment'::text,
    s.as_of, s.run_id, s.k, s.segment_id, s.n_customers,
    NULL, NULL, TRUE
FROM dm.segment_sizes s
JOIN dm.model_metrics m
  ON m.as_of = s.as_of AND m.run_id = s.run_id AND m.k = s.k
WHERE s.as_of = DATE '2026-10-01' AND m.is_selected
ORDER BY row_kind, k, segment_id;
```

Аналитика: `sql/03_segment_profiles.sql` и `sql/04_october_behavior.sql`.

## Слои и ключи

| Слой | Объект | Смысл одной строки | Ключ |
| --- | --- | --- | --- |
| Raw | `raw.orders` | строка CSV как есть, включая точные повторы | `(batch_id, source_row_number)` |
| ODS | `ods.orders` | очищенный заказ после удаления точных дублей | `(run_id, order_id)` |
| DDS | `dds.dim_customers` | покупатель из очищенных заказов | `(run_id, customer_id)` |
| DDS | `dds.fct_orders` | заказ со ссылкой на клиента | `(run_id, order_id)`, FK на клиента |
| Вход Spark | `dds.rfm_features` | покупатель с оплатой в 90 днях до среза | `(run_id, customer_id)` |
| Витрина | `dm.customer_segments` | клиент выбранной модели на дату среза | `(as_of, customer_id)` через VIEW на последний успешный `run_id` |
| Метрики | `dm.model_metrics` | одна модель `k` на дату среза | `(as_of, k)` в текущей публикации |
| DQ | `dm.dq_checks` | одно правило одного запуска | `(run_id, check_name)` |

Публикация атомарно обновляет `dm.publication`. VIEW витрины читают только этот указатель, поэтому неуспешный запуск не прячет прошлую корректную версию.

## Карта каталога

| Путь | Зачем |
| --- | --- |
| `dags/exam_customer_segmentation.py` | DAG: Raw → ODS → DDS → Spark → DQ → публикация |
| `src/pipeline.py` | шаги хранилища и проверки |
| `src/spark_job.py` | RFM, z-score, KMeans `k=2` и `k=4` |
| `sql/` | схема, проверочный и аналитический SQL, планы эксперимента |
| `scripts/` | установка, конфликтный CSV, независимая сверка, сравнение запусков |
| `results/` | статусы Airflow, логи, ответы SQL, планы, сравнение запусков |
| `report_exam.md` / `report_exam.pdf` | отчёт |
