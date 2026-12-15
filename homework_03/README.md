# Домашнее задание 3. Администрирование и оптимизация в PostgreSQL

Витрина поездок учебного каршеринга «Северск Драйв»: измерения плана, индекс, секции, кластер Patroni и восстановление логической копии. Отчёт с числами этого прогона — [report.md](report.md).

## Связь с ДЗ 2

В `PaLashilo/dist_data` на `main` нет витрины второго задания: в дереве только этот README, а соседние ветки `homework_05` и `homework_06` решают другие задачи (кластеризация и распределённые модели). Готовой звезды фактов, которую можно было бы взять как есть, в репозитории нет. Поэтому предметная область задана здесь и помечена как синтетическая. Это не выгрузка реального оператора.

## Источник и контракт результата

Источник — генератор `scripts/generate_mart.py`, seed `20260315`, 1 000 000 поездок с 2025-01-01 включительно по 2025-07-01 не включая. Правила генерации и ограничения записаны в `results/generation_params.json`.

Контракт отчёта не зависит от физической организации таблицы. Оба запроса группируют поездки по району старта и тарифу и считают число поездок, сумму выручки в рублях, среднюю длительность в минутах, средний пробег в километрах и число поездок с превышением включённых минут. Узкий фильтр — неделя `[2025-01-06, 2025-01-13)` и `zone_id = 3`. Широкий — квартал `[2025-01-01, 2025-04-01)`. Календарь — `Europe/Moscow`. Сервер измерений живёт в `Etc/UTC`, дата поездки хранится отдельно и проверяется ограничением.

После индекса и секционирования ответ обязан совпасть с исходным: двусторонний `EXCEPT ALL` и по результату запроса, и по строкам факта. Одного `count(*)` недостаточно, эта проверка тоже сохранена.

## Версии и ресурсы прогона

Стенд: Linux x86_64, 4 vCPU Intel Xeon, 15 ГиБ RAM, без swap. Подробный снимок — `results/environment.txt`.

| Компонент | Версия |
| --- | --- |
| PostgreSQL, `psql`, `pg_dump` | 16.16 (Ubuntu 16.16-0ubuntu0.24.04.1) |
| Patroni | 3.2.2 |
| etcd | 3.4.30 |
| Python | 3.12.3 |
| numpy | 1.26.4 |
| psycopg2 | 2.9.9 |
| Pillow | 10.2.0 |

Параметры сервера измерений, одинаковые для всех вариантов: `shared_buffers = 128MB`, `random_page_cost = 4`, `max_parallel_workers_per_gather = 2`, `TimeZone = Etc/UTC`. В сессии измерений `jit = off`, `enable_seqscan = on`. Последовательное чтение не отключалось. Узлы Patroni: `shared_buffers = 64MB`, `wal_level = replica`, `wal_log_hints = on`, `max_connections = 40`.

Команды `docker` в этой среде не было. Кластер поднят процессами Patroni и etcd на localhost. `docker-compose.yml` описывает тот же состав (etcd и три узла) для машины, где Docker есть; этот файл здесь не запускался.

## Запуск с нуля

Нужны пакеты Ubuntu 24.04: `postgresql-16`, `postgresql-client-16`, `patroni`, `etcd-server`, `python3-psycopg2`, `python3-pil`, `fonts-dejavu-core`, и `numpy`.

```bash
cd homework_03
sudo pg_ctlcluster 16 main start
sudo -u postgres createuser -s "$USER" || true
python3 scripts/run_all.py
```

`run_all.py` по очереди генерирует CSV, пересоздаёт базу `homework03`, строит три физические организации, снимает планы и пять повторов, делает `pg_dump -Fc` и `pg_restore` в `homework03_restored`, проводит опыт двух сессий, поднимает Patroni и рисует PNG. Числа попадают в `results/`, снимки — в `screenshots/`.

По отдельности, если нужно повторить только шаг:

```bash
python3 scripts/generate_mart.py
python3 scripts/load_mart.py
python3 scripts/bench.py
python3 scripts/backup_restore.py
python3 scripts/mvcc_demo.py
python3 scripts/patroni_demo.py
python3 scripts/render_screenshots.py
```

Большой файл факта `data/generated/fact_trip.csv` и двоичный архив `results/restore/homework03.dump` в git не входят: их заново создают команды выше. В репозитории лежит недельный срез `data/control_week.csv` (38 474 строки) — его же скрипт копирует на лидера Patroni.

## Остановка с сохранением данных

```bash
bash scripts/stop_keep_data.sh
```

Скрипт посылает SIGTERM etcd и Patroni и не удаляет каталоги в `runtime/patroni/data`. Базу `homework03` на обычном кластере PostgreSQL он не трогает. Остановить и её, не стирая файлы:

```bash
sudo pg_ctlcluster 16 main stop
```

Повторный `python3 scripts/patroni_demo.py` или `run_all.py` собирает кластер заново и каталог `runtime/patroni/data` при этом очищает. Это уже новый прогон, а не остановка с сохранением.

## Что где лежит

| Путь | Зачем |
| --- | --- |
| `scripts/domain.py` | Районы, тарифы, seed, границы дат. Один источник правил генерации. |
| `scripts/generate_mart.py` | Пишет справочники, миллион поездок и контрольную неделю. |
| `sql/01_schema.sql` | Звезда и исходная куча `mart.fact_trip`. |
| `sql/03_physical_variants.sql` | Копия с индексом и помесячные секции. Шаги `-- STEP` засекаются по отдельности. |
| `sql/04_queries.sql` | Узкий и широкий запросы. `mart.__FACT__` подменяется именем таблицы. |
| `sql/06_cluster_schema.sql` | Та же звезда без секций плюс таблица маркера для реплики. |
| `scripts/bench.py` | `ANALYZE` уже сделан загрузчиком; здесь прогрев, пять `EXPLAIN (ANALYZE, BUFFERS)`, пять получений ответа клиентом, `EXCEPT ALL`. |
| `scripts/backup_restore.py` | `pg_dump -Fc` и проверка второй базы. |
| `scripts/mvcc_demo.py` | Две сессии и ожидание блокировки. |
| `scripts/patroni_demo.py` | etcd, три узла, маркер, switchover, отказ записи в реплику. |
| `config/patroni.yml.template` | Конфиг узла, который скрипт подставляет портами. |
| `results/` | Протоколы этого прогона. |
| `screenshots/` | PNG тех же протоколов: планы до и после, роли и маркер после switchover, проверка восстановленной базы. |
