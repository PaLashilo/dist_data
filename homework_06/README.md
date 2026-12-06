# ДЗ 6. Распределённые линейные модели и деревья

Своя логистическая регрессия на PySpark (без `LogisticRegression`), контрольный `LogisticRegression` Spark ML и `RandomForestClassifier`. Данные — 10 млн строк генератора семинара 9. Отбор идёт по проверочной части, итоговые числа — по одной и той же тестовой части и одному коду метрик.

## Как устроен код

Читать стоит в таком порядке.

1. `src/data.py` — генератор семинара: `xxhash64` по `id`, пять признаков, метка `score > 0.7`, бакет `split` на 70/15/15.
2. `src/distributed_logreg.py` — формула потерь, устойчивые сигмоида и логарифмическая потеря, суммы градиента по разделу, широковещательная рассылка `w` и `b`, `treeAggregate`, шаг с L2, ранняя остановка. Контрольный Spark LR тоже запускается отсюда.
3. `src/metrics.py` — общий расчёт PR-AUC, ROC-AUC, логарифмической потери, точности и полноты. Правило итогового выбора тоже здесь.
4. `src/train_random_forest.py` — сетка леса из `configs/random_forest.json`. Тестовый parquet этот модуль не открывает.
5. `src/evaluate.py` — три уже выбранные модели на тестовой части, серия порогов только на проверочной части, `results/metrics.json`.
6. `src/build_report.py` — собирает `report.md` из файлов `results/`, без ручного переписывания чисел.

Сырые времена лежат в `results/raw_measurements.csv`. Кривая выбранной конфигурации SGD — в `results/learning_curve.csv`.

## Окружение

Python 3.12, Java 21, PySpark 3.5.7, pandas (его импортирует `pyspark.ml.functions`). Обучение рассчитано на `local[4]`, 8 ГБ драйверу, 32 раздела. Это одна JVM и четыре потока, не кластер из нескольких машин. Команды запускать из каталога `homework_06`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=.
```

`PYTHONPATH` нужен и исполнителям Spark: сессия добавляет корень задания сама, если запускать модули как `python3 -m src....`. На этой машине интерпретатор называется `python3`.

## Команды

Подготовка данных (10 млн строк, профиль частей, parquet в `data/`, профиль в `results/data_profile.json`):

```bash
python3 -m src.data
```

Повторная генерация: `python3 -m src.data --force`.

Тесты на маленьких массивах, без 10 млн строк:

```bash
python3 -m pytest -q --junitxml=results/pytest_junit.xml
```

Своя логистическая регрессия, сетка шага и L2, контрольный Spark LR:

```bash
python3 -m src.distributed_logreg
```

Случайный лес по заранее записанной сетке:

```bash
python3 -m src.train_random_forest
```

Общая тестовая оценка, таблица сравнения и выбор модели:

```bash
python3 -m src.evaluate
```

Отчёт:

```bash
python3 -m src.build_report
```

Порядок именно такой: каждая следующая команда читает файлы предыдущей. Тестовая часть участвует только в `src.evaluate`.
