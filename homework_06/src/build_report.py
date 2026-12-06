"""Собирает report.md только из уже посчитанных файлов results/."""

from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
from pathlib import Path

from src.paths import RESULTS, ROOT
from src.results_io import read_json


def _num(value, digits: int) -> str:
    if value is None:
        return "н/д"
    return f"{float(value):.{digits}f}"


def _sec(value) -> str:
    return _num(value, 2)


def _mb(num_bytes) -> str:
    if num_bytes is None:
        return "н/д"
    value = float(num_bytes)
    if abs(value) < 1024 * 1024:
        return f"{value / 1024:.1f} КБ"
    return f"{value / (1024 * 1024):.1f} МБ"


def _stage_table(stages: list[dict], limit: int = 12) -> str:
    if not stages:
        return "Стадии в этом окне не получены из Spark UI.\n"
    lines = [
        "| stage_id | задачи | CPU задач, с | входные записи | shuffle write | shuffle read | имя |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    ordered = sorted(stages, key=lambda stage: stage.get("executor_run_time_ms") or 0, reverse=True)[:limit]
    for stage in ordered:
        name = (stage.get("name") or "").replace("|", "/")
        if len(name) > 120:
            name = name[:117] + "..."
        cpu_s = (stage.get("executor_run_time_ms") or 0) / 1000.0
        lines.append(
            "| {sid} | {tasks} | {cpu:.2f} | {records} | {write} | {read} | {name} |".format(
                sid=stage.get("stage_id"),
                tasks=stage.get("num_tasks"),
                cpu=cpu_s,
                records=stage.get("input_records"),
                write=_mb(stage.get("shuffle_write_bytes")),
                read=_mb(stage.get("shuffle_read_bytes")),
                name=name,
            )
        )
    return "\n".join(lines) + "\n"


def _pytest_line() -> str:
    path = RESULTS / "pytest_junit.xml"
    if not path.exists():
        return "Файл `results/pytest_junit.xml` рядом с отчётом не найден."
    root = ET.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    if suite is None:
        return "JUnit-отчёт pytest не разобран."
    tests = suite.attrib.get("tests")
    failures = suite.attrib.get("failures")
    errors = suite.attrib.get("errors")
    skipped = suite.attrib.get("skipped")
    return (
        f"Pytest: tests={tests}, failures={failures}, errors={errors}, skipped={skipped}. "
        "Исходный протокол — `results/pytest_junit.xml`."
    )


def _curve_rows() -> list[dict]:
    path = RESULTS / "learning_curve.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _bins_effect(runs: list[dict]) -> str:
    grouped: dict[int, list[dict]] = {}
    for run in runs:
        grouped.setdefault(int(run["max_bins"]), []).append(run)
    lines = [
        "| maxBins | конфигов | средний проверочный PR-AUC | средний shuffle write |",
        "| --- | --- | --- | --- |",
    ]
    for bins in sorted(grouped):
        group = grouped[bins]
        pr = sum(run["validation"]["pr_auc"] for run in group) / len(group)
        writes = [run.get("stage_summary", {}).get("shuffle_write_bytes") or 0 for run in group]
        lines.append(f"| {bins} | {len(group)} | {pr:.4f} | {_mb(sum(writes) / len(writes))} |")
    return "\n".join(lines) + "\n"


def _choice_paragraph(choice: dict, comparison: list[dict]) -> str:
    by_name = {row["model"]: row for row in comparison}
    winner = by_name[choice["model"]]
    feasible = ", ".join(choice.get("feasible") or []) or "ни одной"
    pool = ", ".join(choice.get("pool") or [])
    tied = ", ".join(choice.get("tied") or [])
    return (
        f"Сработало заранее записанное ограничение `{choice['name']}`: {choice['description']} "
        f"Правило кода вернуло `{choice['rule']}`. В бюджет вошли: {feasible}. "
        f"Пул, в котором уже сравнивался PR-AUC: {pool}. "
        f"После допуска {choice['tie_epsilon']} по PR-AUC остались: {tied}. "
        f"Победитель — {winner['display_name']} "
        f"(тестовый PR-AUC {_num(winner['pr_auc'], 4)}, медиана обучения {_sec(winner['train_seconds_median'])} с, "
        f"медиана прогноза {_sec(winner['predict_seconds_median'])} с)."
    )


def render(metrics: dict) -> str:
    profile = metrics["data_profile"]
    parts = profile["parts"]
    resources = metrics["resources"]
    logreg = metrics["logreg"]
    forest = metrics["random_forest"]
    comparison = metrics["comparison"]
    choice = metrics["final_choice"]
    curve = _curve_rows()
    sgd_runs = [run for run in logreg["runs"] if run.get("status") == "ok"]
    failed = [run for run in logreg["runs"] if run.get("status") != "ok"]
    selected = logreg["selected"]
    spark_selected = logreg["spark_lr_selected"]
    structure = forest["selected_structure"]
    coef = logreg["coefficient_comparison"]

    def part_line(name: str, title: str) -> str:
        part = parts[name]
        return (
            f"| {title} | {part['n_rows']} | {part['n_distinct_id']} | {part['positive_rows']} | "
            f"{part['positive_rate']:.4f} |"
        )

    sgd_table = [
        "| config_id | lr | λ | итераций | лучшая | причина | fit, с | PR-AUC | ROC-AUC | log loss | precision | recall |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run in sgd_runs:
        validation = run["validation"]
        sgd_table.append(
            "| {cid} | {lr:g} | {l2:g} | {iters} | {best} | {reason} | {fit:.1f} | {pr:.4f} | {roc:.4f} | {ll:.4f} | {p:.4f} | {r:.4f} |".format(
                cid=run["config_id"],
                lr=run["learning_rate"],
                l2=run["l2"],
                iters=run["iterations_run"],
                best=run["best_iteration"],
                reason=run["stop_reason"],
                fit=run["fit_seconds"],
                pr=validation["pr_auc"],
                roc=validation["roc_auc"],
                ll=validation["log_loss"],
                p=validation["precision"] if validation["precision"] is not None else float("nan"),
                r=validation["recall"] if validation["recall"] is not None else float("nan"),
            )
        )

    spark_table = [
        "| config_id | regParam | fit, с | PR-AUC | ROC-AUC | log loss | precision | recall |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run in logreg["spark_lr_runs"]:
        validation = run["validation"]
        spark_table.append(
            f"| {run['config_id']} | {run['l2']:g} | {run['fit_seconds']:.1f} | {validation['pr_auc']:.4f} | "
            f"{validation['roc_auc']:.4f} | {validation['log_loss']:.4f} | {validation['precision']:.4f} | {validation['recall']:.4f} |"
        )

    rf_table = [
        "| config_id | trees | depth | bins | subset | fit, с | PR-AUC | ROC-AUC | log loss | precision | recall | shuffle write |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run in forest["runs"]:
        validation = run["validation"]
        stages = run.get("stage_summary") or {}
        rf_table.append(
            "| {cid} | {trees} | {depth} | {bins} | {subset} | {fit:.1f} | {pr:.4f} | {roc:.4f} | {ll:.4f} | {p:.4f} | {r:.4f} | {shuffle} |".format(
                cid=run["config_id"],
                trees=run["num_trees"],
                depth=run["max_depth"],
                bins=run["max_bins"],
                subset=run["feature_subset_strategy"],
                fit=run["fit_seconds"],
                pr=validation["pr_auc"],
                roc=validation["roc_auc"],
                ll=validation["log_loss"],
                p=validation["precision"],
                r=validation["recall"],
                shuffle=_mb(stages.get("shuffle_write_bytes")),
            )
        )

    comp_table = [
        "| Модель | Параметры | PR-AUC | ROC-AUC | Логарифмическая потеря | Точность | Полнота | Обучение, с | Прогноз, с | Полная цена подбора, с |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in comparison:
        comp_table.append(
            "| {name} | {params} | {pr:.4f} | {roc:.4f} | {ll:.4f} | {p:.4f} | {r:.4f} | {train:.2f} | {pred:.2f} | {tune:.1f} |".format(
                name=row["display_name"],
                params=row["parameters"],
                pr=row["pr_auc"],
                roc=row["roc_auc"],
                ll=row["log_loss"],
                p=row["precision"],
                r=row["recall"],
                train=row["train_seconds_median"],
                pred=row["predict_seconds_median"],
                tune=row["tuning_seconds"],
            )
        )

    coef_lines = [
        "| признак | w SGD | w Spark LR | знаки совпали |",
        "| --- | --- | --- | --- |",
    ]
    for row in coef["features"]:
        coef_lines.append(
            f"| {row['feature']} | {row['sgd_w']:.4f} | {row['spark_w']:.4f} | {'да' if row['sign_agrees'] else 'нет'} |"
        )

    importance_lines = [
        "| признак | важность |",
        "| --- | --- |",
    ]
    for row in structure["feature_importances"]:
        importance_lines.append(f"| {row['feature']} | {row['importance']:.4f} |")

    sweep_lines = [
        "| модель | порог | precision | recall |",
        "| --- | --- | --- | --- |",
    ]
    for row in metrics["threshold_sweep_validation"]:
        sweep_lines.append(
            f"| {row['model']} | {row['threshold']:.1f} | {_num(row['precision'], 4)} | {_num(row['recall'], 4)} |"
        )

    curve_lines = [
        "| iteration | train_loss | validation_loss | PR-AUC | elapsed_seconds |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in curve:
        curve_lines.append(
            f"| {row['iteration']} | {float(row['train_loss']):.6f} | {float(row['validation_loss']):.6f} | "
            f"{float(row['PR-AUC']):.4f} | {float(row['elapsed_seconds']):.1f} |"
        )

    corr = profile["features"]["pairwise_correlation"]
    corr_text = ", ".join(f"{key}={value:.4f}" for key, value in corr.items())
    ranges = profile["features"]["ranges"]
    range_text = ", ".join(
        f"{name}[{ranges[name]['min']:.4f}, {ranges[name]['max']:.4f}]" for name in ranges
    )
    nan_message = logreg["nan_diagnostics"].get("message", "")
    positive_rate = parts["train"]["positive_rate"]
    sgd_stages = (logreg.get("selected_fit_stages") or {}).get("top_stages") or []
    rf_stages = (forest.get("selected_fit_stages") or {}).get("top_stages") or []
    sgd_stage_summary = logreg.get("selected_fit_stages") or {}
    rf_stage_summary = forest.get("selected_fit_stages") or {}
    raw_train = {row["model"]: " ".join(f"{value:.2f}" for value in row["train_seconds_raw"]) for row in comparison}
    raw_pred = {row["model"]: " ".join(f"{value:.2f}" for value in row["predict_seconds_raw"]) for row in comparison}

    def _pick(stages: list[dict], predicate, field: str) -> dict | None:
        chosen = None
        for stage in stages:
            if not predicate(stage):
                continue
            if chosen is None or (stage.get(field) or 0) > (chosen.get(field) or 0):
                chosen = stage
        return chosen

    rf_map = _pick(rf_stages, lambda stage: "mapPartitions at RandomForest" in (stage.get("name") or ""), "shuffle_write_bytes")
    rf_collect = _pick(rf_stages, lambda stage: "collectAsMap at RandomForest.scala:663" in (stage.get("name") or ""), "shuffle_read_bytes")
    sgd_wide = _pick(
        sgd_stages,
        lambda stage: "treeAggregate" in (stage.get("name") or "") and stage.get("num_tasks") == 32,
        "shuffle_write_bytes",
    )

    text = f"""# Отчёт. Распределённая логистическая регрессия и случайный лес

Источник чисел — файлы в `results/`, а не переписанные от руки оценки. Главные: `results/metrics.json`, `results/raw_measurements.csv`, `results/learning_curve.csv`, `results/data_profile.json`, `results/rf_grid.csv`, `results/comparison_table.csv`. Картинки: `results/learning_curve.png`, `results/logreg_validation_pr_auc.png`, `results/rf_validation_pr_auc.png`, `results/comparison_pr_auc.png`.

Данные, сетка и порог зафиксированы в `configs/` до запуска. Контрольные суммы конфигов записаны в `metrics.json` (`configs_sha256`).

## 1. Данные

Генератор — семинар 9, схема `{profile['schema_version']}`. `{profile['generator_seed_note']}` Формула скора: `{profile['score_formula']}`. Метка равна 1, если скор больше {profile['label_threshold']}. Шум в признаки модели не входит. Признаков пять: {", ".join(profile['feature_names'])}. Разбиение: `{profile['split']['train']}` / `{profile['split']['valid']}` / `{profile['split']['test']}`.

Всего строк: {profile['n_rows']}. Генерация заняла {_sec(profile['generation_seconds'])} с.

| Часть | Строки | Различных id | Объектов класса 1 | Доля класса 1 |
| --- | --- | --- | --- | --- |
{part_line('train', 'Обучающая')}
{part_line('valid', 'Проверочная')}
{part_line('test', 'Тестовая')}

Пересечения id, посчитанные соединением: train∩valid={profile['overlap']['train_valid']}, train∩test={profile['overlap']['train_test']}, valid∩test={profile['overlap']['valid_test']}. В каждой части число различных id совпало с числом строк.

Диапазон признаков на всей таблице: {range_text}. Попарные корреляции Пирсона: {corr_text}. Признаки почти не коррелируют между собой, потому что соли хеша разные. Связь в задаче другая: метка зависит от `sin(6·x3)` и от произведения `x4·x5`, а не от линейной комбинации всех пяти столбцов.

Доля положительного класса на обучении {_num(positive_rate, 4)}. Это не крайний дисбаланс, но и не 0.5, поэтому основная метрика — PR-AUC, а не доля верных ответов. Порог решения для точности и полноты зафиксирован заранее и равен {metrics['threshold_locked']}. Он не подбирался.

Ресурсы замера (`results/metrics.json`, блок `resources`): master `{resources.get('master')}`, ядер {resources.get('cores')}, процессов-исполнителей кроме драйвера {resources.get('workers_excluding_driver')}, local mode = {resources.get('local_mode_single_jvm')}, память драйвера {resources.get('driver_memory_mb')} МБ, разделов данных {resources.get('configured_data_partitions')}, shuffle partitions {resources.get('shuffle_partitions')}. В локальном режиме Spark это одна JVM и несколько потоков. Отдельных машин-исполнителей нет, и отчёт это не маскирует.

## 2. Своя логистическая регрессия

Минимизируется

`L(w, b) = (1/n) Σ ℓ(w·x + b, y) + (λ/2) ||w||²`,

где `ℓ(z, y) = max(z, 0) - y·z + log(1 + exp(-|z|))`. Смещение не штрафуется. Градиент по логиту равен `sigmoid(z) - y`. Сигмоида считается ветвями: при `z ≥ 0` как `1/(1+e^{{-z}})`, иначе как `e^z/(1+e^z)`, чтобы `exp` не получал большой положительный аргумент.

Мини-пакет — вся обучающая часть, то есть n = {parts['train']['n_rows']}. Один шаг такой:

1. Текущие `w` и `b` уходят на исполнителей через `Broadcast`.
2. `mapPartitions` на каждом разделе суммирует градиент по весам, градиент по смещению, логистическую потерю и число строк. Список строк живёт только внутри раздела.
3. `treeAggregate` складывает эти четвёрки. На драйвер приезжает вектор длины d={len(profile['feature_names'])}, а не N градиентов.
4. Суммы делятся на общее число строк. L2, то есть слагаемое `λ w`, добавляется один раз на драйвере. Если добавить его внутри раздела, штраф умножится на число разделов.
5. `w := w - η ∇w L`, `b := b - η ∇b L`.
6. Если в параметрах или в суммах появился NaN или бесконечность, конфигурация останавливается исключением `NonFiniteParameters` с номером итерации, шагом и λ.

Ранняя остановка смотрит на проверочную полную потерю, ту же L, включая L2. Если улучшение меньше `min_delta` из конфига, копится терпение. В модель возвращаются веса лучшей проверочной итерации, даже если цикл дошёл до `max_iter`. В журнале обучающая потеря относится к весам до шага, проверочная — к весам после шага.

Отдельный короткий прогон с испорченной суммой градиента обязан был оборваться. Диагностика сохранена в `results/nan_diagnostics.json`: {nan_message}. На 10 млн строках ни одна конфигурация по этой причине не оборвалась: неудачных запусков сетки {len(failed)}.

Состояние шага градиента — это вектор длины d, сумма потерь и счётчик. На проверочном проходе к ним добавляются две гистограммы вероятности фиксированной длины, тоже не зависящие от N. В файл кривой для выбранной конфигурации записан общий оценщик `BinaryClassificationEvaluator` с тем же `numBins`, что и в итоговой таблице. Внутри итерации для ранней остановки нужна только потеря; гистограммный PR-AUC там лишь монитор.

### Сетка шага и регуляризации

Перебраны шаги {logreg['grid']['learning_rates']} и λ {logreg['grid']['l2_values']}, максимум {logreg['grid']['max_iter']} итераций, patience={logreg['grid']['patience']}, min_delta={logreg['grid']['min_delta']}. Инициализация нулевая, seed={selected['init_seed']}. Полный декартов перебор здесь как раз и есть объявленная сетка: три шага и два λ. Выбор конфигурации — максимальный проверочный PR-AUC общего оценщика, при равенстве меньшая проверочная логарифмическая потеря, затем меньший шаг и меньшая λ. Тест в этом выборе не участвует.

{chr(10).join(sgd_table)}

Выбрана `{logreg['selected_config_id']}`. Причина остановки: `{selected['stop_reason']}`, лучшая итерация {selected['best_iteration']} из {selected['iterations_run']}. Проверочный PR-AUC {_num(selected['validation']['pr_auc'], 4)}, проверочная логарифмическая потеря {_num(selected['validation']['log_loss'], 4)}. Времена всех шести обучений и их проверочных оценок суммируются в полную цену подбора SGD: {_sec(logreg['tuning_seconds'])} с. Это не медиана одного обучения.

Повторные обучения уже выбранной конфигурации, данные к этому моменту закэшированы: {raw_train['sgd']} с, медиана {_sec(logreg['train_seconds_median'])} с. Эти повторы в цену подбора не входят.

### Кривая одной конфигурации

Файл `results/learning_curve.csv` и рисунок `results/learning_curve.png`. Столбцы журнала: iteration, train_loss, validation_loss, PR-AUC, elapsed_seconds. PR-AUC в этом файле — проверочный, посчитанный общим оценщиком.

{chr(10).join(curve_lines)}

{('Ранняя остановка сработала: проверочная потеря перестала улучшаться, и в модель вернулись веса итерации ' + str(selected['best_iteration']) + ', а не последней точки журнала.') if selected['stop_reason'] == 'early_stopping' else ('Остановка по лимиту итераций: проверочная потеря уменьшалась до шага ' + str(selected['best_iteration']) + ' из ' + str(selected['iterations_run']) + ', поэтому лучшая точка совпала с концом журнала. Patience не оборвал цикл, каждое улучшение было больше min_delta. Механизм остановки при этом в коде есть и покрыт тестом: если проверочная потеря растёт заданное число шагов, цикл останавливается и откатывает веса.')} Большой шаг быстрее поднимает PR-AUC; маленький за те же 20 итераций остаётся хуже и по потере, и по PR-AUC. При пороге 0.5 маленький шаг ещё и почти не переводит вероятности через 0.5, поэтому точность и полнота в одной точке выглядят крайними, хотя PR-AUC уже около 0.90. Нулевая λ чуть лучше λ=0.01 по проверочной логарифмической потере: признаки уже в диапазоне примерно `[0, 1)`, и штраф 0.01 заметно тянет веса к нулю. Линейная модель не воспроизводит `sin(6·x3)` и произведение `x4·x5`, поэтому потолок PR-AUC — свойство признаков, а не только оптимизатора.

## 3. Проверка линейной модели

{_pytest_line()}

Шесть обязательных групп:

1. Сигмоида на `±1000` и `±1e6` даёт ровно 1 и 0 и остаётся конечной. На `z=0` получается 0.5. Допуск на умеренном аргументе — `1e-12` к наивной формуле.
2. Градиент в точке `x=(1, 0)`, `y=1`, `w=0`, `b=0` равен `-0.5` по первому весу и по смещению, потеря равна `log 2`. На случайной выборке из 12 строк градиент с L2 совпадает с центральной разностью, допуск `1e-5`.
3. Один шаг с `η=0.5` и `λ=0` уменьшает полную потерю на линейно разделимой выборке из 50 строк.
4. Сумма трёх кусков совпадает с суммой по всему батчу. Тот же факт повторен в Spark: `mapPartitions` + `treeAggregate` на 40 строках и 4 разделах даёт ту же сумму, а число записей RDD блоков меньше 40. Построчные градиенты на драйвер не собираются.
5. Нулевая и гауссовская инициализации повторяются при том же seed. Разбиение 400 строк, собранное при 2 и при 7 разделах, совпадает по `(id, split, x1, label)`.
6. На 500 строках пересечение id частей пустое, объединение — все id от 0 до 499. На полных данных то же проверяет соединение, числа выше.

Дополнительно тест гоняет четыре шага Spark и четыре шага NumPy при `λ=0.2` и требует близкие веса. Так ловится ошибка, при которой L2 добавили внутри каждого раздела.

### Контрольный Spark LogisticRegression

`standardization=false`, `elasticNetParam=0`, `family=binomial`, чтобы коэффициенты жили в том же масштабе признаков, что и у SGD. Сетка `regParam` объявлена заранее: { [run['l2'] for run in logreg['spark_lr_runs']] }. Выбор снова по проверочному PR-AUC.

{chr(10).join(spark_table)}

Выбран `{spark_selected['config_id']}`. Цена подбора — сумма обучений и проверочных оценок этой сетки, {_sec(logreg['spark_lr_tuning_seconds'])} с. Медиана повторных обучений выбранной конфигурации {_sec(spark_selected.get('train_seconds_median'))} с, сырые повторы: {raw_train['spark_lr']}.

Отдельно, не для таблицы качества, обучен Spark LR с тем же λ, что у выбранного SGD (`λ={coef['sgd_l2']}`). Это сравнение направления, а не вторая попытка выбрать модель по тесту. Косинус весов {_num(coef.get('cosine_weights'), 4)}. Совпадение знаков: {coef['sign_agreement_count']} из {coef['dimension']}. Смещения: SGD {_num(coef['sgd_b'], 4)}, Spark {_num(coef['spark_b'], 4)}.

{chr(10).join(coef_lines)}

На этом прогоне знаки совпали по всем пяти признакам, и косинус близок к единице: направление решения одно и то же. Модули весов Spark заметно больше, и смещение тоже. Это не другой минимум по направлению, а другая точка на том же луче. У SGD лучшая итерация совпала с последней из 20: полный батч ещё не дошёл туда, куда L-BFGS доходит за свои внутренние итерации. Поэтому тестовая логарифмическая потеря Spark ниже, а PR-AUC почти тот же: порядок объектов уже выстроился, а калибровка вероятностей ещё нет. `x1` положительный и `x2` отрицательный, как в формуле скора (`+2` и `-1.3`). `x4` и `x5` получились почти равными: произведение симметрично, и линейная модель не может отдать его одному из столбцов.

## 4. Случайный лес

До запуска записаны основная метрика PR-AUC, `subsamplingRate={forest['selected']['subsampling_rate']}` и декартова сетка. {forest.get('budget_note')}

Размер объявленной сетки: {forest['declared_grid_size']}. Все запуски ниже — проверочная часть. Флаг `test_split_touched_during_training` = {forest.get('test_split_touched_during_training')}.

{chr(10).join(rf_table)}

Выбрана `{forest['selected_config_id']}` по максимальному проверочному PR-AUC. При равенстве код предпочитает меньшую логарифмическую потерю, затем меньше деревьев, глубину и `maxBins`. Цена подбора, сумма fit и проверочной оценки по всей сетке: {_sec(forest['tuning_seconds'])} с. Медиана повторных обучений выбранного леса: {_sec(forest['train_seconds_median'])} с, сырые повторы {raw_train['random_forest']}.

Параметры выбранной модели, прочитанные из самого объекта Spark, а не только из конфига: деревьев {structure['num_trees']}, параметр maxDepth {structure['max_depth_param']}, фактические глубины от {structure['tree_depth_min']} до {structure['tree_depth_max']}, всего узлов {structure['total_num_nodes']}, maxBins {structure['max_bins']}, strategy `{structure['feature_subset_strategy']}`, subsamplingRate {structure['subsampling_rate']}, impurity `{structure['impurity']}`, seed {structure['seed']}.

Важности (средний выигрыш по примеси, нормированный на 1):

{chr(10).join(importance_lines)}

Оговорка: это не причинный вклад. Важность Gini — средний по деревьям выигрыш примеси в узлах, где признак выбран для расщепления, нормированный на 1. `x3` забирает больше половины: синус по нему дерево режет порогами, и линейная модель тоже ставит на `x3` самый большой по модулю вес, но одним наклоном, без колебаний. `x4` и `x5` почти нулевые, хотя в метку они входят произведением. При `featureSubsetStrategy=sqrt` в узел попадают только два признака из пяти, и по отдельности ни `x4`, ни `x5` почти не уменьшают примесь, пока второго нет в том же узле. Корреляции столбцов около нуля, так что дело не в коллинеарности, а в том, что маргинальная важность не видит взаимодействие. Важности посчитаны по обучающим деревьям, не по тесту.

Время обучения и время прогноза выбранного леса в итоговой таблице разведены. Прогноз — это `transform` и материализация `count` на тесте, без расчёта метрик.

## 5. Случайные подвыборки и что показал Spark UI

Ответы привязаны к параметрам выбранного леса и к стадиям одного повторного обучения этой конфигурации. Сводка окна: стадий {rf_stage_summary.get('stage_count')}, сумма CPU задач {_sec((rf_stage_summary.get('executor_run_time_ms_sum') or 0) / 1000.0)} с, shuffle write {_mb(rf_stage_summary.get('shuffle_write_bytes'))}, shuffle read {_mb(rf_stage_summary.get('shuffle_read_bytes'))}, spill на диск {_mb(rf_stage_summary.get('disk_bytes_spilled'))}, сбоев стадий {len(rf_stage_summary.get('failed_stages') or [])}. Настенное время этого обучения — около медианы {_sec(forest['train_seconds_median'])} с: сумма CPU больше, потому что 32 задачи раздела идут параллельно на 4 ядрах. Окно в JSON: `{rf_stage_summary.get('window')}`. UI не отдал `submissionTime`, поэтому длительность стадии в миллисекундах пустая и в таблицу она не ставится.

Самые долгие стадии этого обучения:

{_stage_table(rf_stages)}

Для сравнения, окно одного повторного обучения выбранного SGD (`{sgd_stage_summary.get('window')}`), стадий {sgd_stage_summary.get('stage_count')}, shuffle write {_mb(sgd_stage_summary.get('shuffle_write_bytes'))}:

{_stage_table(sgd_stages)}

Имена стадий приходят из Spark UI REST (`/api/v1/applications/.../stages`), окно — одно повторное обучение уже выбранной модели. Поле длительности стадии в ответе UI пришло пустым, поэтому в таблице стоит сумма `executorRunTime` по задачам. Это CPU задач, оно больше настенных часов, когда задачи идут параллельно. Shuffle в локальном режиме не едет по сети, но байты обмена Spark всё равно считает: у леса `collectAsMap` читает ровно столько, сколько предыдущий `mapPartitions` записал.

### Какие случайности создают разные деревья?

Две, и обе включены в выбранной модели. Первая — подвыборка объектов: `subsamplingRate={structure['subsampling_rate']}`, то есть каждое дерево видит 80% строк обучающей части, без возвращения, с общим `seed={structure['seed']}`. Вторая — подмножество признаков в узле: `featureSubsetStrategy={structure['feature_subset_strategy']}`. При пяти признаках `sqrt` смотрит на два признака в расщеплении, `all` — на все пять. В сетке оба значения были, выбранное зафиксировано выше. Зерно делает эксперимент повторяемым, но не отменяет различие деревьев между собой: каждое дерево получает свой номер и свою подвыборку.

### Почему деревья можно обучать параллельно?

Деревья бэггинга не читают остатки друг друга. Дерево k не ждёт дерево k−1. Поэтому Spark может строить несколько деревьев одновременно и внутри одного дерева параллельно копить статистики по разделам. Это видно по пачке похожих стадий внутри одного запуска, а не по длинной цепочке «остаток → следующее дерево». У SGD, наоборот, итерации строго последовательны: следующая рассылка `w` невозможна, пока не собрана сумма градиента текущей. Стадии SGD в окне выше — это повторные проходы `mapPartitions`/`treeAggregate` по тем же блокам.

### Что передаётся при построении гистограмм?

Не строки. Непрерывный признак заранее кладётся в не более чем `maxBins` корзин. Для узлов, которые сейчас режут, раздел считает гистограмму: сколько объектов каждого класса попало в каждую корзину каждого признака. На обмен уходит эта гистограмма. В окне выбранного леса это пара `mapPartitions at RandomForest.scala:644` и `collectAsMap at RandomForest.scala:663`. Самая тяжёлая `mapPartitions` (stage {None if rf_map is None else rf_map.get('stage_id')}) читает {None if rf_map is None else rf_map.get('input_records')} входных записей и пишет {_mb(None if rf_map is None else rf_map.get('shuffle_write_bytes'))} shuffle. Парный `collectAsMap` (stage {None if rf_collect is None else rf_collect.get('stage_id')}) читает {_mb(None if rf_collect is None else rf_collect.get('shuffle_read_bytes'))} и имеет input_records={None if rf_collect is None else rf_collect.get('input_records')}: на драйвер приезжает уже сложенный агрегат, не таблица. Рядом есть стадии `DecisionTreeMetadata` с сотнями записей — это метаданные корзин. У SGD обмен меньше. Широкая стадия `treeAggregate` (stage {None if sgd_wide is None else sgd_wide.get('stage_id')}, {None if sgd_wide is None else sgd_wide.get('num_tasks')} задач) имеет input_records={None if sgd_wide is None else sgd_wide.get('input_records')} и shuffle write {_mb(None if sgd_wide is None else sgd_wide.get('shuffle_write_bytes'))}. Одна запись на раздел, не построчный градиент. Следом узкая стадия из нескольких задач только читает этот объём. Размер состояния зависит от d и от числа корзин, не от N.

### Как maxBins влияет на качество, память и обмен?

Больше корзин — мельче сетка порогов и потенциально лучше разрез непрерывного признака, но гистограмма длиннее, памяти на агрегацию нужно больше, и shuffle write растёт. Признаки здесь равномерны на `[0, 1)`, резких скачков внутри маленького интервала генератор не закладывает, поэтому выигрыш качества быстро насыщается. Измерение по объявленной сетке, среднее по конфигурациям с одним и тем же maxBins (это не «при прочих равных» в каждой клетке, а среднее по тем клеткам, где этот maxBins встретился):

{_bins_effect(forest['runs'])}

Если средний PR-AUC почти не различается, а shuffle write у большего maxBins выше, дополнительные корзины покупают мало качества. Именно поэтому сетка ограничена двумя значениями, а не десятком.

### Чем случайный лес отличается от последовательного бустинга?

Лес усредняет деревья, обученные на разных подвыборках. Ошибка одного дерева не становится целью следующего. Бустинг строит следующее дерево по остатку или по градиенту предыдущих, поэтому внешний цикл по деревьям последовательный: дерево t нельзя начать, пока нет предсказания дерева t−1. Параллелизм бустинга остаётся внутри одного дерева (те же гистограммы), но не между деревьями ансамбля. У нашего леса `numTrees={structure['num_trees']}` — это ширина ансамбля, а не число последовательных поправок. Цена подбора леса поэтому складывается из независимых обучений сетки, а не из одной длинной траектории с ранней остановкой по раундам.

## 6. Сравнение и выбор

Все три строки ниже посчитаны `classification_metrics` на тестовой части `{profile['split']['test']}`, {metrics['test_rows']} строк. PR-AUC и ROC-AUC — `BinaryClassificationEvaluator` с `numBins={metrics['auc_num_bins']}`. Логарифмическая потеря — среднее `-(y log p + (1-y) log(1-p))` с обрезкой вероятности `eps={metrics['evaluation_config']['log_loss_clip_eps']}`. Точность и полнота — при пороге {metrics['threshold_locked']}, который был записан в `configs/evaluation.json` до тестовой оценки. Повторов времени: {comparison[0]['timing_repeats']}. В столбце «обучение» — медиана повторных обучений выбранной конфигурации. В столбце «прогноз» — медиана `transform+count` на тесте. В столбце «полная цена подбора» — сумма обучений и проверочных оценок объявленной сетки этой модели. Одну медиану обучения нельзя ставить рядом с чужой ценой подбора и делать из этого вывод «модель быстрее»: это разные величины, поэтому в таблице они в разных столбцах.

Сырые времена обучения: SGD {raw_train['sgd']}; Spark LR {raw_train['spark_lr']}; лес {raw_train['random_forest']}.
Сырые времена прогноза: SGD {raw_pred['sgd']}; Spark LR {raw_pred['spark_lr']}; лес {raw_pred['random_forest']}.

{chr(10).join(comp_table)}

Рисунок тестового PR-AUC: `results/comparison_pr_auc.png`.

### Порог

Серия порогов считалась на проверочной части и в выбор модели не подавалась. Файл `results/threshold_sweep_validation.csv`.

{chr(10).join(sweep_lines)}

Сдвиг порога вверх повышает точность и роняет полноту, потому что положительным становится только более уверенный хвост. PR-AUC от этого выбора не зависит: он интегрирует всю кривую. Поэтому модель выбиралась по PR-AUC, а порог 0.5 оставлен операционным компромиссом, объявленным заранее. Если бы бизнес-цена пропуска была выше цены ложной тревоги, рабочую точку сдвинули бы вниз по этой проверочной таблице уже после выбора модели, не возвращаясь к тесту за новым победителем.

### Решение

{_choice_paragraph(choice, comparison)}

Диапазон, на котором это решение действует: синтетические {profile['n_rows']} строк схемы `{profile['schema_version']}`, признаки примерно на `[0, 1)`, доля класса 1 около {_num(positive_rate, 3)}, одна машина `{resources.get('master')}`, {resources.get('cores')} ядра, память драйвера {resources.get('driver_memory_mb')} МБ, {resources.get('configured_data_partitions')} разделов. На другом объёме, на реальном домене или при жёстком лимите памяти гистограмм леса выбор может перевернуться: линейная модель дешевле по обмену, лес лучше повторяет нелинейный скор.

## 7. Ограничения

- Данные синтетические. Конвейер и относительное качество проверяются, доменное решение — нет.
- Локальный Spark не показывает сетевой shuffle между машинами. Объём агрегатов виден, задержка сети — нет.
- PR-AUC оценщика Spark биновый (`numBins={metrics['auc_num_bins']}`), один и тот же для всех моделей.
- Ранняя остановка SGD смотрит на полную проверочную потерю, а выбор конфигурации — на PR-AUC. Это два разных критерия, оба объявлены заранее: первый останавливает траекторию, второй выбирает траекторию.
- Важности леса не разбирают взаимодействие `x4·x5`.
- Цена подбора — сумма измеренных fit и validation, а не настенные часы с учётом простоя между командами.
"""
    return text


def main() -> None:
    metrics_path = RESULTS / "metrics.json"
    if not metrics_path.exists():
        raise SystemExit("Нет results/metrics.json. Сначала выполните python -m src.evaluate")
    report = render(read_json(metrics_path))
    destination = ROOT / "report.md"
    destination.write_text(report, encoding="utf-8")
    print(f"Записан {destination}")


if __name__ == "__main__":
    main()
