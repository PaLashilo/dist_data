"""Собирает report.md из файлов results/. Числа в тексте не задаются вручную."""

from __future__ import annotations

from src.io_utils import read_json
from src.measurements import read_measurements
from src.paths import RESULTS
from src.plots import make_plots

METHOD_TITLE = {
    "als": "ALS",
    "popularity": "Популярность",
    "als_with_fallback": "ALS с резервной стратегией",
}
GROUP_TITLE = {
    "sufficient": "Достаточная история",
    "rare": "Редкая история",
    "cold_start": "Холодный старт",
}


def _num(value, digits: int) -> str:
    if value is None:
        return "не определено"
    return f"{float(value):.{digits}f}"


def _pct(value) -> str:
    if value is None:
        return "не определено"
    return f"{100.0 * float(value):.4f}%"


def _yes(value) -> str:
    return "да" if value else "нет"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([head, sep, *body])


def _answer_rank(rows: list[dict]) -> str:
    stage1 = [row for row in rows if row["stage"] == "stage1"]
    lines = [
        "Сравнение ниже снято с проверочной части при одном seed и maxIter 10. Размер факторов — число double в userFactors и itemFactors, умноженное на 8 байт."
    ]
    for reg_param in sorted({float(row["regParam"]) for row in stage1}):
        subset = sorted([row for row in stage1 if abs(float(row["regParam"]) - reg_param) < 1e-9], key=lambda row: int(row["rank"]))
        bits = []
        for row in subset:
            bits.append(
                f"rank {int(row['rank'])}: P@10 {_num(row['p_at_10'], 6)}, "
                f"RMSE {_num(row['rmse'], 4)}, fit {_num(row['fit_seconds'], 1)} с, "
                f"факторы {int(row['factor_bytes']) / (1024 * 1024):.1f} МБ"
            )
        lines.append(f"При regParam {reg_param:.2f}: " + "; ".join(bits) + ".")
        if len(subset) >= 2:
            p_values = [float(row["p_at_10"]) for row in subset]
            time_values = [float(row["fit_seconds"]) for row in subset]
            monotone_p = all(p_values[i] <= p_values[i + 1] + 1e-12 for i in range(len(p_values) - 1))
            monotone_time = all(time_values[i] <= time_values[i + 1] + 1e-9 for i in range(len(time_values) - 1))
            lines.append(
                "P@10 с ростом ранга "
                + ("не уменьшается. " if monotone_p else "не монотонен: более широкий фактор не улучшил список на каждом шаге. ")
                + "Время fit с ростом ранга "
                + ("растёт. " if monotone_time else "не монотонно. ")
                + f"От rank {int(subset[0]['rank'])} к rank {int(subset[-1]['rank'])} факторы выросли "
                + f"с {int(subset[0]['factor_bytes']) / (1024 * 1024):.1f} до {int(subset[-1]['factor_bytes']) / (1024 * 1024):.1f} МБ, "
                + "потому что длина вектора входит в размер линейно, а пользователей и фильмов столько же."
            )
    return " ".join(lines)


def _answer_rmse(rows: list[dict]) -> str:
    by_rmse = min(rows, key=lambda row: float(row["rmse"]))
    by_p = max(rows, key=lambda row: float(row["p_at_10"]))
    disagree = []
    for left in rows:
        for right in rows:
            if float(left["rmse"]) < float(right["rmse"]) and float(left["p_at_10"]) < float(right["p_at_10"]):
                gap = float(right["p_at_10"]) - float(left["p_at_10"])
                disagree.append((gap, left, right))
    text = (
        "RMSE считается по тем проверочным строкам, где у пары пользователь–фильм есть факторы: "
        "это квадратичная ошибка на уже наблюдённых оценках. P@10 считается по другому множеству: "
        "первые 10 непросмотренных фильмов против фильмов этой части с rating не ниже 4.0, знаменатель всегда 10. "
        "Модель может точно угадывать поставленные оценки и при этом плохо упорядочивать голову каталога."
    )
    text += (
        f" Минимальный проверочный RMSE у {by_rmse['config_id']}: {_num(by_rmse['rmse'], 4)} "
        f"при P@10 {_num(by_rmse['p_at_10'], 4)}. Максимальный P@10 у {by_p['config_id']}: "
        f"{_num(by_p['p_at_10'], 4)} при RMSE {_num(by_p['rmse'], 4)}."
    )
    if by_rmse["config_id"] == by_p["config_id"]:
        text += " В этой сетке оба критерия выбрали одну строку."
    else:
        text += " Это разные строки журнала, поэтому выбор по RMSE не совпал бы с выбором по P@10."
    if disagree:
        gap, left, right = max(disagree, key=lambda item: item[0])
        text += (
            f" Конкретная пара, где меньший RMSE проигрывает по списку: {left['config_id']} "
            f"(RMSE {_num(left['rmse'], 4)}, P@10 {_num(left['p_at_10'], 4)}) и {right['config_id']} "
            f"(RMSE {_num(right['rmse'], 4)}, P@10 {_num(right['p_at_10'], 4)}), разница P@10 {_num(gap, 4)}."
        )
    else:
        text += " Внутри выполненной сетки не нашлось пары, где строго лучший RMSE имел бы строго худший P@10."
    return text


def _answer_split(profile: dict) -> str:
    checks = profile["checks"]
    overlap = profile["global_time_overlap"]
    cold = profile["cold_start"]
    return (
        "Отдельный эксперимент со случайным разбиением не запускался, поэтому его численный эффект не измерен. "
        f"На выполненном временном разрезе нарушений порядка train после valid нет: "
        f"{checks['users_with_train_after_valid']} пользователей, проверено пар {checks['users_checked_train_valid']}. "
        f"Нарушений valid после test: {checks['users_with_valid_after_test']}. "
        "Случайный разрез переставил бы будущие оценки пользователя в обучение и завысил бы и RMSE, и P@10, "
        "потому что модель увидела бы вкус, который на самом деле ещё не проявлен. "
        "Этот разрез другой: он режет историю каждого пользователя, а не одну общую дату. "
        f"Глобальный максимум времени обучения равен {overlap['global_train_max_timestamp']}, "
        f"и {_pct(overlap['fraction_valid_not_after_all_train'])} проверочных строк "
        f"({overlap['n_valid_timestamp_le_global_train_max']} из {overlap['n_valid']}) имеют время не позже этого максимума. "
        "Чужая более поздняя оценка может лежать в обучении, пока своя более ранняя уже в проверке. "
        f"Из-за этого фильмы холодного старта на проверке составляют {_pct(cold['valid_movies']['fraction'])} "
        f"({cold['valid_movies']['n_cold']} из {cold['valid_movies']['n']}), "
        f"на тесте {_pct(cold['test_movies']['fraction'])} "
        f"({cold['test_movies']['n_cold']} из {cold['test_movies']['n']}). "
        "Случайный разрез перемешал бы такие фильмы между частями и уменьшил бы долю строк без фактора."
    )


def _answer_uncovered(profile: dict, metrics: dict) -> str:
    cold = profile["cold_start"]
    als = metrics["methods"]["als"]
    items = metrics["test_cold_items"]
    return (
        f"Пользователи без обучающей строки: на проверке {cold['valid_users']['n_cold']} из {cold['valid_users']['n']}, "
        f"на тесте {cold['test_users']['n_cold']} из {cold['test_users']['n']}. "
        "Правило разбиения оставляет каждому пользователю хотя бы одну обучающую оценку, поэтому внутри MovieLens "
        "фактор есть у всех пользователей датасета. Не покрыт пользователь, которого не было в матрице: "
        "для него ALS не строит список, и в тесте таких "
        f"{als['n_empty_lists']} при {als['n_eval_users']} оцениваемых. "
        f"Короткий список ALS, короче 10, у {als['n_short_lists']} пользователей. "
        f"Фильмы теста, которых нет в обучении: {items['n_test_movies_not_in_train']} из {items['n_test_movies']}. "
        f"Строк теста с таким фильмом: {items['n_test_rows_whose_movie_is_not_in_train']}, "
        f"доля {_pct(items['fraction_test_rows_whose_movie_is_not_in_train'])}. "
        "Именно их забирает coldStartStrategy=drop, поэтому RMSE их не видит. "
        f"Из каталога обучения в чей-то ALS top-10 попало {als['n_movies_recommended']} фильмов из {als['n_catalog']}, "
        f"покрытие каталога {_num(als['catalog_coverage'], 4)}. Остальные обучающие фильмы фактор имеют, "
        "но ни разу не оказались в первых десяти после исключения истории."
    )


def _answer_retrain(metrics: dict) -> str:
    rating = metrics["test_rating"]
    return (
        f"На тесте coldStartStrategy отбросил {rating['n_dropped']} строк из {rating['n_rows']}, "
        f"доля {_num(rating['dropped_fraction'], 4)}. Это строки без фактора, почти целиком новые фильмы. "
        "ALS здесь пакетный: факторы — решение нормальных уравнений по всей наблюдаемой матрице. "
        "Новому пользователю фактор можно досчитать отдельно, удерживая факторы фильмов, это fold-in, "
        "и полный пересчёт для одного такого пользователя не обязателен. Именно поэтому резервная стратегия "
        "имеет смысл до ближайшего переобучения, а не вместо него. "
        "Новый фильм в списки не попадёт, пока у него нет фактора: либо fold-in фильма при замороженных пользователях, "
        "либо общий пересчёт. Общий пересчёт нужен, когда должны сдвинуться обе стороны: пришла большая порция оценок, "
        "появились фильмы, которые сами должны повлиять на вкусы, или сменился режим оценок. "
        "Пока пересчёта нет, доля отброшенных прогнозов из этой тестовой части — нижняя оценка дыры, "
        "которую пакетная модель не закрывает между обновлениями."
    )


def build_report() -> str:
    make_plots()
    profile = read_json(RESULTS / "split_profile.json")
    metrics = read_json(RESULTS / "metrics.json")
    coverage = read_json(RESULTS / "coverage.json")
    examples = read_json(RESULTS / "examples.json")
    selected = metrics["selected_config"]
    rows = [row for row in read_measurements(RESULTS / "raw_measurements.csv") if row["status"] == "ok"]
    csv_ids = {row["config_id"]: row for row in rows}
    winner = csv_ids[selected["config_id"]]
    if abs(float(winner["p_at_10"]) - float(selected["validation"]["p_at_10"])) > 1e-6:
        raise RuntimeError("P@10 в selected_config.json не совпал с журналом")
    probe = read_json(RESULTS / "probe.json") if (RESULTS / "probe.json").exists() else None

    sample_percent = int(profile["user_sample_percent"])
    if sample_percent == 100:
        sample_text = (
            f"Подвыборки нет. В обучение, проверку и тест ушли все {profile['n_rows_raw']} рейтингов "
            f"{profile['n_users_raw']} пользователей. `user_sample_percent` в конфиге равен 100."
        )
    else:
        sample_text = (
            f"Полный MovieLens 20M на этой машине не обучался. До разбиения оставлено {sample_percent}% пользователей "
            f"по правилу из `configs/data.json`: {profile['user_sample_rule']} "
            f"Строк после отбора {profile['n_rows_after_sample']} из {profile['n_rows_raw']}. "
            "Метрики ниже относятся к этой подвыборке, не ко всему каталогу 20M."
        )
    if probe is not None:
        extra = probe["extrapolation"]
        assumption = extra["assumes"]
        assumption = assumption[:1].upper() + assumption[1:]
        if not assumption.endswith("."):
            assumption += "."
        sample_text += (
            f" Проба rank 32 и одной итерации заняла {_num(probe['fit_seconds'], 1)} с. "
            f"Грубая оценка всей сетки только по fit: {_num(extra['optimistic_grid_fit_hours'], 2)}–"
            f"{_num(extra['pessimistic_grid_fit_hours'], 2)} ч. {assumption} "
            "Фактическая сумма fit оказалась меньше: одна итерация пробы включала старт, а рост с рангом был слабее чистого квадрата."
        )

    checks = profile["checks"]
    splits = profile["splits"]
    example = profile["example_user"]
    resources = metrics["resources"]
    rating = metrics["test_rating"]
    methods = metrics["methods"]

    run_rows = []
    for row in rows:
        run_rows.append(
            [
                row["config_id"],
                str(int(row["rank"])),
                f"{float(row['regParam']):.2f}",
                str(int(row["maxIter"])),
                _num(row["fit_seconds"], 1),
                _num(row["transform_seconds"], 1),
                _num(row["recommend_seconds"], 1),
                _num(row["rmse"], 4),
                _num(row["p_at_10"], 4),
                _num(row["r_at_10"], 4),
                _num(row["map_at_10"], 4),
                _num(row["user_coverage"], 4),
                _num(row["list_coverage"], 4),
                str(int(row["factor_bytes"])),
            ]
        )

    comparison_rows = []
    for name in ("als", "popularity", "als_with_fallback"):
        stats = methods[name]
        comparison_rows.append(
            [
                METHOD_TITLE[name],
                _num(stats["p_at_10"], 4),
                _num(stats["r_at_10"], 4),
                _num(stats["map_at_10"], 4),
                _num(stats["user_coverage"], 4),
                _num(stats["list_coverage"], 4),
                _num(stats["catalog_coverage"], 4),
                _num(stats["top10_seconds"], 1),
            ]
        )

    group_rows = []
    for name in ("als", "popularity", "als_with_fallback"):
        for group_name in ("sufficient", "rare", "cold_start"):
            stats = methods[name]["groups"][group_name]
            if not stats["metrics_applicable"]:
                group_rows.append([METHOD_TITLE[name], GROUP_TITLE[group_name], "0", "неприменимо", "—", "—", "—"])
            else:
                group_rows.append(
                    [
                        METHOD_TITLE[name],
                        GROUP_TITLE[group_name],
                        str(stats["n_users"]),
                        "да",
                        _num(stats["p_at_10"], 4),
                        _num(stats["r_at_10"], 4),
                        _num(stats["map_at_10"], 4),
                    ]
                )

    known = examples.get("known_user")
    known_text = "Пользователя с полным списком ALS в примерах нет."
    if known is not None:
        known_text = (
            f"Пользователь {known['userId']} имеет {known['n_train']} обучающих оценок. "
            f"Фрагмент его обучающих movieId: {known['train_movie_ids_sample']}. "
            f"ALS top-10: {known['als_top10']}. "
            f"Пересечение с этим фрагментом: {known['intersection_with_sampled_train_movies']}. "
            f"По всем тестовым спискам ALS строк, которые повторяют обучающую пару (userId, movieId), "
            f"{examples['als_rows_that_repeat_train_history']}."
        )
    unknown = examples["unknown_user"]
    unknown_ids = [item["movieId"] for item in unknown["list"]]
    pop_ids = [item["movieId"] for item in examples["popularity_head"]]

    stage2_text = ", ".join(
        f"rank {int(pair['rank'])}, regParam {float(pair['regParam']):.2f}" for pair in selected["stage2_pairs"]
    )
    fit_sum = sum(float(row["fit_seconds"]) for row in rows)
    total_sum = sum(float(row["total_seconds"]) for row in rows)
    memory = resources.get("jvm_max_memory_mb")
    als_cov = coverage["methods"]["als"]

    parts = example.get("parts", {}) if example.get("available") else {}
    example_table = "Пример пользователя с тремя частями в профиле не найден."
    if example.get("available"):
        example_table = _table(
            ["Часть", "Строк", "Первый movieId", "Последний movieId", "min timestamp", "max timestamp"],
            [
                [
                    name,
                    str(parts[name]["n"]),
                    str(parts[name]["first_movie_id"]),
                    str(parts[name]["last_movie_id"]),
                    str(parts[name]["min_timestamp"]),
                    str(parts[name]["max_timestamp"]),
                ]
                for name in ("train", "valid", "test")
            ],
        )

    text = f"""# Отчёт. Spark ALS на MovieLens 20M

Источник чисел — файлы `results/`, а не оценки, переписанные от руки. Журнал сетки: `results/raw_measurements.csv`. Выбор до теста: `results/selected_config.json`. Тест: `results/metrics.json`, `results/coverage.json`, `results/comparison_table.csv`, `results/group_metrics.csv`. Профиль разреза: `results/split_profile.json` и `results/split_checks.json`. Картинки: `results/validation_p_at_10.png`, `results/validation_rmse_vs_p_at_10.png`, `results/validation_time_and_factors.png`, `results/test_method_comparison.png`.

{sample_text}

Контрольные суммы конфигов лежат в `metrics.json` (`configs_sha256`). Seed ALS равен {selected['params']['seed']}, `implicitPrefs` выключен, `coldStartStrategy` равен `{selected['params']['coldStartStrategy']}`.

## 1. Временное разбиение

Для каждого пользователя строки упорядочены по timestamp, затем по movieId, затем по row_id. Границы считает `split_sizes` в `src/split_rules.py`:

`n_train = max(1, (n * 70) // 100)`, `n_valid = (n * 15) // 100`, `n_test = n - n_train - n_valid`.

Целочисленное деление — это floor. Обычное `n * 0.70` в float64 для части длин съезжает вниз на единицу, поэтому дробь 0.70 в коде границ не используется. Остаток попадает в тест. При n ≥ 1 в обучении остаётся хотя бы одна строка. То же правило вызывается и из Spark: границы пользователей считаются этой функцией и присоединяются широковещательно, см. `src/split_spark.py`.

Длина истории до разреза: min {profile['history_length_before_split']['min']}, медиана {profile['history_length_before_split']['p50']}, p90 {profile['history_length_before_split']['p90']}, max {profile['history_length_before_split']['max']}. Повторных пар (userId, movieId): {profile['duplicate_user_movie_pairs']}.

{_table(
    ["Часть", "Строки", "Пользователи", "Фильмы"],
    [
        ["Обучающая", str(splits["train"]["rows"]), str(splits["train"]["users"]), str(splits["train"]["movies"])],
        ["Проверочная", str(splits["valid"]["rows"]), str(splits["valid"]["users"]), str(splits["valid"]["movies"])],
        ["Тестовая", str(splits["test"]["rows"]), str(splits["test"]["users"]), str(splits["test"]["movies"])],
    ],
)}

Сумма строк частей {splits['train']['rows'] + splits['valid']['rows'] + splits['test']['rows']}, строк после отбора {profile['n_rows_after_sample']}. Сохранение числа строк: {_yes(checks['rows_conserved'])}. Уникальность row_id: {_yes(checks['row_ids_unique'])} ({checks['distinct_row_ids']} различных при {checks['n_rows']} строках). Пересечения row_id: train∩valid {checks['overlap_train_valid_rows']}, train∩test {checks['overlap_train_test_rows']}, valid∩test {checks['overlap_valid_test_rows']}.

Порядок времени для пользователей, у которых обе части непусты: train позже valid у {checks['users_with_train_after_valid']} из {checks['users_checked_train_valid']}, valid позже test у {checks['users_with_valid_after_test']} из {checks['users_checked_valid_test']}. Равенство максимального времени обучения и минимального времени проверки встретилось у {checks['users_with_equal_train_valid_timestamp']} пользователей. Для них порядок держит второй ключ, movieId, и третий, row_id. Несовпадение размеров с формулой: {checks['users_with_size_mismatch']} пользователей. Пользователей без проверочной части: {checks['users_without_valid']}. Без тестовой части: {checks['users_without_test']}. В MovieLens 20M у каждого пользователя не меньше 20 оценок, а при n ≥ 7 формула уже даёт ненулевые проверку и тест, поэтому на полном наборе оба счётчика нулевые, если минимум истории не ниже 20. Фактический минимум истории здесь {profile['history_length_before_split']['min']}.

Холодный старт — id части, которого нет в обучении. Пользователи проверки: {profile['cold_start']['valid_users']['n_cold']} из {profile['cold_start']['valid_users']['n']} ({_pct(profile['cold_start']['valid_users']['fraction'])}). Пользователи теста: {profile['cold_start']['test_users']['n_cold']} из {profile['cold_start']['test_users']['n']} ({_pct(profile['cold_start']['test_users']['fraction'])}). Фильмы проверки: {profile['cold_start']['valid_movies']['n_cold']} из {profile['cold_start']['valid_movies']['n']} ({_pct(profile['cold_start']['valid_movies']['fraction'])}). Фильмы теста: {profile['cold_start']['test_movies']['n_cold']} из {profile['cold_start']['test_movies']['n']} ({_pct(profile['cold_start']['test_movies']['fraction'])}).

Пример пользователя {example.get('userId')}. Ожидаемые размеры по формуле: {example.get('expected_sizes')}.

{example_table}

Ресурсы замера: master `{resources.get('configured_master')}`, ядер {resources.get('cpu_count')}, локальный режим: {_yes(resources.get('local_mode_single_jvm'))}, память JVM {memory} МБ, Spark {resources.get('spark_version')}. Это одна JVM и четыре потока, не кластер.

## 2. Настройка ALS

План записан в `configs/als.json` до обучения. Явные рейтинги, одно зерно {selected['params']['seed']}. Стадия 1: rank 32, 64 и 128, regParam 0.05 и 0.1, maxIter 10. Стадия 2: два лучших сочетания rank и regParam по проверочному P@10, затем покрытию и времени, повторяются с maxIter 20. Фактически взяты сочетания {stage2_text}.

Итог выбирается только по проверке. Правило: {selected['rule']} Обоснование, собранное из журнала: {selected['reason']}

Тестовая часть в этом выборе не читалась: `test_was_not_used` = {_yes(selected['test_was_not_used'])}.

Определения, одинаковые для всех строк. Релевантный фильм — rating не ниже 4.0. k = 10. P@10(u) = |пересечение списка и релевантных| / 10. Знаменатель не сжимается, если список короче. Среднее P@10 берётся по всем пользователям проверочной части, включая тех, у кого релевантных фильмов нет: у них P@10 = 0. R@10 и MAP@10 по таким пользователям не считаются, их число в столбце журнала `n_users_no_relevant`. AP@10(u) = (1 / min(|Rel_u|, 10)) · сумма hits(i) / i по позициям попаданий. Покрытие пользователей — доля оцениваемых, у кого список непуст. Покрытие списков — доля, у кого в списке 10 позиций. Каталог — число различных movieId обучения, один знаменатель на всю сетку. `transform_seconds` — прогноз рейтинга и RMSE/MAE. `recommend_seconds` — избыточный список, выбрасывание истории и метрики списка. `factor_bytes` не включает служебный id Spark.

Запусков в журнале: {len(rows)}. Сумма fit {fit_sum:.1f} с, сумма fit+transform+recommend {total_sum:.1f} с.

{_table(
    ["config", "rank", "reg", "iter", "fit, с", "transform, с", "recommend, с", "RMSE", "P@10", "R@10", "MAP@10", "покр. польз.", "покр. списков", "байт факторов"],
    run_rows,
)}

![Проверочный P@10](results/validation_p_at_10.png)

![RMSE против P@10](results/validation_rmse_vs_p_at_10.png)

![Время обучения](results/validation_time_and_factors.png)

Выбранная конфигурация `{selected['config_id']}`: rank {selected['params']['rank']}, regParam {selected['params']['regParam']}, maxIter {selected['params']['maxIter']}. Проверочные P@10 {_num(selected['validation']['p_at_10'], 4)}, R@10 {_num(selected['validation']['r_at_10'], 4)}, MAP@10 {_num(selected['validation']['map_at_10'], 4)}, RMSE {_num(selected['validation']['rmse'], 4)}, доля отброшенных прогнозов {_num(selected['validation']['dropped_fraction'], 4)}, покрытие пользователей {_num(selected['validation']['user_coverage'], 4)}, покрытие списков {_num(selected['validation']['list_coverage'], 4)}. Модель: `{selected['model_path']}`.

## 3. Первые 10 рекомендаций

`recommendForUserSubset` запрашивает избыточный список длины `candidate_k` из `configs/evaluation.json`. Дальше каждая пара (пользователь, кандидаты, история) проходит `als_top_k` в `src/ranking.py`. Просмотренный в обучении фильм выбрасывается. Одинаковый score упорядочивается меньшим movieId, равенство double точное, без округления. Позиции rank идут от 1 до длины списка без дыр и повторов. Список обрезается до 10. Пользователь, у которого после фильтра осталось меньше 10 кандидатов, остаётся с коротким списком: на тесте таких {methods['als']['n_short_lists']}, пустых {methods['als']['n_empty_lists']}.

Файл `results/top10.parquet` содержит userId, movieId, rank и score уже после фильтра истории. Это список чистого ALS, без резервного дополнения.

{known_text}

Неизвестный userId {unknown['userId']} получил {unknown['n_recommendations']} рекомендаций за {_num(unknown['seconds'], 3)} с, а не пустой ответ. movieId: {unknown_ids}. Голова популярности по обучению: {pop_ids}. Источник строк: {[item['source'] for item in unknown['list']]}.

Повторный вызов на тех же кандидатах даёт тот же порядок, потому что ключ сортировки полный: минус score, затем movieId. Это проверяют тесты `tests/test_recommend.py`.

## 4. Метрики на тестовой части

Множество оценки — все пользователи, у кого в тесте есть хотя бы одна строка. Их {methods['als']['n_eval_users']}. Из них без релевантного фильма (rating < 4.0 на всех тестовых строках, либо таких строк с rating ≥ 4 нет): {methods['als']['n_users_no_relevant']}. Эти пользователи входят в среднее P@10 как нули и не входят в R@10 и MAP@10. Пользователь без списка тоже входит в среднее: попаданий у него ноль, знаменатель P@10 всё равно 10.

RMSE = sqrt(mean((r − r̂)²)), MAE = mean(|r − r̂|). Обе величины считаются только по строкам, где прогноз есть. Исходных тестовых строк {rating['n_rows']}, с прогнозом {rating['n_predicted']}, отброшено {rating['n_dropped']}, доля {_num(rating['dropped_fraction'], 4)}. Неконечных прогнозов среди оставшихся: {rating['n_non_finite_predictions']}. RMSE {_num(rating['rmse'], 4)}, MAE {_num(rating['mae'], 4)}. Доля тестовых строк, чей фильм отсутствует в обучении, {_num(metrics['test_cold_items']['fraction_test_rows_whose_movie_is_not_in_train'], 4)}. Она должна быть близка к доле coldStartStrategy: обе считают дыру фактора фильма, пользователей без фактора на этом разрезе нет.

Покрытие пользователей ALS: {als_cov['n_users_with_list']} / {als_cov['n_eval_users']} = {_num(als_cov['user_coverage'], 4)}. Покрытие полных списков: {als_cov['n_users_with_full_list']} / {als_cov['n_eval_users']} = {_num(als_cov['list_coverage'], 4)}. Покрытие каталога: {als_cov['n_movies_recommended']} / {als_cov['n_catalog']} = {_num(als_cov['catalog_coverage'], 4)}. Каталог — различные фильмы обучающей части. Отсутствующий список в числители покрытия не входит.

Формулы списка те же, что на проверке. Тестовые P@10, R@10 и MAP@10 чистого ALS: {_num(methods['als']['p_at_10'], 4)}, {_num(methods['als']['r_at_10'], 4)}, {_num(methods['als']['map_at_10'], 4)}.

## 5. Популярность и холодный старт

Популярность считается только по обучающей части. Ключ: число оценок по убыванию, средний рейтинг по убыванию, movieId по возрастанию. Фильм с числом оценок ниже {metrics['popularity']['min_ratings']} в список не попадает. Таких прошедших порог фильмов: {metrics['popularity']['n_eligible_movies']}. Для известного пользователя просмотренные фильмы удаляются. Короткий список ALS дополняется этой головой до 10, порядок уже выбранных позиций не пересортировывается, дублей нет. Новому пользователю отдаётся та же голова целиком. В `score` у дополнения записан средний обучающий рейтинг, но ранг задаёт позиция в склейке, а не этот score.

Сравнение на одном множестве тестовых пользователей. Время — получение первых 10 при уже обученной модели, без fit.
{"" if not (
    methods["als"]["n_short_lists"] == 0
    and methods["als"]["n_empty_lists"] == 0
    and methods["als"]["p_at_10"] == methods["als_with_fallback"]["p_at_10"]
) else "На этом тестовом множестве чистый ALS уже выдал каждому пользователю 10 новых фильмов: коротких списков "
+ str(methods["als"]["n_short_lists"])
+ ", пустых "
+ str(methods["als"]["n_empty_lists"])
+ ". Дополнять было нечего, поэтому столбец ALS с резервной стратегией совпал с чистым ALS. Сам резерв сработал для пользователя вне матрицы: userId "
+ str(unknown["userId"])
+ " получил "
+ str(unknown["n_recommendations"])
+ " фильмов, и этот список равен голове популярности. Холодная группа тестовых пользователей пустая, её метрики неприменимы."}

{_table(
    ["Метод", "P@10", "R@10", "MAP@10", "Покр. пользователей", "Покр. списков", "Покр. каталога", "Время первых 10, с"],
    comparison_rows,
)}

![Сравнение методов на тесте](results/test_method_comparison.png)

Группы истории заданы до просмотра теста, порог в `configs/evaluation.json`: достаточная история — не меньше {metrics['definitions']['history_groups']['sufficient'].split('>= ')[-1]} обучающих оценок, редкая — от 1 до порога не включая его, холодный старт — ноль обучающих оценок. Если группа пуста, размер нулевой и метрика помечена неприменимой.

{_table(
    ["Метод", "Группа", "Пользователей", "Метрики", "P@10", "R@10", "MAP@10"],
    group_rows,
)}

Покрытие внутри группы использует знаменатель размера группы. Покрытие каталога в групповом файле делит фильмы, попавшие в списки этой группы, на весь обучающий каталог.

## 6. Выводы

### Как ранг влияет на качество, время и размер факторов

{_answer_rank(rows)} Картина собрана по строкам стадии 1 в таблице раздела 2.

### Почему лучшая конфигурация по RMSE может проиграть по P@10

{_answer_rmse(rows)}

### Как временное разбиение меняет результат относительно случайного

{_answer_split(profile)}

### Какие пользователи и объекты не покрыты ALS

{_answer_uncovered(profile, metrics)}

### При каком режиме обновления факторов потребуется переобучение

{_answer_retrain(metrics)}

Граница применимости. Модель явная: половинные звёзды MovieLens не переводились в уверенность implicit feedback. Разрез персональный, поэтому глобальная новизна фильма 2015 года отражена только через тех пользователей, кто поставил оценку в конце своей истории. Избыточный список ограничен `candidate_k`, и у очень длинной истории чистый ALS может не добрать 10 новых фильмов: это видно по счётчику коротких списков, а не спрятано сменой знаменателя. Популярность с порогом {metrics['popularity']['min_ratings']} не рекомендует редкое кино. Один seed не оценивает разброс инициализации. Замер сделан в local[{resources.get('cpu_count')}], и время нельзя переносить на кластер линейной пропорцией.

## 7. Воспроизводимость

Команды и окружение записаны в `README.md`. Набор скачивается скриптом, рейтинги в репозиторий не кладутся: лицензия GroupLens запрещает перераздачу без отдельного разрешения. Текст README набора и лицензии сохранён в `third_party/ml-20m-README.txt`. Ожидаемый sha256 архива записан в `configs/data.json` и равен `{profile['zip_sha256']}`. Ожидаемое число рейтингов полного файла — {profile['n_rows_raw']}, если отбор пользователей не включался и прочитан весь файл. При подвыборке сырой файл всё равно сверяется с 20000263 строками до фильтра.

Порядок запуска: `prepare`, тесты, при необходимости `train_als --probe`, затем `train_als`, затем `evaluate`, затем `build_report`. Тестовый parquet открывает только `evaluate`, и только после `selected_config.json`.
"""
    path = RESULTS.parent / "report.md"
    path.write_text(text, encoding="utf-8")
    print(f"отчёт записан в {path}", flush=True)
    return text


def main() -> None:
    build_report()


if __name__ == "__main__":
    main()
