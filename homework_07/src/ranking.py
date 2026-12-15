"""Списки первых 10, популярность и метрики ранжирования.

Здесь нет Spark. И подготовка большого прогона, и тесты вызывают эти функции,
чтобы определение P@10 не разъехалось с тестом на знаменатель.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

HistoryGroup = Literal["cold_start", "rare", "sufficient"]
RecommendMode = Literal["als", "popularity", "hybrid"]


def assert_never(value: object) -> None:
    raise ValueError(f"необработанный вариант: {value!r}")


def order_popular_movies(stats: list[dict], min_ratings: int) -> list[dict]:
    """Фильмы обучающей части: число оценок, затем средний рейтинг, затем movieId.

    Порог min_ratings выкидывает фильм до сортировки. Единичная высокая оценка
    не проходит, даже если когда-нибудь сравнивать средние внутри хвоста.
    """
    if min_ratings < 1:
        raise ValueError("порог числа оценок должен быть положительным")
    eligible = [dict(row) for row in stats if int(row["rating_count"]) >= min_ratings]
    eligible.sort(key=lambda row: (-int(row["rating_count"]), -float(row["avg_rating"]), int(row["movieId"])))
    for index, row in enumerate(eligible, start=1):
        row["pop_rank"] = index
        row["movieId"] = int(row["movieId"])
        row["rating_count"] = int(row["rating_count"])
        row["avg_rating"] = float(row["avg_rating"])
    return eligible


def als_top_k(
    candidates: Sequence[tuple[int, float]],
    seen: set[int],
    k: int,
) -> list[tuple[int, int, float]]:
    """Избыточный список ALS → без просмотренных → не больше k.

    Ничья score разрешается меньшим movieId. Повтор movieId схлопывается
    в максимальный score. Возвращает (movieId, rank, score), rank с 1.
    """
    if k <= 0:
        raise ValueError("k должен быть положительным")
    best: dict[int, float] = {}
    for movie_id, score in candidates:
        movie_id = int(movie_id)
        if movie_id in seen:
            continue
        score = float(score)
        previous = best.get(movie_id)
        if previous is None or score > previous:
            best[movie_id] = score
    ordered = sorted(best.items(), key=lambda item: (-item[1], item[0]))
    return [(movie_id, rank, score) for rank, (movie_id, score) in enumerate(ordered[:k], start=1)]


def popularity_top_k(
    seen: set[int],
    popularity: Sequence[tuple[int, float]],
    k: int,
) -> list[tuple[int, int, float]]:
    """Голова популярности без фильмов из истории. popularity уже отсортирована."""
    if k <= 0:
        raise ValueError("k должен быть положительным")
    chosen: list[tuple[int, int, float]] = []
    used = set(seen)
    for movie_id, score in popularity:
        movie_id = int(movie_id)
        if movie_id in used:
            continue
        used.add(movie_id)
        chosen.append((movie_id, len(chosen) + 1, float(score)))
        if len(chosen) == k:
            break
    return chosen


def hybrid_top_k(
    candidates: Sequence[tuple[int, float]],
    seen: set[int],
    popularity: Sequence[tuple[int, float]],
    k: int,
) -> list[tuple[int, int, float, str]]:
    """Сначала порядок ALS, потом популярность до длины k.

    У нового пользователя candidates пустой, seen пустой, и список целиком
    резервный. Уже выбранный или просмотренный фильм второй раз не берётся.
    score дополнения — средний рейтинг, но блок ALS не пересортировывается.
    """
    als_part = als_top_k(candidates, seen, k)
    ranked: list[tuple[int, int, float, str]] = [
        (movie_id, rank, score, "als") for movie_id, rank, score in als_part
    ]
    if len(ranked) >= k:
        return ranked
    used = set(seen)
    used.update(movie_id for movie_id, _rank, _score, _source in ranked)
    for movie_id, score in popularity:
        movie_id = int(movie_id)
        if movie_id in used:
            continue
        used.add(movie_id)
        ranked.append((movie_id, len(ranked) + 1, float(score), "popularity"))
        if len(ranked) == k:
            break
    return ranked


def precision_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Число попаданий в первых k, делённое на k. Короткий список знаменатель не меняет."""
    if k <= 0:
        raise ValueError("k должен быть положительным")
    hits: set[int] = set()
    for movie_id in list(recommended)[:k]:
        if movie_id in relevant:
            hits.add(movie_id)
    return len(hits) / k


def recall_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float | None:
    if not relevant:
        return None
    hits: set[int] = set()
    for movie_id in list(recommended)[:k]:
        if movie_id in relevant:
            hits.add(movie_id)
    return len(hits) / len(relevant)


def average_precision_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float | None:
    """AP@k = (1 / min(|Rel|, k)) * сумма precision на позициях попаданий.

    precision на позиции i считается как (число уникальных попаданий до i) / i.
    Пользователь без релевантных фильмов в среднее не входит: функция возвращает None.
    """
    if not relevant:
        return None
    hits = 0
    precision_sum = 0.0
    seen_hits: set[int] = set()
    for index, movie_id in enumerate(list(recommended)[:k], start=1):
        if movie_id in relevant and movie_id not in seen_hits:
            seen_hits.add(movie_id)
            hits += 1
            precision_sum += hits / index
    return precision_sum / min(len(relevant), k)


def rmse_mae(pairs: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Пары (рейтинг, прогноз). Пустой набор не маскируется нулём."""
    if not pairs:
        raise ValueError("RMSE не определён на пустом наборе прогнозов")
    squared = 0.0
    absolute = 0.0
    for actual, predicted in pairs:
        error = float(actual) - float(predicted)
        squared += error * error
        absolute += abs(error)
    count = len(pairs)
    return ((squared / count) ** 0.5, absolute / count)


def dropped_fraction(n_rows: int, n_predicted: int) -> float:
    if n_rows <= 0:
        raise ValueError("доля отброшенных считается при положительном числе строк")
    if n_predicted < 0 or n_predicted > n_rows:
        raise ValueError(f"число прогнозов {n_predicted} вне диапазона 0..{n_rows}")
    return (n_rows - n_predicted) / n_rows


def history_group(n_train: int, sufficient_min_train_ratings: int) -> HistoryGroup:
    """Достаточная история, редкая история или холодный старт.

    Холодный старт — ноль обучающих оценок, то есть фактора пользователя нет.
    Редкая история — от 1 до порога не включая порог. Дальше история достаточная.
    """
    if sufficient_min_train_ratings < 1:
        raise ValueError("порог достаточной истории должен быть положительным")
    if n_train <= 0:
        return "cold_start"
    if n_train < sufficient_min_train_ratings:
        return "rare"
    return "sufficient"


def aggregate_ranking(
    users: Sequence[dict],
    k: int,
    catalog_size: int,
) -> dict:
    """Одно определение метрик для сетки, теста и групп.

    users: словари с ключами recommended (список movieId по rank), relevant (множество),
    и необязательным n_train. Пользователь без списка передаётся с пустым recommended.
    P@10 усредняется по всем переданным пользователям. R@10 и MAP@10 — только
    по тем, у кого relevant непустое.
    """
    if catalog_size < 0:
        raise ValueError("размер каталога не может быть отрицательным")
    precisions: list[float] = []
    recalls: list[float] = []
    average_precisions: list[float] = []
    n_no_relevant = 0
    n_with_list = 0
    n_with_full_list = 0
    n_short_lists = 0
    n_empty_lists = 0
    movies: set[int] = set()

    for user in users:
        recommended = [int(movie_id) for movie_id in user["recommended"]]
        relevant = {int(movie_id) for movie_id in user["relevant"]}
        precisions.append(precision_at_k(recommended, relevant, k))
        if not relevant:
            n_no_relevant += 1
        else:
            recall = recall_at_k(recommended, relevant, k)
            average_precision = average_precision_at_k(recommended, relevant, k)
            if recall is None or average_precision is None:
                raise RuntimeError("релевантный пользователь не должен давать пустую метрику")
            recalls.append(recall)
            average_precisions.append(average_precision)
        if len(recommended) >= k:
            n_with_full_list += 1
            n_with_list += 1
        elif len(recommended) > 0:
            n_short_lists += 1
            n_with_list += 1
        else:
            n_empty_lists += 1
        movies.update(recommended[:k])

    n_users = len(users)
    return {
        "k": k,
        "n_eval_users": n_users,
        "n_users_no_relevant": n_no_relevant,
        "n_users_with_relevant": n_users - n_no_relevant,
        "p_at_10": _mean(precisions),
        "r_at_10": _mean(recalls),
        "map_at_10": _mean(average_precisions),
        "n_users_with_list": n_with_list,
        "n_users_with_full_list": n_with_full_list,
        "n_short_lists": n_short_lists,
        "n_empty_lists": n_empty_lists,
        "user_coverage": (n_with_list / n_users) if n_users else None,
        "list_coverage": (n_with_full_list / n_users) if n_users else None,
        "n_catalog": catalog_size,
        "n_movies_recommended": len(movies),
        "catalog_coverage": (len(movies) / catalog_size) if catalog_size else None,
        "metrics_applicable": n_users > 0,
    }


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)
