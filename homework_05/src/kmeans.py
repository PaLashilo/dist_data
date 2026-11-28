"""Распределённый Ллойд без MLlib.

Контракт семинара: на вход DataFrame с колонками ``id`` и ``features``.
Центры уходят исполнителям через broadcast. Точки остаются в разделах.
С раздела наружу выходят только счётчик, сумма координат и WCSS — не больше
k записей на раздел. ``collectAsMap`` забирает на драйвер k агрегатов.

Инициализация:
* ``random`` — на драйвер приезжают ровно k выбранных точек, это и есть начальные центры;
* ``k-means++`` — последовательный D²-сэмплинг. С каждого раздела на драйвер
  приходит один взвешенный кандидат, не исходный набор;
* ``given`` — центры переданы вызывающим кодом (так устроены точные тесты).

Пустой кластер сохраняет прежний центр. Так остановка и воспроизводимость
не зависят от новой случайной точки, а постановка (число k) не меняется.

WCSS в строке истории — сумма квадратов расстояний до центров, с которых
итерация началась, до пересчёта. ``final_wcss`` — та же сумма уже для
центров, которые алгоритм вернул.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Never

import numpy as np
from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.types import IntegerType, LongType, StructField, StructType

Stats = dict[int, tuple[int, list[float], float]]
StatsFn = Callable[[list[list[float]]], Stats]


class InitMethod(str, Enum):
    RANDOM = "random"
    KMEANS_PP = "k-means++"
    GIVEN = "given"


class EmptyClusterPolicy(str, Enum):
    KEEP = "keep"


class StopReason(str, Enum):
    TOLERANCE = "tolerance"
    MAX_ITER = "max_iter"


def _never(value: Never) -> Never:
    raise AssertionError(f"необработанный вариант: {value!r}")


@dataclass(frozen=True)
class KMeansConfig:
    k: int
    seed: int
    max_iter: int
    tol: float
    wcss_increase_tol: float
    init: InitMethod
    empty_cluster_policy: EmptyClusterPolicy = EmptyClusterPolicy.KEEP
    num_partitions: int = 8
    initial_centers: list[list[float]] | None = None
    verbose: bool = False

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError("k должно быть не меньше 1")
        if self.max_iter < 1:
            raise ValueError("max_iter должно быть не меньше 1")
        if self.tol < 0:
            raise ValueError("tol не может быть отрицательным")
        if self.num_partitions < 1:
            raise ValueError("число разделов должно быть положительным")


@dataclass
class KMeansResult:
    centers: list[list[float]]
    initial_centers: list[list[float]]
    history: list[dict[str, float]]
    diagnostics: list[dict[str, object]]
    stop_reason: StopReason
    n: int
    k: int
    d: int
    final_counts: list[int]
    final_wcss: float
    empty_clusters: list[int]
    iterations: int
    wcss_definition: str = field(
        default=(
            "WCSS строки истории относится к центрам на начале итерации, "
            "до пересчёта. final_wcss относится к возвращённым центрам."
        )
    )


def squared_distance(point: list[float] | np.ndarray, center: list[float] | np.ndarray) -> float:
    """Квадрат евклидова расстояния. Это определение, с которым сверяется numpy."""

    total = 0.0
    for left, right in zip(point, center, strict=True):
        delta = float(left) - float(right)
        total += delta * delta
    return total


def nearest(point: list[float] | np.ndarray, centers: list[list[float]]) -> tuple[int, float]:
    """Ближайший центр. При равенстве остаётся меньший номер: обновление только при dist < best."""

    best_id = 0
    best_distance = squared_distance(point, centers[0])
    for cluster_id in range(1, len(centers)):
        distance = squared_distance(point, centers[cluster_id])
        if distance < best_distance:
            best_id = cluster_id
            best_distance = distance
    return best_id, best_distance


def squared_distances(matrix: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Матрица квадратов расстояний. Отрицательный шум округления обрезается нулём."""

    row_square = np.sum(matrix * matrix, axis=1, keepdims=True)
    center_square = np.sum(centers * centers, axis=1)
    distance2 = row_square + center_square - 2.0 * matrix @ centers.T
    np.maximum(distance2, 0.0, out=distance2)
    return distance2


def stats_from_matrix(matrix: np.ndarray, centers: list[list[float]]) -> Stats:
    """Локальные счётчик, сумма и WCSS. Размер состояния — O(k d), не O(n)."""

    data = np.asarray(matrix, dtype=np.float64)
    center_matrix = np.asarray(centers, dtype=np.float64)
    distance2 = squared_distances(data, center_matrix)
    labels = np.argmin(distance2, axis=1)
    stats: Stats = {}
    dim = data.shape[1]
    for cluster_id in range(len(centers)):
        mask = labels == cluster_id
        count = int(mask.sum())
        if count:
            vector_sum = data[mask].sum(axis=0).tolist()
            cost = float(distance2[mask, cluster_id].sum())
        else:
            vector_sum = [0.0] * dim
            cost = 0.0
        stats[cluster_id] = (count, vector_sum, cost)
    return stats


def partition_stats(rows, centers: list[list[float]]):
    """Агрегат одного раздела: не больше k записей, сами точки наружу не выходят."""

    dim = len(centers[0])
    k = len(centers)
    collected = []
    for row in rows:
        features = row.features
        collected.append(features if isinstance(features, list) else list(features))
    if not collected:
        stats = {cluster_id: (0, [0.0] * dim, 0.0) for cluster_id in range(k)}
    else:
        matrix = np.asarray(collected, dtype=np.float64)
        if matrix.shape[1] != dim:
            raise ValueError("в разделе вектор другой размерности")
        if not np.isfinite(matrix).all():
            raise ValueError("в признаках есть NaN или бесконечность")
        stats = stats_from_matrix(matrix, centers)
    for cluster_id in range(k):
        yield cluster_id, stats[cluster_id]


def merge_stats(left, right):
    """Покомпонентное объединение двух частичных состояний одного кластера."""

    count = int(left[0]) + int(right[0])
    vector_sum = [float(x) + float(y) for x, y in zip(left[1], right[1], strict=True)]
    cost = float(left[2]) + float(right[2])
    return count, vector_sum, cost


def recompute_centers(
    stats: Stats,
    old_centers: list[list[float]],
    policy: EmptyClusterPolicy,
) -> tuple[list[list[float]], list[int], float, list[int]]:
    """Новый центр — сумма координат / число точек. Пустой кластер обрабатывается политикой."""

    new_centers: list[list[float]] = []
    counts: list[int] = []
    empty: list[int] = []
    wcss = 0.0
    match policy:
        case EmptyClusterPolicy.KEEP:
            for cluster_id, center in enumerate(old_centers):
                count, vector_sum, cost = stats[cluster_id]
                counts.append(int(count))
                wcss += float(cost)
                if count == 0:
                    empty.append(cluster_id)
                    new_centers.append([float(value) for value in center])
                else:
                    new_centers.append([float(value) / count for value in vector_sum])
        case _:
            _never(policy)
    return new_centers, counts, wcss, empty


def center_shift(old_centers: list[list[float]], new_centers: list[list[float]]) -> float:
    """Максимум евклидовых сдвигов центров. По этому числу сравнивается tol."""

    worst = 0.0
    for old, new in zip(old_centers, new_centers, strict=True):
        distance = math.sqrt(squared_distance(old, new))
        if distance > worst:
            worst = distance
    return worst


def _assert_finite_centers(centers: list[list[float]]) -> None:
    for center in centers:
        if not all(math.isfinite(value) for value in center):
            raise RuntimeError("пересчитанный центр содержит неконечное значение")


def _complete_stats(raw_stats: dict, k: int, dim: int) -> Stats:
    completed: Stats = {}
    for cluster_id in range(k):
        if cluster_id not in raw_stats:
            completed[cluster_id] = (0, [0.0] * dim, 0.0)
            continue
        count, vector_sum, cost = raw_stats[cluster_id]
        completed[cluster_id] = (
            int(count),
            [float(value) for value in vector_sum],
            float(cost),
        )
    return completed


def lloyd_loop(
    stats_fn: StatsFn,
    initial_centers: list[list[float]],
    config: KMeansConfig,
    n: int,
    dim: int,
) -> KMeansResult:
    """Общий цикл Ллойда для локального и распределённого накопления."""

    centers = [[float(value) for value in center] for center in initial_centers]
    history: list[dict[str, float]] = []
    diagnostics: list[dict[str, object]] = []
    stop_reason = StopReason.MAX_ITER
    previous_wcss: float | None = None

    for iteration in range(1, config.max_iter + 1):
        started = time.perf_counter()
        stats = _complete_stats(stats_fn(centers), config.k, dim)
        new_centers, counts, wcss, empty = recompute_centers(
            stats,
            centers,
            config.empty_cluster_policy,
        )
        count_sum = int(sum(counts))
        if count_sum != n:
            raise RuntimeError(
                f"сумма счётчиков {count_sum} не равна числу объектов {n} на итерации {iteration}"
            )
        if previous_wcss is not None and wcss > previous_wcss + config.wcss_increase_tol:
            raise RuntimeError(
                "WCSS вырос выше допуска: "
                f"было {previous_wcss}, стало {wcss}, допуск {config.wcss_increase_tol}"
            )
        _assert_finite_centers(new_centers)
        shift = center_shift(centers, new_centers)
        elapsed = time.perf_counter() - started
        history.append(
            {
                "iteration": iteration,
                "WCSS": float(wcss),
                "center_shift": float(shift),
                "elapsed_seconds": float(elapsed),
            }
        )
        if config.verbose:
            print(
                f"итерация {iteration}: WCSS={wcss:.6f} сдвиг={shift:.6f} "
                f"пустых={len(empty)} счётчики={count_sum} за {elapsed:.2f} с",
                flush=True,
            )
        diagnostics.append(
            {
                "iteration": iteration,
                "count_sum": count_sum,
                "n_empty": len(empty),
                "counts": counts,
                "empty_clusters": empty,
            }
        )
        centers = new_centers
        previous_wcss = wcss
        if shift <= config.tol:
            stop_reason = StopReason.TOLERANCE
            break

    final_stats = _complete_stats(stats_fn(centers), config.k, dim)
    _, final_counts, final_wcss, final_empty = recompute_centers(
        final_stats,
        centers,
        config.empty_cluster_policy,
    )
    if int(sum(final_counts)) != n:
        raise RuntimeError("сумма финальных счётчиков не равна числу объектов")
    _assert_finite_centers(centers)
    return KMeansResult(
        centers=centers,
        initial_centers=[[float(value) for value in center] for center in initial_centers],
        history=history,
        diagnostics=diagnostics,
        stop_reason=stop_reason,
        n=n,
        k=config.k,
        d=dim,
        final_counts=final_counts,
        final_wcss=float(final_wcss),
        empty_clusters=final_empty,
        iterations=len(history),
    )


def reject_non_finite(df: DataFrame) -> None:
    """Отклоняет набор до обучения, если в векторе есть null, NaN или ±inf."""

    bad_rows = df.where(
        F.expr(
            "exists(features, x -> x is null OR isnan(x) "
            "OR x IN (double('Infinity'), double('-Infinity')))"
        )
    )
    if bad_rows.limit(1).count():
        raise ValueError("в признаках есть пропуск, NaN или бесконечное значение")


class FeatureMatrices:
    """Признаки, один раз разложенные по разделам в матрицы NumPy.

    Итерации Ллойда читают уже лежащие на исполнителях матрицы. На драйвер
    по-прежнему возвращаются только k агрегатов или k центров. Кэш нужен,
    чтобы не перегонять каждую строку из JVM в Python на каждой итерации:
    формулы те же, что у ``partition_stats`` и ``stats_from_matrix``.
    """

    def __init__(
        self,
        rdd,
        n: int,
        d: int,
        partition_counts: list[tuple[int, int]],
    ) -> None:
        self.rdd = rdd
        self.n = n
        self.d = d
        self.partition_counts = partition_counts

    def unpersist(self) -> None:
        self.rdd.unpersist()

    def stats(self, centers: list[list[float]]) -> Stats:
        spark_context = self.rdd.context
        broadcast = spark_context.broadcast(centers)

        def part(item, broadcast=broadcast):
            _partition_id, _ids, matrix = item
            if len(matrix) == 0:
                dim = len(broadcast.value[0])
                for cluster_id in range(len(broadcast.value)):
                    yield cluster_id, (0, [0.0] * dim, 0.0)
                return
            for cluster_id, payload in stats_from_matrix(matrix, broadcast.value).items():
                yield cluster_id, payload

        try:
            aggregated = self.rdd.flatMap(part).reduceByKey(merge_stats).collectAsMap()
        finally:
            broadcast.destroy()
        return _complete_stats(aggregated, len(centers), len(centers[0]))

    def cost(self, centers: list[list[float]]) -> tuple[float, list[int]]:
        stats = self.stats(centers)
        counts = [stats[cluster_id][0] for cluster_id in range(len(centers))]
        wcss = float(sum(stats[cluster_id][2] for cluster_id in range(len(centers))))
        return wcss, counts

    def random_centers(self, k: int, seed: int) -> list[list[float]]:
        """k различных объектов. На драйвер приезжают только эти k точек."""

        if k > self.n:
            raise ValueError("не хватает объектов, чтобы выбрать k различных центров")
        rng = np.random.default_rng(seed)
        drawn = [int(slot) for slot in rng.choice(self.n, size=k, replace=False)]
        order = {slot: index for index, slot in enumerate(drawn)}
        fetched = self._fetch_slots(drawn)
        fetched.sort(key=lambda item: order[item[0]])
        return [point for _slot, point in fetched]

    def kmeans_pp(self, k: int, seed: int) -> list[list[float]]:
        """Распределённый k-means++ по D²-весам.

        Первый центр — один равномерный объект. Дальше каждый раунд
        привозит на драйвер по одному кандидату с раздела, вес кандидата —
        сумма квадратов расстояний раздела. Выбор раздела пропорционален
        этому весу, поэтому у точки та же вероятность, что в классическом
        k-means++.
        """

        centers = [self.random_centers(1, seed)[0]]
        spark_context = self.rdd.context
        for round_id in range(1, k):
            broadcast = spark_context.broadcast(centers)

            def candidates(item, round_id=round_id, broadcast=broadcast):
                partition_id, _ids, matrix = item
                yield _matrix_weighted_candidate(
                    partition_id,
                    matrix,
                    broadcast.value,
                    seed,
                    round_id,
                )

            try:
                drawn = self.rdd.flatMap(candidates).collect()
            finally:
                broadcast.destroy()
            if len(drawn) > len(self.partition_counts):
                raise RuntimeError("кандидатный набор больше числа разделов: это уже не агрегаты")
            centers.append(_pick_weighted_candidate(drawn, seed, round_id, self))
        return centers

    def sample_matrix(self, size: int, seed: int) -> np.ndarray:
        """Фиксированная подвыборка для силуэта. Это не шаг обучения."""

        taken = min(size, self.n)
        rng = np.random.default_rng(seed)
        slots = [int(slot) for slot in rng.choice(self.n, size=taken, replace=False)]
        fetched = self._fetch_slots(slots)
        order = {slot: index for index, slot in enumerate(slots)}
        fetched.sort(key=lambda item: order[item[0]])
        return np.asarray([point for _slot, point in fetched], dtype=np.float64)

    def assign(self, spark: SparkSession, centers: list[list[float]]) -> DataFrame:
        broadcast = spark.sparkContext.broadcast(centers)

        def part(item, broadcast=broadcast):
            _partition_id, ids, matrix = item
            if len(matrix) == 0:
                return
            labels = np.argmin(
                squared_distances(matrix, np.asarray(broadcast.value, dtype=np.float64)),
                axis=1,
            )
            for object_id, label in zip(ids.tolist(), labels.tolist(), strict=True):
                yield int(object_id), int(label)

        return spark.createDataFrame(self.rdd.flatMap(part), PREDICTION_SCHEMA)

    def _fetch_slots(self, slots: list[int]) -> list[tuple[int, list[float]]]:
        # В замыкание исполнителя нельзя класть self: вместе с ним уехал бы RDD.
        payload: dict[int, list[tuple[int, int]]] = {}
        cursor = 0
        for partition_id, count in self.partition_counts:
            if count:
                for slot in slots:
                    if cursor <= slot < cursor + count:
                        payload.setdefault(partition_id, []).append((int(slot), int(slot - cursor)))
            cursor += count
        if sum(len(pairs) for pairs in payload.values()) != len(slots):
            raise RuntimeError("не все выбранные слоты попали в разделы")
        broadcast = self.rdd.context.broadcast(payload)

        def fetch(item, broadcast=broadcast):
            partition_id, _ids, matrix = item
            pairs = broadcast.value.get(int(partition_id))
            if not pairs:
                return
            for global_slot, local_index in pairs:
                yield int(global_slot), matrix[int(local_index)].tolist()

        try:
            return list(self.rdd.flatMap(fetch).collect())
        finally:
            broadcast.destroy()


def cache_feature_matrices(df: DataFrame) -> FeatureMatrices:
    """Материализует разделы DataFrame в матрицы и оставляет их на исполнителях."""

    def convert(partition_id, rows):
        ids: list[int] = []
        collected: list = []
        for row in rows:
            ids.append(int(row.id))
            features = row.features
            collected.append(features if isinstance(features, list) else list(features))
        if not collected:
            yield (
                int(partition_id),
                np.zeros(0, dtype=np.int64),
                np.zeros((0, 0), dtype=np.float64),
            )
            return
        matrix = np.asarray(collected, dtype=np.float64)
        if not np.isfinite(matrix).all():
            raise ValueError("в признаках есть NaN или бесконечность")
        yield int(partition_id), np.asarray(ids, dtype=np.int64), matrix

    cached = df.rdd.mapPartitionsWithIndex(convert).persist(StorageLevel.MEMORY_AND_DISK)
    counts = cached.map(lambda item: (int(item[0]), int(len(item[1])))).collect()
    counts.sort()
    n_rows = int(sum(count for _partition_id, count in counts))
    if n_rows == 0:
        cached.unpersist()
        raise ValueError("пустой набор: нет строк для кластеризации")
    dim = int(
        cached.filter(lambda item: len(item[1]) > 0)
        .map(lambda item: int(item[2].shape[1]))
        .take(1)[0]
    )
    if dim < 1:
        cached.unpersist()
        raise ValueError("вектор признаков пустой")
    return FeatureMatrices(cached, n_rows, dim, counts)


def _matrix_weighted_candidate(partition_id, matrix, centers, seed: int, round_id: int):
    if len(matrix) == 0:
        return int(partition_id), 0.0, None
    weights = squared_distances(matrix, np.asarray(centers, dtype=np.float64)).min(axis=1)
    total = float(weights.sum())
    if total <= 0.0:
        return int(partition_id), 0.0, None
    rng = np.random.default_rng([seed, int(partition_id), round_id, 1])
    probabilities = weights / total
    index = int(rng.choice(len(matrix), p=probabilities / probabilities.sum()))
    return int(partition_id), total, matrix[index].tolist()


def _pick_weighted_candidate(drawn, seed: int, round_id: int, matrices: FeatureMatrices) -> list[float]:
    drawn = sorted(drawn, key=lambda item: item[0])
    usable = [item for item in drawn if item[2] is not None and item[1] > 0.0]
    if not usable:
        return matrices.random_centers(1, seed + round_id)[0]
    picker = np.random.default_rng([seed, round_id, 17])
    weights = np.asarray([item[1] for item in usable], dtype=np.float64)
    weights = weights / weights.sum()
    picked = usable[int(picker.choice(len(usable), p=weights))]
    return [float(value) for value in picked[2]]


def _initial_centers(matrices: FeatureMatrices, config: KMeansConfig) -> list[list[float]]:
    match config.init:
        case InitMethod.RANDOM:
            centers = matrices.random_centers(config.k, config.seed)
        case InitMethod.KMEANS_PP:
            centers = matrices.kmeans_pp(config.k, config.seed)
        case InitMethod.GIVEN:
            if config.initial_centers is None:
                raise ValueError("для init=given нужны initial_centers")
            centers = config.initial_centers
        case _:
            _never(config.init)
    if len(centers) != config.k:
        raise ValueError("число начальных центров не равно k")
    for center in centers:
        if len(center) != matrices.d:
            raise ValueError("размерность начального центра не совпадает с признаками")
    return [[float(value) for value in center] for center in centers]


def fit(
    df: DataFrame,
    config: KMeansConfig,
    *,
    matrices: FeatureMatrices | None = None,
    n: int | None = None,
    validate: bool = True,
    repartition: bool = True,
) -> KMeansResult:
    """Полный цикл. Точки исходного набора на драйвер не собираются."""

    owned_matrices = False
    if matrices is None:
        working = df.select("id", "features")
        if repartition:
            working = working.repartition(config.num_partitions, "id").persist(StorageLevel.MEMORY_AND_DISK)
        if validate or n is None:
            observed = int(working.count())
            if observed == 0:
                raise ValueError("пустой набор: нет строк для кластеризации")
            if n is not None and n != observed:
                raise ValueError(f"передано n={n}, в наборе {observed} строк")
            n = observed
        elif n == 0:
            raise ValueError("пустой набор: нет строк для кластеризации")
        if validate:
            reject_non_finite(working)
        matrices = cache_feature_matrices(working)
        owned_matrices = True
        n = matrices.n
    elif n is None:
        n = matrices.n
    elif n != matrices.n:
        raise ValueError(f"передано n={n}, в матрицах разделов {matrices.n} строк")
    if n == 0:
        raise ValueError("пустой набор: нет строк для кластеризации")
    if n < config.k:
        raise ValueError("k больше числа объектов")
    try:
        initial = _initial_centers(matrices, config)
        return lloyd_loop(matrices.stats, initial, config, n, matrices.d)
    finally:
        if owned_matrices:
            matrices.unpersist()


def local_fit(matrix: np.ndarray, config: KMeansConfig) -> KMeansResult:
    """Тот же цикл Ллойда в одном процессе. Нужен для сверки с распределённым результатом."""

    data = np.asarray(matrix, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError("ожидается матрица объекты × признаки")
    if len(data) == 0:
        raise ValueError("пустой набор: нет строк для кластеризации")
    if not np.isfinite(data).all():
        raise ValueError("в признаках есть пропуск, NaN или бесконечное значение")
    if len(data) < config.k:
        raise ValueError("k больше числа объектов")
    dim = int(data.shape[1])
    initial = _initial_centers_local(data, config, dim)

    def stats_fn(centers: list[list[float]], data=data) -> Stats:
        return stats_from_matrix(data, centers)

    return lloyd_loop(stats_fn, initial, config, int(len(data)), dim)


def _initial_centers_local(matrix: np.ndarray, config: KMeansConfig, dim: int) -> list[list[float]]:
    match config.init:
        case InitMethod.GIVEN:
            if config.initial_centers is None:
                raise ValueError("для init=given нужны initial_centers")
            centers = config.initial_centers
        case InitMethod.RANDOM:
            rng = np.random.default_rng(config.seed)
            picked = rng.choice(len(matrix), size=config.k, replace=False)
            centers = matrix[picked].tolist()
        case InitMethod.KMEANS_PP:
            centers = _local_kmeans_pp(matrix, config.k, config.seed)
        case _:
            _never(config.init)
    if len(centers) != config.k:
        raise ValueError("число начальных центров не равно k")
    for center in centers:
        if len(center) != dim:
            raise ValueError("размерность начального центра не совпадает с признаками")
    return [[float(value) for value in center] for center in centers]


def _local_kmeans_pp(matrix: np.ndarray, k: int, seed: int) -> list[list[float]]:
    """Классический k-means++ в памяти. Только для local_fit на малых тестах."""

    rng = np.random.default_rng(seed)
    first = int(rng.integers(0, len(matrix)))
    centers = [matrix[first].tolist()]
    for _ in range(1, k):
        distance2 = squared_distances(matrix, np.asarray(centers, dtype=np.float64)).min(axis=1)
        total = float(distance2.sum())
        if total == 0.0:
            extra = int(rng.integers(0, len(matrix)))
            centers.append(matrix[extra].tolist())
            continue
        picked = int(rng.choice(len(matrix), p=distance2 / total))
        centers.append(matrix[picked].tolist())
    return centers


PREDICTION_SCHEMA = StructType(
    [
        StructField("id", LongType(), nullable=False),
        StructField("prediction", IntegerType(), nullable=False),
    ]
)


def assignment_cost(matrices: FeatureMatrices, centers: list[list[float]]) -> tuple[float, list[int]]:
    """WCSS и счётчики уже известных центров. На драйвер приходят только k агрегатов."""

    return matrices.cost(centers)


def assign(df: DataFrame, centers: list[list[float]]) -> DataFrame:
    """Назначения ближайшего центра. DataFrame ленивый, точки на драйвер не собираются.

    Broadcast живёт, пока жива цепочка RDD: действие (count или запись) должно
    выполниться до остановки SparkContext. Уничтожать его до действия нельзя.
    """

    broadcast = df.sparkSession.sparkContext.broadcast(centers)

    def predict(rows, broadcast=broadcast):
        center_matrix = np.asarray(broadcast.value, dtype=np.float64)
        ids: list[int] = []
        collected: list = []
        for row in rows:
            ids.append(int(row.id))
            features = row.features
            collected.append(features if isinstance(features, list) else list(features))
        if not collected:
            return
        labels = np.argmin(
            squared_distances(np.asarray(collected, dtype=np.float64), center_matrix),
            axis=1,
        )
        for object_id, label in zip(ids, labels, strict=True):
            yield int(object_id), int(label)

    predicted = df.rdd.mapPartitions(predict)
    return df.sparkSession.createDataFrame(predicted, PREDICTION_SCHEMA)


def describe_stop(reason: StopReason) -> str:
    match reason:
        case StopReason.TOLERANCE:
            return "сдвиг центра не больше tol"
        case StopReason.MAX_ITER:
            return "достигнут max_iter"
        case _:
            _never(reason)
