"""Силуэт на фиксированной выборке.

Полный силуэт на миллионе объектов имеет порядок N² и здесь не считается.
Функция ниже работает с уже собранной оценкой, а не с исходным набором.
"""

from __future__ import annotations

import numpy as np


def pairwise_euclidean(matrix: np.ndarray) -> np.ndarray:
    data = np.asarray(matrix, dtype=np.float64)
    square = np.sum(data * data, axis=1, keepdims=True)
    distance2 = square + square.T - 2.0 * data @ data.T
    np.maximum(distance2, 0.0, out=distance2)
    return np.sqrt(distance2)


def silhouette_mean(matrix: np.ndarray, labels: np.ndarray) -> float:
    """Средний силуэт Руссева. Одиночный кластер даёт вклад 0, как в sklearn.

    Если занято меньше двух кластеров, силуэт не определён и возвращается NaN.
    """

    data = np.asarray(matrix, dtype=np.float64)
    assigned = np.asarray(labels, dtype=np.int64)
    if len(data) != len(assigned):
        raise ValueError("длина меток не совпадает с числом строк выборки")
    if len(data) == 0:
        return float("nan")
    clusters = np.unique(assigned)
    if len(clusters) < 2:
        return float("nan")

    distance = pairwise_euclidean(data)
    size = {int(cluster): int(np.sum(assigned == cluster)) for cluster in clusters}
    mean_to = {}
    for cluster in clusters:
        cluster_id = int(cluster)
        mask = assigned == cluster
        count = size[cluster_id]
        column_mean = distance[:, mask].sum(axis=1) / count
        if count > 1:
            column_mean[mask] = distance[np.ix_(mask, mask)].sum(axis=1) / (count - 1)
        else:
            column_mean[mask] = 0.0
        mean_to[cluster_id] = column_mean

    cohesion = np.zeros(len(data), dtype=np.float64)
    separation = np.full(len(data), np.inf, dtype=np.float64)
    for cluster_id, column_mean in mean_to.items():
        mask = assigned == cluster_id
        cohesion[mask] = column_mean[mask]
        separation[~mask] = np.minimum(separation[~mask], column_mean[~mask])

    scores = np.zeros(len(data), dtype=np.float64)
    for cluster_id, count in size.items():
        mask = assigned == cluster_id
        if count <= 1:
            scores[mask] = 0.0
            continue
        denom = np.maximum(cohesion[mask], separation[mask])
        usable = denom > 0
        part = np.zeros(int(mask.sum()), dtype=np.float64)
        part[usable] = (separation[mask][usable] - cohesion[mask][usable]) / denom[usable]
        scores[mask] = part
    return float(scores.mean())
