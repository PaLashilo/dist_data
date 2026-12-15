"""RMSE и MAE только по строкам, где ALS отдал конечный прогноз.

coldStartStrategy=drop убирает строку без фактора пользователя или фильма.
Доля таких строк — обязательная пара к RMSE: без неё ошибка посчитана не на всей части.
"""

from __future__ import annotations

import math

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.ranking import dropped_fraction


def regression_summary(predictions: DataFrame, n_input_rows: int) -> dict:
    row = predictions.agg(
        F.count(F.lit(1)).alias("n"),
        F.avg(F.pow(F.col("rating") - F.col("prediction"), F.lit(2.0))).alias("mse"),
        F.avg(F.abs(F.col("rating") - F.col("prediction"))).alias("mae"),
        F.sum(
            F.when(F.col("prediction").isNull() | F.isnan(F.col("prediction")), F.lit(1)).otherwise(F.lit(0))
        ).alias("n_bad"),
    ).collect()[0]
    n_predicted = int(row["n"])
    mse = row["mse"]
    mae = row["mae"]
    return {
        "n_rows": int(n_input_rows),
        "n_predicted": n_predicted,
        "n_dropped": int(n_input_rows) - n_predicted,
        "dropped_fraction": dropped_fraction(int(n_input_rows), n_predicted),
        "rmse": None if n_predicted == 0 or mse is None else math.sqrt(float(mse)),
        "mae": None if mae is None else float(mae),
        "n_non_finite_predictions": int(row["n_bad"] or 0),
    }
