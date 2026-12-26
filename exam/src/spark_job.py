"""PySpark: RFM, z-score, KMeans k=2 и k=4, октябрьские показатели.

Признаки и выбор модели строятся только по оплатам до as_of.
Октябрьские поля добавляются после кластеризации и в вектор не входят.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path

from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.config import (
    EXPECTED_COHORT,
    K_CANDIDATES,
    KMEANS_DISTANCE,
    KMEANS_INIT_MODE,
    KMEANS_MAX_ITER,
    KMEANS_SEED,
    N_PARTITIONS,
    history_window,
    october_window,
    parse_as_of,
)

os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")


def create_spark() -> SparkSession:
    warehouse = Path("/tmp/exam-spark-warehouse")
    local_dir = Path("/tmp/exam-spark-local")
    warehouse.mkdir(parents=True, exist_ok=True)
    local_dir.mkdir(parents=True, exist_ok=True)
    session = (
        SparkSession.builder.appName("exam_customer_segmentation")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.executor.memory", "2g")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.default.parallelism", "2")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.warehouse.dir", str(warehouse))
        .config("spark.local.dir", str(local_dir))
        .config("spark.sql.adaptive.enabled", "false")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    return session


def compute_rfm(orders, as_of: date):
    hist_start, hist_end = history_window(as_of)
    paid_hist = orders.filter(
        (F.col("status") == "paid")
        & (F.col("order_date") >= F.lit(hist_start.isoformat()))
        & (F.col("order_date") < F.lit(hist_end.isoformat()))
    )
    rfm = paid_hist.groupBy("customer_id").agg(
        F.max("order_date").alias("last_paid_date"),
        F.count("*").alias("f_orders"),
        F.sum("amount_rub").alias("m_rub"),
    )
    rfm = rfm.withColumn(
        "r_days",
        F.datediff(F.lit(as_of.isoformat()), F.col("last_paid_date")),
    )
    return rfm.select("customer_id", "r_days", "f_orders", "m_rub")


def compute_october(orders, as_of: date):
    oct_start, oct_end = october_window(as_of)
    paid_oct = orders.filter(
        (F.col("status") == "paid")
        & (F.col("order_date") >= F.lit(oct_start.isoformat()))
        & (F.col("order_date") < F.lit(oct_end.isoformat()))
    )
    return paid_oct.groupBy("customer_id").agg(
        F.count("*").alias("oct_orders"),
        F.sum("amount_rub").alias("oct_revenue_rub"),
    )


def standardize(rfm):
    stats = rfm.agg(
        F.mean("r_days").alias("r_mean"),
        F.stddev("r_days").alias("r_std"),
        F.mean("f_orders").alias("f_mean"),
        F.stddev("f_orders").alias("f_std"),
        F.mean("m_rub").alias("m_mean"),
        F.stddev("m_rub").alias("m_std"),
        F.count("*").alias("n_rows"),
    ).collect()[0]
    scaler = {
        "r_days": {"mean": float(stats["r_mean"]), "stddev": float(stats["r_std"]), "n_rows": int(stats["n_rows"])},
        "f_orders": {"mean": float(stats["f_mean"]), "stddev": float(stats["f_std"]), "n_rows": int(stats["n_rows"])},
        "m_rub": {"mean": float(stats["m_mean"]), "stddev": float(stats["m_std"]), "n_rows": int(stats["n_rows"])},
    }
    scaled = (
        rfm.withColumn("r_z", (F.col("r_days") - F.lit(scaler["r_days"]["mean"])) / F.lit(scaler["r_days"]["stddev"]))
        .withColumn("f_z", (F.col("f_orders") - F.lit(scaler["f_orders"]["mean"])) / F.lit(scaler["f_orders"]["stddev"]))
        .withColumn("m_z", (F.col("m_rub") - F.lit(scaler["m_rub"]["mean"])) / F.lit(scaler["m_rub"]["stddev"]))
    )
    return scaled, scaler


def fit_kmeans(features, k: int):
    model = KMeans(
        k=k,
        seed=KMEANS_SEED,
        maxIter=KMEANS_MAX_ITER,
        initMode=KMEANS_INIT_MODE,
        distanceMeasure=KMEANS_DISTANCE,
        featuresCol="features",
        predictionCol="segment_id",
    ).fit(features)
    predicted = model.transform(features)
    sse = float(model.summary.trainingCost)
    evaluator = ClusteringEvaluator(
        featuresCol="features",
        predictionCol="segment_id",
        distanceMeasure="squaredEuclidean",
    )
    silhouette = float(evaluator.evaluate(predicted))
    sizes = {
        str(int(row["segment_id"])): int(row["n"])
        for row in predicted.groupBy("segment_id").agg(F.count("*").alias("n")).collect()
    }
    return predicted, sse, silhouette, sizes


def choose_model(models: list[dict]) -> int:
    """Больший силуэт до округления; при равенстве — k=2."""
    ranked = sorted(models, key=lambda item: (-item["silhouette"], item["k"]))
    return int(ranked[0]["k"])


def run(orders_csv: Path, rfm_sql_csv: Path, as_of: date, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    spark = create_spark()
    try:
        orders = (
            spark.read.option("header", True)
            .option("inferSchema", True)
            .csv(str(orders_csv))
            .select(
                F.col("order_id").cast("long"),
                F.col("customer_id").cast("long"),
                F.col("order_date").cast("date"),
                F.col("amount_rub").cast("long"),
                F.col("status"),
            )
        )
        rfm = compute_rfm(orders, as_of)
        n_rfm = rfm.count()
        if n_rfm != EXPECTED_COHORT:
            raise RuntimeError(f"ожидали {EXPECTED_COHORT} строк RFM, получили {n_rfm}")

        sql_rfm = (
            spark.read.option("header", True)
            .option("inferSchema", True)
            .csv(str(rfm_sql_csv))
            .select(
                F.col("customer_id").cast("long"),
                F.col("r_days").cast("int").alias("r_sql"),
                F.col("f_orders").cast("int").alias("f_sql"),
                F.col("m_rub").cast("long").alias("m_sql"),
            )
        )
        mismatch = (
            rfm.join(sql_rfm, "customer_id", "full_outer")
            .filter(
                F.col("r_days").isNull()
                | F.col("r_sql").isNull()
                | (F.col("r_days") != F.col("r_sql"))
                | (F.col("f_orders") != F.col("f_sql"))
                | (F.col("m_rub") != F.col("m_sql"))
            )
            .count()
        )
        if mismatch:
            raise RuntimeError(f"RFM PySpark не совпал с контрольным SQL: {mismatch} строк")

        scaled, scaler = standardize(rfm)
        assembler = VectorAssembler(inputCols=["r_z", "f_z", "m_z"], outputCol="features")
        vectors = assembler.transform(scaled).select(
            "customer_id", "r_days", "f_orders", "m_rub", "features"
        )
        # Один раздел и сортировка по customer_id фиксируют порядок строк для KMeans.
        vectors = vectors.coalesce(N_PARTITIONS).sortWithinPartitions("customer_id").cache()
        vectors.count()

        models = []
        assignment_frames = []
        selected_pred = None
        for k in K_CANDIDATES:
            predicted, sse, silhouette, sizes = fit_kmeans(vectors, k)
            models.append(
                {
                    "k": k,
                    "seed": KMEANS_SEED,
                    "max_iter": KMEANS_MAX_ITER,
                    "init_mode": KMEANS_INIT_MODE,
                    "distance": KMEANS_DISTANCE,
                    "n_partitions": N_PARTITIONS,
                    "sse": sse,
                    "silhouette": silhouette,
                    "segment_sizes": sizes,
                    "is_selected": False,
                }
            )
            assignment_frames.append(
                predicted.select(
                    F.lit(k).alias("k"),
                    "customer_id",
                    F.col("segment_id").cast("int"),
                )
            )
            if selected_pred is None:
                selected_pred = predicted

        selected_k = choose_model(models)
        for model in models:
            model["is_selected"] = model["k"] == selected_k

        selected_pred = None
        for k, frame in zip(K_CANDIDATES, assignment_frames):
            if k == selected_k:
                selected_pred = frame
        assert selected_pred is not None

        october = compute_october(orders, as_of)
        mart = (
            rfm.join(selected_pred.select("customer_id", "segment_id"), "customer_id")
            .join(october, "customer_id", "left")
            .fillna({"oct_orders": 0, "oct_revenue_rub": 0})
            .withColumn("k", F.lit(selected_k))
            .select(
                "customer_id",
                "k",
                "segment_id",
                "r_days",
                "f_orders",
                "m_rub",
                "oct_orders",
                "oct_revenue_rub",
            )
            .orderBy("customer_id")
        )

        mart.toPandas().to_csv(output_dir / "customer_segments.csv", index=False)
        assignments = assignment_frames[0]
        for frame in assignment_frames[1:]:
            assignments = assignments.unionByName(frame)
        assignments.orderBy("k", "customer_id").toPandas().to_csv(
            output_dir / "assignments.csv", index=False
        )
        rfm.orderBy("customer_id").toPandas().to_csv(output_dir / "rfm.csv", index=False)
        (output_dir / "scaler.json").write_text(json.dumps(scaler, indent=2), encoding="utf-8")
        (output_dir / "metrics.json").write_text(
            json.dumps({"as_of": as_of.isoformat(), "n_rfm": n_rfm, "models": models}, indent=2),
            encoding="utf-8",
        )
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--orders-csv", required=True)
    parser.add_argument("--rfm-sql-csv", required=True)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    run(
        Path(args.orders_csv),
        Path(args.rfm_sql_csv),
        parse_as_of(args.as_of),
        Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
