"""Spark MLlib services: Early Warning (RandomForest / LogisticRegression) & Student Clustering (K-Means)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    ClusteringEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.analytics_service import compute_student_gpa
from src.crud_service import read_grades
from src.spark_session import GRADES_PARQUET, STUDENTS_PARQUET

FEATURE_COLS = [
    "avg_gen_ed",
    "avg_english",
    "avg_early_core",
    "score_std",
    "fail_rate_early",
]

FEATURE_LABELS = {
    "avg_gen_ed": "Điểm TB Đại cương",
    "avg_english": "Điểm TB Ngoại ngữ",
    "avg_early_core": "Điểm TB Cơ sở ngành (Năm 1–2)",
    "score_std": "Độ lệch chuẩn điểm (Tính ổn định)",
    "fail_rate_early": "Tỷ lệ trượt môn sớm (F)",
}


def build_student_features(
    spark: SparkSession,
    students_path: Path = STUDENTS_PARQUET,
    grades_path: Path = GRADES_PARQUET,
) -> DataFrame:
    """
    Build per-student numeric feature vectors strictly from early (Year 1-2) subjects
    so Early Warning predictions avoid data leakage.
    """
    gpa_df = compute_student_gpa(spark, students_path, grades_path).withColumn(
        "cohort",
        F.regexp_extract(F.col("class_name"), r"^[A-Z]{2}(\d{2})", 1).cast("int"),
    )

    grades_df = read_grades(spark, grades_path)
    tagged = (
        grades_df.withColumn("code", F.split(F.col("subject_name"), " - ").getItem(0))
        .withColumn("is_english", F.col("code").rlike("^(GE|ENG)"))
        .withColumn(
            "is_gen_ed",
            F.col("code").rlike("^(PL|PLE|LW100|LAW1100|SK|SKL|CS100|FIT1100)"),
        )
        .withColumn(
            "is_early",
            F.col("is_gen_ed")
            | F.col("is_english")
            | F.col("code").rlike("^[A-Z]{2}[12]")
            | F.col("code").rlike("^[A-Z]{3}1[12]"),
        )
        .withColumn("is_fail", F.when(F.col("score") < 4.0, F.lit(1.0)).otherwise(F.lit(0.0)))
    )

    agg_df = tagged.groupBy("student_id").agg(
        F.avg(F.when(F.col("is_gen_ed"), F.col("score"))).alias("avg_gen_ed"),
        F.avg(F.when(F.col("is_english"), F.col("score"))).alias("avg_english"),
        F.avg(
            F.when(
                (~F.col("is_gen_ed")) & (~F.col("is_english")) & F.col("is_early"),
                F.col("score"),
            )
        ).alias("avg_early_core"),
        F.avg(F.when(F.col("is_early"), F.col("score"))).alias("avg_early_all"),
        F.stddev(F.when(F.col("is_early"), F.col("score"))).alias("score_std"),
        F.avg(F.when(F.col("is_early"), F.col("is_fail"))).alias("fail_rate_early"),
    )

    # Fallback nulls cleanly (e.g. brand-new K39 students with few core subjects)
    clean_features = (
        agg_df.withColumn("avg_gen_ed", F.coalesce(F.col("avg_gen_ed"), F.col("avg_early_all"), F.lit(0.0)))
        .withColumn("avg_english", F.coalesce(F.col("avg_english"), F.col("avg_early_all"), F.lit(0.0)))
        .withColumn("avg_early_core", F.coalesce(F.col("avg_early_core"), F.col("avg_early_all"), F.lit(0.0)))
        .withColumn("score_std", F.coalesce(F.col("score_std"), F.lit(0.0)))
        .withColumn("fail_rate_early", F.coalesce(F.col("fail_rate_early"), F.lit(0.0)))
        .drop("avg_early_all")
    )

    return gpa_df.join(clean_features, on="student_id", how="inner")


def train_early_warning_model(
    spark: SparkSession,
    model_type: str = "RandomForest",
    students_path: Path = STUDENTS_PARQUET,
    grades_path: Path = GRADES_PARQUET,
    top_k_predictions: int = 200,
) -> dict[str, Any]:
    """
    Train a PySpark MLlib binary classifier on senior cohorts (K31-K36, completed/near-completed)
    to predict risk of falling below GPA 4.0 < 2.00 (Yếu/Kém), then score junior cohorts (K38-K39).
    """
    t0 = time.perf_counter()
    full_df = build_student_features(spark, students_path, grades_path).cache()

    try:
        # Senior cohorts (K31-K36 or >= 90 credits) have final outcomes for training
        labeled_df = (
            full_df.filter((F.col("cohort") <= 36) | (F.col("total_credits") >= 90))
            .withColumn("label", F.when(F.col("gpa_4") < 2.00, F.lit(1.0)).otherwise(F.lit(0.0)))
        )

        # Fallback if a small test dataset has no cohort <= 36
        if labeled_df.count() < 20:
            labeled_df = full_df.withColumn(
                "label", F.when(F.col("gpa_4") < 2.00, F.lit(1.0)).otherwise(F.lit(0.0))
            )

        train_df, test_df = labeled_df.randomSplit([0.8, 0.2], seed=42)

        assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="raw_features", handleInvalid="skip")
        scaler = StandardScaler(inputCol="raw_features", outputCol="features", withStd=True, withMean=True)

        if model_type == "LogisticRegression":
            clf = LogisticRegression(featuresCol="features", labelCol="label", maxIter=30, regParam=0.05)
        else:
            clf = RandomForestClassifier(
                featuresCol="features",
                labelCol="label",
                numTrees=40,
                maxDepth=6,
                seed=42,
            )

        pipeline = Pipeline(stages=[assembler, scaler, clf])
        model = pipeline.fit(train_df)

        test_preds = model.transform(test_df)

        # Evaluate metrics
        auc_eval = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
        acc_eval = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
        f1_eval = MulticlassClassificationEvaluator(labelCol="label", metricName="f1")

        # Handle edge case where test_df has only 1 class
        distinct_labels = test_df.select("label").distinct().count()
        auc_roc = round(float(auc_eval.evaluate(test_preds)), 4) if distinct_labels > 1 else 1.0
        accuracy = round(float(acc_eval.evaluate(test_preds)) * 100.0, 2)
        f1_score = round(float(f1_eval.evaluate(test_preds)), 4)

        # Extract feature importance / normalized absolute coefficients
        trained_clf = model.stages[-1]
        if hasattr(trained_clf, "featureImportances"):
            raw_imp = [float(v) for v in trained_clf.featureImportances.toArray()]
        else:
            abs_coef = [abs(float(v)) for v in trained_clf.coefficients.toArray()]
            total = sum(abs_coef) or 1.0
            raw_imp = [v / total for v in abs_coef]

        importance_pdf = pd.DataFrame(
            {
                "feature": [FEATURE_LABELS[c] for c in FEATURE_COLS],
                "importance": [round(v * 100.0, 2) for v in raw_imp],
            }
        ).sort_values("importance", ascending=False)

        # Score junior cohorts (K38-K39) for early intervention
        target_df = full_df.filter(F.col("cohort") >= 38)
        if target_df.count() == 0:
            target_df = full_df

        scored_df = (
            model.transform(target_df)
            .withColumn("prob_arr", vector_to_array(F.col("probability")))
            .withColumn("risk_prob", F.round(F.col("prob_arr").getItem(1) * 100.0, 1))
            .withColumn(
                "risk_level",
                F.when(F.col("risk_prob") >= 70.0, F.lit("Cao"))
                .when(F.col("risk_prob") >= 40.0, F.lit("Trung bình"))
                .otherwise(F.lit("Thấp")),
            )
        )

        high_risk_count = scored_df.filter(F.col("risk_prob") >= 50.0).count()
        total_scored = scored_df.count()
        train_count = train_df.count()
        test_count = test_df.count()

        predictions_pdf = (
            scored_df.select(
                "student_id",
                "full_name",
                "class_name",
                "faculty",
                "cohort",
                "total_credits",
                "gpa_4",
                "avg_early_core",
                "avg_english",
                "fail_rate_early",
                "risk_prob",
                "risk_level",
            )
            .withColumn("avg_early_core", F.round("avg_early_core", 2))
            .withColumn("avg_english", F.round("avg_english", 2))
            .withColumn("fail_rate_early", F.round(F.col("fail_rate_early") * 100.0, 1))
            .orderBy(F.col("risk_prob").desc(), F.col("gpa_4").asc())
            .limit(top_k_predictions)
            .toPandas()
        )

        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "model_type": model_type,
            "auc_roc": auc_roc,
            "accuracy": accuracy,
            "f1_score": f1_score,
            "train_count": int(train_count),
            "test_count": int(test_count),
            "total_scored": int(total_scored),
            "high_risk_count": int(high_risk_count),
            "elapsed": elapsed,
            "importance_pdf": importance_pdf,
            "predictions_pdf": predictions_pdf,
        }
    finally:
        full_df.unpersist()


def _assign_cluster_names(profile_pdf: pd.DataFrame) -> dict[int, str]:
    """Automatically assign human-readable Vietnamese profile names to K-Means clusters."""
    names: dict[int, str] = {}
    remaining = profile_pdf.copy()

    if len(remaining) == 0:
        return names

    # 1. Highest fail_rate / lowest core -> Nhóm báo động cần cố vấn
    risk_idx = remaining.sort_values(["mean_fail_pct", "mean_core"], ascending=[False, True]).index[0]
    risk_cid = int(remaining.loc[risk_idx, "cluster"])
    names[risk_cid] = "Nhóm báo động cần cố vấn"
    remaining = remaining.drop(index=risk_idx)

    if len(remaining) == 0:
        return names

    # 2. Largest (mean_core - mean_english) gap -> Giỏi chuyên ngành - Yếu ngoại ngữ
    remaining = remaining.copy()
    remaining["eng_gap"] = remaining["mean_core"] - remaining["mean_english"]
    gap_idx = remaining.sort_values("eng_gap", ascending=False).index[0]
    gap_cid = int(remaining.loc[gap_idx, "cluster"])
    if remaining.loc[gap_idx, "eng_gap"] >= 0.8:
        names[gap_cid] = "Giỏi chuyên ngành - Yếu ngoại ngữ"
        remaining = remaining.drop(index=gap_idx)

    if len(remaining) == 0:
        return names

    # 3. Highest mean_core -> Học tốt & Ổn định
    top_idx = remaining.sort_values(["mean_core", "mean_english"], ascending=[False, False]).index[0]
    top_cid = int(remaining.loc[top_idx, "cluster"])
    names[top_cid] = "Nhóm học tốt & Ổn định"
    remaining = remaining.drop(index=top_idx)

    # 4. Remaining clusters
    for idx, (_, row) in enumerate(remaining.sort_values("mean_std", ascending=False).iterrows(), start=1):
        cid = int(row["cluster"])
        if idx == 1:
            names[cid] = "Nhóm trung bình / Thất thường"
        else:
            names[cid] = f"Nhóm hồ sơ #{cid + 1}"

    return names


def run_student_clustering(
    spark: SparkSession,
    k: int = 4,
    students_path: Path = STUDENTS_PARQUET,
    grades_path: Path = GRADES_PARQUET,
    scatter_sample_limit: int = 2_000,
) -> dict[str, Any]:
    """
    Cluster all students into `k` academic profiles using Spark MLlib K-Means.
    """
    t0 = time.perf_counter()
    full_df = build_student_features(spark, students_path, grades_path).cache()

    try:
        assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="raw_features", handleInvalid="skip")
        scaler = StandardScaler(inputCol="raw_features", outputCol="features", withStd=True, withMean=True)
        kmeans = KMeans(featuresCol="features", predictionCol="cluster", k=int(k), seed=42)

        pipeline = Pipeline(stages=[assembler, scaler, kmeans])
        model = pipeline.fit(full_df)
        clustered_df = model.transform(full_df)

        silhouette = round(
            float(
                ClusteringEvaluator(
                    featuresCol="features",
                    predictionCol="cluster",
                    metricName="silhouette",
                ).evaluate(clustered_df)
            ),
            4,
        )

        profile_pdf = (
            clustered_df.groupBy("cluster")
            .agg(
                F.count("*").alias("student_count"),
                F.round(F.avg("avg_early_core"), 2).alias("mean_core"),
                F.round(F.avg("avg_english"), 2).alias("mean_english"),
                F.round(F.avg("avg_gen_ed"), 2).alias("mean_gen_ed"),
                F.round(F.avg("score_std"), 2).alias("mean_std"),
                F.round(F.avg("fail_rate_early") * 100.0, 2).alias("mean_fail_pct"),
                F.round(F.avg("gpa_4"), 2).alias("mean_gpa_4"),
            )
            .orderBy("cluster")
            .toPandas()
        )

        cluster_names = _assign_cluster_names(profile_pdf)
        profile_pdf["cluster_name"] = profile_pdf["cluster"].map(cluster_names)
        total_students = int(profile_pdf["student_count"].sum())
        profile_pdf["share_pct"] = (profile_pdf["student_count"] / max(total_students, 1) * 100.0).round(1)

        # Sample points for fast interactive Plotly scatter chart
        sample_frac = min(1.0, (scatter_sample_limit * 1.25) / max(total_students, 1))
        scatter_pdf = (
            clustered_df.sample(withReplacement=False, fraction=sample_frac, seed=42)
            .select(
                "student_id",
                "full_name",
                "class_name",
                "faculty",
                "gpa_4",
                F.round("avg_early_core", 2).alias("avg_early_core"),
                F.round("avg_english", 2).alias("avg_english"),
                F.round("score_std", 2).alias("score_std"),
                "cluster",
            )
            .limit(scatter_sample_limit)
            .toPandas()
        )
        scatter_pdf["cluster_name"] = scatter_pdf["cluster"].map(cluster_names)

        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "k": int(k),
            "silhouette": silhouette,
            "total_students": total_students,
            "elapsed": elapsed,
            "profile_pdf": profile_pdf,
            "scatter_pdf": scatter_pdf,
        }
    finally:
        full_df.unpersist()
