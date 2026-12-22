"""Academic analytics powered by Apache Spark following Thang Long University (TLU) 2025-2026 regulations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.crud_service import read_grades, read_students
from src.spark_session import GRADES_PARQUET, STUDENTS_PARQUET

# 6 mức xếp loại học lực theo Quy chế ĐTĐH ĐH Thăng Long (QĐ 26062003/QĐ-ĐHTL)
RANK_ORDER = ["Xuất sắc", "Giỏi", "Khá", "Trung bình", "Yếu", "Kém"]


def _score_to_gpa4_expr(score_col: str = "score"):
    """
    Convert 10-point score to TLU 4-point scale (QĐ 26062003/QĐ-ĐHTL):
      9.00-10.00 -> A+ (4.0), 8.50-8.99 -> A (4.0)
      8.00-8.49  -> B+ (3.5), 7.00-7.99 -> B (3.0)
      6.50-6.99  -> C+ (2.5), 5.50-6.49 -> C (2.0)
      5.00-5.49  -> D+ (1.5), 4.00-4.99 -> D (1.0)
      < 4.00     -> F  (0.0)
    """
    c = F.col(score_col)
    return (
        F.when(c >= 8.5, F.lit(4.0))
        .when(c >= 8.0, F.lit(3.5))
        .when(c >= 7.0, F.lit(3.0))
        .when(c >= 6.5, F.lit(2.5))
        .when(c >= 5.5, F.lit(2.0))
        .when(c >= 5.0, F.lit(1.5))
        .when(c >= 4.0, F.lit(1.0))
        .otherwise(F.lit(0.0))
    )


def compute_student_gpa(
    spark: SparkSession,
    students_path: Path = STUDENTS_PARQUET,
    grades_path: Path = GRADES_PARQUET,
) -> DataFrame:
    """
    Calculate credit-weighted GPA on both 10-point (`gpa`) and TLU 4-point (`gpa_4`) scales,
    then classify academic rank using TLU's official 4-point thresholds.
    """
    students_df = read_students(spark, students_path)
    grades_df = read_grades(spark, grades_path).withColumn("point_4", _score_to_gpa4_expr("score"))

    gpa_agg = grades_df.groupBy("student_id").agg(
        F.count("*").alias("subject_count"),
        F.sum("credits").alias("total_credits"),
        F.round(F.sum(F.col("score") * F.col("credits")) / F.sum("credits"), 2).alias("gpa"),
        F.round(F.sum(F.col("point_4") * F.col("credits")) / F.sum("credits"), 2).alias("gpa_4"),
    )

    joined = students_df.join(gpa_agg, on="student_id", how="left")

    # Xếp loại học lực theo thang điểm 4 (Quy chế ĐHTL 2025-2026)
    ranked = joined.withColumn(
        "rank",
        F.when(F.col("gpa_4").isNull(), F.lit("Chưa có điểm"))
        .when(F.col("gpa_4") >= 3.60, F.lit("Xuất sắc"))
        .when(F.col("gpa_4") >= 3.20, F.lit("Giỏi"))
        .when(F.col("gpa_4") >= 2.50, F.lit("Khá"))
        .when(F.col("gpa_4") >= 2.00, F.lit("Trung bình"))
        .when(F.col("gpa_4") >= 1.00, F.lit("Yếu"))
        .otherwise(F.lit("Kém")),
    )

    return ranked.orderBy(
        F.col("gpa_4").desc_nulls_last(),
        F.col("gpa").desc_nulls_last(),
        F.col("student_id").asc(),
    )


def compute_rank_distribution(gpa_df: DataFrame) -> DataFrame:
    """Count students in each academic rank (excluding students without grades)."""
    return (
        gpa_df.filter(F.col("gpa_4").isNotNull())
        .groupBy("rank")
        .agg(F.count("*").alias("student_count"))
    )


def compute_faculty_pass_stats(
    spark: SparkSession,
    students_path: Path = STUDENTS_PARQUET,
    grades_path: Path = GRADES_PARQUET,
) -> DataFrame:
    """
    Calculate pass/fail counts and percentages grouped by faculty.

    Pass threshold (TLU regulation): score >= 4.0 (letter grade D / 1.0 on 4-point scale).
    """
    students_df = read_students(spark, students_path)
    grades_df = read_grades(spark, grades_path)

    joined = grades_df.join(students_df, on="student_id", how="inner").withColumn(
        "is_pass", F.when(F.col("score") >= 4.0, F.lit(1)).otherwise(F.lit(0))
    )

    stats = (
        joined.groupBy("faculty")
        .agg(
            F.count("*").alias("total_exams"),
            F.sum("is_pass").alias("passed"),
        )
        .withColumn("failed", F.col("total_exams") - F.col("passed"))
        .withColumn(
            "pass_rate",
            F.round((F.col("passed") / F.col("total_exams")) * 100.0, 2),
        )
        .withColumn(
            "fail_rate",
            F.round((F.col("failed") / F.col("total_exams")) * 100.0, 2),
        )
        .orderBy(F.col("pass_rate").desc(), F.col("faculty").asc())
    )
    return stats


def compute_overview_metrics(
    spark: SparkSession,
    students_path: Path = STUDENTS_PARQUET,
    grades_path: Path = GRADES_PARQUET,
) -> dict[str, Any]:
    """Compute top-level KPI metrics for the dashboard."""
    students_df = read_students(spark, students_path)
    grades_df = read_grades(spark, grades_path)
    gpa_df = compute_student_gpa(spark, students_path, grades_path)

    total_students = students_df.count()
    total_exams = grades_df.count()

    avg_row = gpa_df.filter(F.col("gpa").isNotNull()).agg(
        F.round(F.avg("gpa"), 2).alias("avg_gpa"),
        F.round(F.avg("gpa_4"), 2).alias("avg_gpa_4"),
    ).collect()[0]
    avg_gpa = avg_row["avg_gpa"] if avg_row["avg_gpa"] is not None else 0.0
    avg_gpa_4 = avg_row["avg_gpa_4"] if avg_row["avg_gpa_4"] is not None else 0.0

    if total_exams > 0:
        pass_row = (
            grades_df.withColumn(
                "is_pass", F.when(F.col("score") >= 4.0, F.lit(1)).otherwise(F.lit(0))
            )
            .agg(
                F.round((F.sum("is_pass") / F.count("*")) * 100.0, 2).alias("pass_rate")
            )
            .collect()[0]
        )
        overall_pass_rate = pass_row["pass_rate"] if pass_row["pass_rate"] is not None else 0.0
    else:
        overall_pass_rate = 0.0

    return {
        "total_students": int(total_students),
        "total_exams": int(total_exams),
        "avg_gpa": float(avg_gpa),
        "avg_gpa_4": float(avg_gpa_4),
        "overall_pass_rate": float(overall_pass_rate),
    }
