"""CRUD operations on immutable Spark DataFrames with Windows-safe Parquet persistence."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.spark_session import (
    GRADES_PARQUET,
    GRADES_SCHEMA,
    STUDENTS_PARQUET,
    STUDENTS_SCHEMA,
)

# Explicit PyArrow schemas so empty DataFrames & numeric types match Spark schemas exactly
STUDENTS_ARROW_SCHEMA = pa.schema(
    [
        ("student_id", pa.string()),
        ("full_name", pa.string()),
        ("class_name", pa.string()),
        ("faculty", pa.string()),
    ]
)

GRADES_ARROW_SCHEMA = pa.schema(
    [
        ("student_id", pa.string()),
        ("subject_name", pa.string()),
        ("credits", pa.int32()),
        ("score", pa.float64()),
    ]
)


def _save_parquet(df: DataFrame, path: Path, arrow_schema: pa.Schema) -> None:
    """Persist a Spark DataFrame to Parquet via Pandas/PyArrow (avoids winutils.exe on Windows)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pdf = df.toPandas()
    if pdf.empty:
        empty_cols = {
            field.name: pd.Series(dtype="object") for field in arrow_schema
        }
        pdf = pd.DataFrame(empty_cols)
        table = pa.Table.from_pydict(
            {field.name: pa.array([], type=field.type) for field in arrow_schema},
            schema=arrow_schema,
        )
    else:
        table = pa.Table.from_pandas(pdf, schema=arrow_schema, preserve_index=False)

    # Atomic write in the target directory to prevent partial writes
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".parquet.tmp")
    os.close(fd)
    try:
        pq.write_table(table, tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


# ---------------------------------------------------------------------------
# Read helpers
# ---------------------------------------------------------------------------

def read_students(spark: SparkSession, path: Path = STUDENTS_PARQUET) -> DataFrame:
    """Read students Parquet file into a Spark DataFrame."""
    path = Path(path)
    if not path.exists():
        return spark.createDataFrame([], schema=STUDENTS_SCHEMA)
    return spark.read.parquet(str(path))


def read_grades(spark: SparkSession, path: Path = GRADES_PARQUET) -> DataFrame:
    """Read grades Parquet file into a Spark DataFrame."""
    path = Path(path)
    if not path.exists():
        return spark.createDataFrame([], schema=GRADES_SCHEMA)
    return spark.read.parquet(str(path))


# ---------------------------------------------------------------------------
# Student CRUD
# ---------------------------------------------------------------------------

def search_students(
    spark: SparkSession,
    keyword: str = "",
    faculty_filter: str = "Tất cả",
    path: Path = STUDENTS_PARQUET,
) -> DataFrame:
    """Search students by student_id, class_name, or full_name and optional faculty."""
    df = read_students(spark, path)

    kw = keyword.strip().lower()
    if kw:
        df = df.filter(
            F.lower(F.col("student_id")).contains(kw)
            | F.lower(F.col("class_name")).contains(kw)
            | F.lower(F.col("full_name")).contains(kw)
        )

    if faculty_filter and faculty_filter != "Tất cả":
        df = df.filter(F.col("faculty") == faculty_filter)

    return df.orderBy("student_id")


def create_student(
    spark: SparkSession,
    student_id: str,
    full_name: str,
    class_name: str,
    faculty: str,
    path: Path = STUDENTS_PARQUET,
) -> None:
    """Create a new student by unioning a 1-row Spark DataFrame."""
    student_id = student_id.strip().upper()
    full_name = full_name.strip()
    class_name = class_name.strip().upper()
    faculty = faculty.strip()

    if not all([student_id, full_name, class_name, faculty]):
        raise ValueError("Vui lòng nhập đầy đủ Mã SV, Họ tên, Lớp và Khoa.")

    df = read_students(spark, path)
    if df.filter(F.col("student_id") == student_id).count() > 0:
        raise ValueError(f"Mã sinh viên '{student_id}' đã tồn tại.")

    new_row = spark.createDataFrame(
        [(student_id, full_name, class_name, faculty)],
        schema=STUDENTS_SCHEMA,
    )
    updated_df = df.unionByName(new_row)
    _save_parquet(updated_df, path, STUDENTS_ARROW_SCHEMA)


def update_student(
    spark: SparkSession,
    student_id: str,
    full_name: str,
    class_name: str,
    faculty: str,
    path: Path = STUDENTS_PARQUET,
) -> None:
    """Update student information using Spark F.when().otherwise()."""
    student_id = student_id.strip().upper()
    full_name = full_name.strip()
    class_name = class_name.strip().upper()
    faculty = faculty.strip()

    if not all([student_id, full_name, class_name, faculty]):
        raise ValueError("Vui lòng nhập đầy đủ thông tin sinh viên.")

    df = read_students(spark, path)
    if df.filter(F.col("student_id") == student_id).count() == 0:
        raise ValueError(f"Không tìm thấy sinh viên '{student_id}'.")

    cond = F.col("student_id") == student_id
    updated_df = (
        df.withColumn("full_name", F.when(cond, F.lit(full_name)).otherwise(F.col("full_name")))
        .withColumn("class_name", F.when(cond, F.lit(class_name)).otherwise(F.col("class_name")))
        .withColumn("faculty", F.when(cond, F.lit(faculty)).otherwise(F.col("faculty")))
    )
    _save_parquet(updated_df, path, STUDENTS_ARROW_SCHEMA)


def delete_student(
    spark: SparkSession,
    student_id: str,
    students_path: Path = STUDENTS_PARQUET,
    grades_path: Path = GRADES_PARQUET,
) -> None:
    """Delete a student and cascade-delete all of their grades."""
    student_id = student_id.strip().upper()

    students_df = read_students(spark, students_path)
    filtered_students = students_df.filter(F.col("student_id") != student_id)
    _save_parquet(filtered_students, students_path, STUDENTS_ARROW_SCHEMA)

    grades_df = read_grades(spark, grades_path)
    filtered_grades = grades_df.filter(F.col("student_id") != student_id)
    _save_parquet(filtered_grades, grades_path, GRADES_ARROW_SCHEMA)


# ---------------------------------------------------------------------------
# Grade CRUD
# ---------------------------------------------------------------------------

def get_grades_by_student(
    spark: SparkSession,
    student_id: str,
    path: Path = GRADES_PARQUET,
) -> DataFrame:
    """Return all grades belonging to a given student."""
    df = read_grades(spark, path)
    return df.filter(F.col("student_id") == student_id.strip().upper()).orderBy("subject_name")


def create_grade(
    spark: SparkSession,
    student_id: str,
    subject_name: str,
    credits: int,
    score: float,
    path: Path = GRADES_PARQUET,
) -> None:
    """Add a subject grade for a student."""
    student_id = student_id.strip().upper()
    subject_name = subject_name.strip()
    credits = int(credits)
    score = round(float(score), 2)

    if not student_id or not subject_name:
        raise ValueError("Vui lòng nhập đầy đủ Mã SV và Tên môn học.")
    if credits <= 0:
        raise ValueError("Số tín chỉ phải lớn hơn 0.")
    if not (0.0 <= score <= 10.0):
        raise ValueError("Điểm số phải nằm trong khoảng từ 0.0 đến 10.0.")

    df = read_grades(spark, path)
    duplicate = df.filter(
        (F.col("student_id") == student_id)
        & (F.lower(F.col("subject_name")) == subject_name.lower())
    ).count()
    if duplicate > 0:
        raise ValueError(f"Sinh viên '{student_id}' đã có điểm môn '{subject_name}'.")

    new_row = spark.createDataFrame(
        [(student_id, subject_name, credits, score)],
        schema=GRADES_SCHEMA,
    )
    updated_df = df.unionByName(new_row)
    _save_parquet(updated_df, path, GRADES_ARROW_SCHEMA)


def update_grade(
    spark: SparkSession,
    student_id: str,
    old_subject_name: str,
    new_subject_name: str,
    credits: int,
    score: float,
    path: Path = GRADES_PARQUET,
) -> None:
    """Update a student's grade using Spark F.when().otherwise()."""
    student_id = student_id.strip().upper()
    old_subject_name = old_subject_name.strip()
    new_subject_name = new_subject_name.strip()
    credits = int(credits)
    score = round(float(score), 2)

    if not new_subject_name:
        raise ValueError("Tên môn học không được để trống.")
    if credits <= 0:
        raise ValueError("Số tín chỉ phải lớn hơn 0.")
    if not (0.0 <= score <= 10.0):
        raise ValueError("Điểm số phải nằm trong khoảng từ 0.0 đến 10.0.")

    df = read_grades(spark, path)
    if new_subject_name.lower() != old_subject_name.lower():
        dup = df.filter(
            (F.col("student_id") == student_id)
            & (F.lower(F.col("subject_name")) == new_subject_name.lower())
        ).count()
        if dup > 0:
            raise ValueError(f"Sinh viên '{student_id}' đã có điểm môn '{new_subject_name}'.")

    cond = (F.col("student_id") == student_id) & (F.col("subject_name") == old_subject_name)
    updated_df = df.select(
        F.col("student_id"),
        F.when(cond, F.lit(new_subject_name)).otherwise(F.col("subject_name")).alias("subject_name"),
        F.when(cond, F.lit(credits)).otherwise(F.col("credits")).alias("credits"),
        F.when(cond, F.lit(score)).otherwise(F.col("score")).alias("score"),
    )
    _save_parquet(updated_df, path, GRADES_ARROW_SCHEMA)


def delete_grade(
    spark: SparkSession,
    student_id: str,
    subject_name: str,
    path: Path = GRADES_PARQUET,
) -> None:
    """Delete a specific subject grade for a student."""
    student_id = student_id.strip().upper()
    subject_name = subject_name.strip()

    df = read_grades(spark, path)
    filtered_df = df.filter(
        ~((F.col("student_id") == student_id) & (F.col("subject_name") == subject_name))
    )
    _save_parquet(filtered_df, path, GRADES_ARROW_SCHEMA)
