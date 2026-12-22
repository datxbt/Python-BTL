"""SparkSession initialization and Windows-friendly Parquet configuration."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

# Base project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
STUDENTS_PARQUET = DATA_DIR / "students.parquet"
GRADES_PARQUET = DATA_DIR / "grades.parquet"

# Explicit Spark schemas (Step 2)
STUDENTS_SCHEMA = StructType(
    [
        StructField("student_id", StringType(), False),
        StructField("full_name", StringType(), False),
        StructField("class_name", StringType(), False),
        StructField("faculty", StringType(), False),
    ]
)

GRADES_SCHEMA = StructType(
    [
        StructField("student_id", StringType(), False),
        StructField("subject_name", StringType(), False),
        StructField("credits", IntegerType(), False),
        StructField("score", DoubleType(), False),
    ]
)


def _configure_windows_env() -> None:
    """Configure Python and Java environment variables for PySpark on Windows."""
    # Ensure Spark workers use the exact same Python interpreter
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    # Prefer JDK 17/21 if JAVA_HOME is not explicitly set (JDK 24+ breaks Hadoop Subject APIs)
    if not os.environ.get("JAVA_HOME") and sys.platform == "win32":
        preferred_jdks = [
            Path(r"C:\Program Files\Java\jdk-17"),
            Path(r"C:\Program Files\Java\jdk-21"),
            Path(r"C:\Program Files\Eclipse Adoptium\jdk-17"),
            Path(r"C:\Program Files\Eclipse Adoptium\jdk-21"),
        ]
        for jdk_path in preferred_jdks:
            if (jdk_path / "bin" / "java.exe").exists():
                os.environ["JAVA_HOME"] = str(jdk_path)
                os.environ["PATH"] = f"{jdk_path / 'bin'};{os.environ.get('PATH', '')}"
                break


def create_spark_session(app_name: str = "StudentSparkApp") -> SparkSession:
    """Create or reuse a local SparkSession."""
    _configure_windows_env()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    spark = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "2g")
        .config("spark.default.parallelism", "2")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def get_spark_session() -> SparkSession:
    """Return a cached SparkSession for Streamlit, or a standard session outside Streamlit."""
    try:
        import streamlit as st

        @st.cache_resource(show_spinner="Đang khởi tạo Apache Spark...")
        def _cached_spark() -> SparkSession:
            return create_spark_session()

        return _cached_spark()
    except Exception:
        return create_spark_session()
