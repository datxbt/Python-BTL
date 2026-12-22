"""End-to-end tests for PySpark CRUD and Analytics services."""

from __future__ import annotations

import pytest

from src.analytics_service import (
    compute_faculty_pass_stats,
    compute_overview_metrics,
    compute_rank_distribution,
    compute_student_gpa,
)
from src.crud_service import (
    create_grade,
    create_student,
    delete_grade,
    delete_student,
    get_grades_by_student,
    read_grades,
    read_students,
    search_students,
    update_grade,
    update_student,
)
from src.spark_session import create_spark_session


@pytest.fixture(scope="module")
def spark():
    session = create_spark_session("StudentSparkAppTest")
    yield session
    session.stop()


def test_student_and_grade_crud_and_analytics(spark, tmp_path):
    students_path = tmp_path / "students.parquet"
    grades_path = tmp_path / "grades.parquet"

    # 1. Create students
    create_student(spark, "SV001", "Nguyễn Văn An", "KHMT01", "CNTT", students_path)
    create_student(spark, "SV002", "Trần Thị Bình", "KT01", "Kinh tế", students_path)
    assert read_students(spark, students_path).count() == 2

    # Duplicate student_id rejected
    with pytest.raises(ValueError):
        create_student(spark, "SV001", "Duplicate", "KHMT01", "CNTT", students_path)

    # 2. Search students
    found = search_students(spark, keyword="khmt", path=students_path).collect()
    assert len(found) == 1
    assert found[0]["student_id"] == "SV001"

    # 3. Update student
    update_student(spark, "SV001", "Nguyễn Văn An Updated", "KHMT02", "CNTT", students_path)
    updated = read_students(spark, students_path).filter("student_id = 'SV001'").collect()[0]
    assert updated["full_name"] == "Nguyễn Văn An Updated"
    assert updated["class_name"] == "KHMT02"

    # 4. Create grades
    # SV001: (9.0*3 + 8.0*2) / 5 = 43/5 = 8.6 -> Giỏi
    create_grade(spark, "SV001", "Python", 3, 9.0, grades_path)
    create_grade(spark, "SV001", "SQL", 2, 8.0, grades_path)
    # SV002: (3.0*3 + 5.0*3) / 6 = 4.0 -> Yếu (1 pass, 1 fail)
    create_grade(spark, "SV002", "Kinh tế vi mô", 3, 3.0, grades_path)
    create_grade(spark, "SV002", "Kế toán", 3, 5.0, grades_path)

    assert get_grades_by_student(spark, "SV001", grades_path).count() == 2

    # 5. Update grade
    update_grade(spark, "SV001", "SQL", "Cơ sở dữ liệu", 2, 9.5, grades_path)
    # SV001: Python 9.0 (A+, 4.0) x3 + CSDL 9.5 (A+, 4.0) x2 => GPA10=9.2, GPA4=4.0 -> Xuất sắc
    # SV002: Kinh tế vi mô 3.0 (F, 0.0) x3 + Kế toán 5.0 (D+, 1.5) x3 => GPA10=4.0, GPA4=0.75 -> Kém
    gpa_rows = {
        r["student_id"]: r
        for r in compute_student_gpa(spark, students_path, grades_path).collect()
    }
    assert gpa_rows["SV001"]["gpa"] == 9.2
    assert gpa_rows["SV001"]["gpa_4"] == 4.0
    assert gpa_rows["SV001"]["rank"] == "Xuất sắc"
    assert gpa_rows["SV002"]["gpa"] == 4.0
    assert gpa_rows["SV002"]["gpa_4"] == 0.75
    assert gpa_rows["SV002"]["rank"] == "Kém"

    # 6. Rank distribution
    rank_dist = {
        r["rank"]: r["student_count"]
        for r in compute_rank_distribution(
            compute_student_gpa(spark, students_path, grades_path)
        ).collect()
    }
    assert rank_dist == {"Xuất sắc": 1, "Kém": 1}

    # 7. Faculty pass/fail stats
    fac_stats = {
        r["faculty"]: r
        for r in compute_faculty_pass_stats(spark, students_path, grades_path).collect()
    }
    assert fac_stats["CNTT"]["pass_rate"] == 100.0
    assert fac_stats["Kinh tế"]["pass_rate"] == 50.0
    assert fac_stats["Kinh tế"]["failed"] == 1

    # 8. Overview metrics
    overview = compute_overview_metrics(spark, students_path, grades_path)
    assert overview["total_students"] == 2
    assert overview["total_exams"] == 4
    assert overview["avg_gpa"] == 6.6
    assert overview["overall_pass_rate"] == 75.0

    # 9. Delete grade
    delete_grade(spark, "SV002", "Kế toán", grades_path)
    assert get_grades_by_student(spark, "SV002", grades_path).count() == 1

    # 10. Cascade delete student
    delete_student(spark, "SV002", students_path, grades_path)
    assert read_students(spark, students_path).count() == 1
    assert read_grades(spark, grades_path).filter("student_id = 'SV002'").count() == 0
