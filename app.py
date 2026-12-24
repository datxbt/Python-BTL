"""Streamlit UI for Student Management & Academic Analytics (Thang Long University) styled after propr.xyz."""

from __future__ import annotations

import html
from pathlib import Path
import time

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from pyspark.sql import functions as F

from init_sample_data import init_sample_data
from src.analytics_service import (
    RANK_ORDER,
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
    read_students,
    search_students,
    update_grade,
    update_student,
)
from src.ml_service import run_student_clustering, train_early_warning_model
from src.spark_session import GRADES_PARQUET, STUDENTS_PARQUET, get_spark_session

st.set_page_config(
    page_title="TLU Academic Analytics — PySpark",
    layout="wide",
)

DEFAULT_FACULTIES = [
    "Khoa Công nghệ thông tin",
    "Khoa Kinh tế - Quản lý",
    "Khoa Truyền thông đa phương tiện",
    "Khoa Ngoại ngữ",
    "Khoa Du lịch",
    "Khoa Khoa học xã hội và nhân văn",
    "Khoa Khoa học sức khỏe",
    "Khoa Âm nhạc ứng dụng",
]


DARKVEIL_BG_PATH = Path(__file__).resolve().parent / "assets" / "darkveil_bg.html"


def inject_darkveil_background() -> None:
    """Mount DarkVeil Eco WebGL wallpaper as a fixed full-viewport background behind Streamlit."""
    if DARKVEIL_BG_PATH.exists():
        components.html(DARKVEIL_BG_PATH.read_text(encoding="utf-8"), height=0, scrolling=False)


def inject_propr_theme() -> None:
    """Inject propr.xyz-inspired Dark Precision UI CSS (Zinc 950/900 + Emerald 400 + Instrument Serif & JetBrains Mono)."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        :root {
            --bg-canvas: #09090b;
            --bg-inset: #0a0a0a;
            --bg-surface: rgba(24, 24, 27, 0.58);
            --bg-surface-solid: #18181b;
            --border-subtle: #27272a;
            --border-hover: #3f3f46;
            --text-primary: #fafafa;
            --text-secondary: #a1a1aa;
            --text-muted: #71717a;
            --accent-emerald: #34d399;
            --accent-emerald-dark: #10b981;
            --accent-blue: #60a5fa;
        }

        /* Global Canvas (transparent over DarkVeil WebGL wallpaper) */
        html, body {
            background-color: var(--bg-canvas) !important;
            color: var(--text-primary) !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }

        [data-testid="stAppViewContainer"], .stApp, [data-testid="stMain"] {
            background: transparent !important;
            color: var(--text-primary) !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }

        [data-testid="stMain"] > div {
            position: relative;
            z-index: 1;
        }

        [data-testid="stHeader"] {
            background-color: rgba(9, 9, 11, 0.55) !important;
            backdrop-filter: blur(10px);
            border-bottom: 1px solid rgba(39, 39, 42, 0.6);
            z-index: 10 !important;
        }

        .block-container {
            max-width: 1320px !important;
            padding-top: 4.75rem !important;
            padding-bottom: 4rem !important;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: rgba(10, 10, 12, 0.78) !important;
            backdrop-filter: blur(14px);
            border-right: 1px solid var(--border-subtle) !important;
            z-index: 5 !important;
        }

        section[data-testid="stSidebar"] .block-container {
            padding-top: 2rem !important;
        }

        /* Hero Header (Propr Editorial Serif + Gradient) */
        .propr-hero {
            padding: 0.75rem 0 1.75rem 0;
            border-bottom: 1px solid rgba(39, 39, 42, 0.65);
            margin-bottom: 1.75rem;
        }

        .propr-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 5px 12px;
            border-radius: 9999px;
            border: 1px solid rgba(255, 255, 255, 0.12);
            background: rgba(255, 255, 255, 0.03);
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #d4d4d8;
            margin-bottom: 14px;
        }

        .propr-pill-dot {
            width: 6px;
            height: 6px;
            border-radius: 9999px;
            background-color: var(--accent-emerald);
            display: inline-block;
        }

        .propr-hero-title {
            font-family: 'Instrument Serif', Georgia, serif !important;
            font-size: 54px !important;
            font-weight: 400 !important;
            line-height: 1.04 !important;
            letter-spacing: -0.02em !important;
            margin: 0 0 10px 0 !important;
            background: linear-gradient(187.59deg, #ffffff 16.67%, rgba(255, 255, 255, 0.52) 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .propr-hero-subtitle {
            font-size: 15px;
            line-height: 1.5;
            color: rgba(250, 250, 250, 0.62);
            max-width: 760px;
            margin: 0;
        }

        /* Section Kickers (Emerald uppercase label like Propr Brand Guidelines) */
        .propr-kicker {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: var(--accent-emerald);
            margin-bottom: 4px;
        }

        .propr-section-title {
            font-family: 'Inter', sans-serif;
            font-size: 22px;
            font-weight: 600;
            letter-spacing: -0.02em;
            color: #ffffff;
            margin: 0 0 14px 0;
        }

        .propr-card-title {
            font-family: 'Inter', sans-serif;
            font-size: 15px;
            font-weight: 600;
            letter-spacing: -0.01em;
            color: #fafafa;
            margin: 0 0 10px 0;
        }

        /* Propr KPI Grid Cards */
        .propr-kpi-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 14px;
            margin: 14px 0 24px 0;
        }

        @media (max-width: 1024px) {
            .propr-kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        .propr-kpi-card {
            background:
                radial-gradient(120% 35% at 50% 0%, rgba(250, 250, 250, 0.06), transparent 70%),
                rgba(18, 18, 22, 0.72);
            backdrop-filter: blur(12px);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 18px 20px;
            transition: border-color 150ms ease;
        }

        .propr-kpi-card:hover {
            border-color: var(--border-hover);
        }

        .propr-kpi-label {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--text-muted);
            margin-bottom: 8px;
        }

        .propr-kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 26px;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #ffffff;
            line-height: 1.15;
        }

        .propr-kpi-value.accent {
            color: var(--accent-emerald);
        }

        .propr-kpi-sub {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: var(--text-muted);
            margin-top: 6px;
        }

        /* Sidebar Info Card */
        .propr-meta-card {
            background: rgba(24, 24, 27, 0.6);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 14px 16px;
            margin-bottom: 14px;
        }

        .propr-meta-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 6px 0;
            border-bottom: 1px solid rgba(39, 39, 42, 0.5);
            font-size: 13px;
        }

        .propr-meta-row:last-child {
            border-bottom: none;
            padding-bottom: 0;
        }

        .propr-meta-key {
            color: var(--text-muted);
        }

        .propr-meta-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            color: var(--text-primary);
        }

        .propr-meta-val.ok {
            color: var(--accent-emerald);
        }

        /* Student Banner */
        .propr-student-banner {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            background:
                radial-gradient(120% 45% at 0% 0%, rgba(52, 211, 153, 0.08), transparent 65%),
                rgba(24, 24, 27, 0.65);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 16px 20px;
            margin: 10px 0 18px 0;
        }

        .propr-student-name {
            font-size: 18px;
            font-weight: 600;
            color: #ffffff;
        }

        .propr-student-id {
            font-family: 'JetBrains Mono', monospace;
            font-size: 13px;
            font-weight: 600;
            color: var(--accent-emerald);
            background: rgba(52, 211, 153, 0.1);
            border: 1px solid rgba(52, 211, 153, 0.25);
            border-radius: 6px;
            padding: 3px 8px;
            margin-right: 10px;
        }

        .propr-student-meta {
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            color: var(--text-secondary);
        }

        /* Segmented Control Tabs (Propr style) */
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 4px;
            gap: 4px;
            width: fit-content;
            margin-bottom: 1.5rem;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            background: transparent !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 8px 18px !important;
            color: rgba(250, 250, 250, 0.58) !important;
            font-size: 14px !important;
            font-weight: 500 !important;
            transition: all 150ms cubic-bezier(0.4, 0, 0.2, 1) !important;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
            color: #fafafa !important;
            background: rgba(255, 255, 255, 0.06) !important;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
            background: #fafafa !important;
            color: #09090b !important;
            font-weight: 600 !important;
        }

        div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
        div[data-testid="stTabs"] [data-baseweb="tab-border"] {
            display: none !important;
        }

        /* Forms & Cards */
        div[data-testid="stForm"] {
            background: rgba(18, 18, 22, 0.72) !important;
            backdrop-filter: blur(12px);
            border: 1px solid var(--border-subtle) !important;
            border-radius: 16px !important;
            padding: 20px !important;
        }

        /* Inputs & Selectboxes */
        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div {
            background-color: var(--bg-inset) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 8px !important;
            color: var(--text-primary) !important;
        }

        div[data-baseweb="input"] > div:focus-within,
        div[data-baseweb="select"] > div:focus-within {
            border-color: var(--accent-emerald) !important;
            box-shadow: 0 0 0 1px rgba(52, 211, 153, 0.25) !important;
        }

        label[data-testid="stWidgetLabel"] p {
            font-size: 12px !important;
            font-weight: 500 !important;
            color: var(--text-secondary) !important;
        }

        /* Buttons */
        button[kind="primary"],
        div[data-testid="stFormSubmitButton"] button[kind="primary"] {
            background-color: #fafafa !important;
            color: #09090b !important;
            border: 1px solid #fafafa !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 13px !important;
            transition: all 150ms ease !important;
        }

        button[kind="primary"]:hover,
        div[data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
            background-color: #ffffff !important;
            transform: translateY(-1px);
        }

        button[kind="secondary"],
        div[data-testid="stFormSubmitButton"] button[kind="secondary"] {
            background-color: #18181b !important;
            color: #fafafa !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 10px !important;
            font-weight: 500 !important;
            font-size: 13px !important;
            transition: all 150ms ease !important;
        }

        button[kind="secondary"]:hover,
        div[data-testid="stFormSubmitButton"] button[kind="secondary"]:hover {
            background-color: #27272a !important;
            border-color: var(--border-hover) !important;
        }

        /* Dataframes */
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--border-subtle) !important;
            border-radius: 12px !important;
            overflow: hidden !important;
        }

        /* Alerts */
        div[data-testid="stAlert"] {
            background-color: rgba(24, 24, 27, 0.7) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 12px !important;
            color: var(--text-primary) !important;
        }

        /* Dividers */
        hr {
            border-color: rgba(39, 39, 42, 0.7) !important;
            margin: 1.75rem 0 !important;
        }

        /* Telemetry caption */
        .propr-telemetry {
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            color: var(--text-muted);
            margin-bottom: 6px;
        }

        .propr-telemetry strong {
            color: var(--accent-emerald);
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_grid(items: list[tuple[str, str, str, bool]]) -> None:
    """Render a Propr-style flat-bordered monospace KPI grid. Each item: (label, value, sub, is_accent)."""
    cards = []
    for label, value, sub, is_accent in items:
        val_cls = "propr-kpi-value accent" if is_accent else "propr-kpi-value"
        cards.append(
            f'<div class="propr-kpi-card">'
            f'<div class="propr-kpi-label">{html.escape(label)}</div>'
            f'<div class="{val_cls}">{html.escape(value)}</div>'
            f'<div class="propr-kpi-sub">{html.escape(sub)}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="propr-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def _file_size_label(path) -> tuple[str, bool]:
    if not path.exists():
        return ("Chưa có", False)
    size_mb = path.stat().st_size / (1024 * 1024)
    return (f"{size_mb:.2f} MB", True)


def _apply_propr_plotly_layout(fig, y_range: list[float] | None = None) -> None:
    """Style Plotly charts to match propr.xyz/transparency dark precision charts."""
    fig.update_layout(
        paper_bgcolor="rgba(24, 24, 27, 0.55)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(family="Inter, sans-serif", color="#a1a1aa", size=12),
        margin=dict(t=28, b=24, l=24, r=20),
        xaxis=dict(
            showgrid=False,
            linecolor="#27272a",
            tickfont=dict(family="JetBrains Mono, monospace", size=11, color="#a1a1aa"),
            title_font=dict(size=12, color="#71717a"),
        ),
        yaxis=dict(
            gridcolor="rgba(255, 255, 255, 0.06)",
            griddash="dot",
            zerolinecolor="#27272a",
            tickfont=dict(family="JetBrains Mono, monospace", size=11, color="#71717a"),
            title_font=dict(size=12, color="#71717a"),
            range=y_range,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=12, color="#a1a1aa"),
        ),
    )


def render_sidebar(spark) -> None:
    """Render sidebar with Spark telemetry and TLU dataset generator controls."""
    with st.sidebar:
        st.markdown('<div class="propr-kicker">RUNTIME</div>', unsafe_allow_html=True)
        st.markdown('<div class="propr-section-title">Apache Spark</div>', unsafe_allow_html=True)

        sv_label, sv_ok = _file_size_label(STUDENTS_PARQUET)
        gr_label, gr_ok = _file_size_label(GRADES_PARQUET)
        sv_cls = "propr-meta-val ok" if sv_ok else "propr-meta-val"
        gr_cls = "propr-meta-val ok" if gr_ok else "propr-meta-val"

        st.markdown(
            f"""
            <div class="propr-meta-card">
                <div class="propr-meta-row">
                    <span class="propr-meta-key">Spark Version</span>
                    <span class="propr-meta-val">{html.escape(spark.version)}</span>
                </div>
                <div class="propr-meta-row">
                    <span class="propr-meta-key">Master</span>
                    <span class="propr-meta-val">{html.escape(spark.sparkContext.master)}</span>
                </div>
                <div class="propr-meta-row">
                    <span class="propr-meta-key">students.parquet</span>
                    <span class="{sv_cls}">{html.escape(sv_label)}</span>
                </div>
                <div class="propr-meta-row">
                    <span class="propr-meta-key">grades.parquet</span>
                    <span class="{gr_cls}">{html.escape(gr_label)}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="propr-kicker">DATASET</div>', unsafe_allow_html=True)
        st.markdown('<div class="propr-card-title">Dữ liệu mô phỏng TLU</div>', unsafe_allow_html=True)
        cohort_preset = st.selectbox(
            "Cấu hình khóa học",
            options=[
                (31, 39, None, "Chuẩn TLU K31–K39 (26,169 SV | ~1.03M điểm)"),
                (35, 39, None, "Chuẩn TLU K35–K39 (14,169 SV | ~430K điểm)"),
                (31, 39, 6_000, "Mở rộng Big Data K31–K39 (54,000 SV | ~2.14M điểm)"),
            ],
            format_func=lambda item: item[3],
        )
        if st.button("Khởi tạo lại dữ liệu", type="primary", use_container_width=True):
            start_c, end_c, per_c, label = cohort_preset
            with st.spinner(f"Đang sinh dữ liệu {label}..."):
                n_sv, n_gr, elapsed = init_sample_data(
                    start_cohort=start_c,
                    end_cohort=end_c,
                    students_per_cohort=per_c,
                )
            st.success(f"Đã tạo {n_sv:,} SV và {n_gr:,} bản ghi điểm trong {elapsed:.2f}s.")
            st.rerun()

        st.divider()
        st.caption(
            "Xử lý dữ liệu bằng Apache Spark DataFrame (filter, unionByName, join, groupBy, agg) "
            "lưu trữ dạng cột Parquet nén Snappy."
        )


def render_students_tab(spark) -> None:
    """Tab 1: Quản lý Sinh viên."""
    st.markdown('<div class="propr-kicker">DIRECTORY</div>', unsafe_allow_html=True)
    st.markdown('<div class="propr-section-title">Danh sách Sinh viên</div>', unsafe_allow_html=True)

    students_df = read_students(spark)
    total_students = students_df.count()
    existing_faculties = sorted(
        row["faculty"]
        for row in students_df.select("faculty").distinct().collect()
        if row["faculty"]
    )

    col_search, col_filter, col_limit = st.columns([3, 1.4, 0.9])
    with col_search:
        keyword = st.text_input(
            "Tìm kiếm theo Mã SV, Lớp hoặc Họ tên",
            placeholder="VD: A44001, TI3601, QF35CL01, NE3901...",
            key="student_search_keyword",
        )
    with col_filter:
        faculty_filter = st.selectbox(
            "Lọc theo Khoa",
            options=["Tất cả"] + existing_faculties,
            key="student_faculty_filter",
        )
    with col_limit:
        display_limit = st.selectbox(
            "Số dòng hiển thị",
            options=[50, 100, 200, 500],
            index=1,
            key="student_display_limit",
        )

    filtered_df = search_students(spark, keyword=keyword, faculty_filter=faculty_filter)
    matched_count = filtered_df.count()
    filtered_pdf = filtered_df.limit(display_limit).toPandas()

    if filtered_pdf.empty:
        st.warning("Không tìm thấy sinh viên nào phù hợp.")
    else:
        display_df = filtered_pdf.rename(
            columns={
                "student_id": "Mã SV",
                "full_name": "Họ và tên",
                "class_name": "Lớp",
                "faculty": "Khoa",
            }
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        st.markdown(
            f'<div class="propr-telemetry">Hiển thị <strong>{len(filtered_pdf):,}</strong> / '
            f'{matched_count:,} kết quả khớp (Tổng toàn trường: {total_students:,} sinh viên)</div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown('<div class="propr-kicker">OPERATIONS</div>', unsafe_allow_html=True)
    st.markdown('<div class="propr-section-title">Thao tác CRUD trên Spark DataFrame</div>', unsafe_allow_html=True)

    col_add, col_edit, col_delete = st.columns(3)
    faculty_options = sorted(set(DEFAULT_FACULTIES + existing_faculties))

    # --- Create ---
    with col_add:
        st.markdown('<div class="propr-card-title">Thêm sinh viên mới</div>', unsafe_allow_html=True)
        with st.form("form_create_student", clear_on_submit=True):
            new_id = st.text_input("Mã sinh viên *", placeholder="VD: A58170")
            new_name = st.text_input("Họ và tên *", placeholder="VD: Trần Minh Khôi")
            new_class = st.text_input("Lớp *", placeholder="VD: TI3901")
            new_faculty = st.selectbox("Khoa *", options=faculty_options)
            submitted_add = st.form_submit_button("Thêm sinh viên", type="primary", use_container_width=True)

            if submitted_add:
                try:
                    create_student(spark, new_id, new_name, new_class, new_faculty)
                    st.success(f"Đã thêm sinh viên {new_id.strip().upper()}.")
                    st.rerun()
                except ValueError as err:
                    st.error(str(err))

    # --- Update ---
    with col_edit:
        st.markdown('<div class="propr-card-title">Cập nhật thông tin</div>', unsafe_allow_html=True)
        edit_id = st.text_input(
            "Nhập Mã SV cần sửa",
            value="A44001",
            placeholder="VD: A44001 (K35), A46901 (K36), A55170 (K39)",
            key="edit_student_id_input",
        ).strip().upper()

        found_edit = students_df.filter(F.col("student_id") == edit_id).limit(1).collect() if edit_id else []
        if not found_edit:
            st.info(f"Không tìm thấy sinh viên {edit_id}.")
        else:
            current_row = found_edit[0]
            current_faculty_idx = (
                faculty_options.index(current_row["faculty"])
                if current_row["faculty"] in faculty_options
                else 0
            )
            with st.form("form_update_student"):
                upd_name = st.text_input("Họ và tên", value=current_row["full_name"])
                upd_class = st.text_input("Lớp", value=current_row["class_name"])
                upd_faculty = st.selectbox("Khoa", options=faculty_options, index=current_faculty_idx)
                submitted_upd = st.form_submit_button("Lưu thay đổi", use_container_width=True)

                if submitted_upd:
                    try:
                        update_student(spark, edit_id, upd_name, upd_class, upd_faculty)
                        st.success(f"Đã cập nhật sinh viên {edit_id}.")
                        st.rerun()
                    except ValueError as err:
                        st.error(str(err))

    # --- Delete ---
    with col_delete:
        st.markdown('<div class="propr-card-title">Xóa sinh viên</div>', unsafe_allow_html=True)
        del_id = st.text_input(
            "Nhập Mã SV cần xóa",
            value="",
            placeholder="VD: A58169",
            key="delete_student_id_input",
        ).strip().upper()

        found_del = students_df.filter(F.col("student_id") == del_id).limit(1).collect() if del_id else []
        if not del_id:
            st.info("Nhập chính xác Mã SV muốn xóa.")
        elif not found_del:
            st.warning(f"Không tìm thấy sinh viên {del_id}.")
        else:
            sv = found_del[0]
            st.warning(
                f"Xóa {sv['student_id']} - {sv['full_name']} ({sv['class_name']}) "
                "sẽ đồng thời xóa toàn bộ điểm học phần của sinh viên này."
            )
            if st.button("Xác nhận xóa sinh viên", type="secondary", use_container_width=True):
                delete_student(spark, del_id)
                st.success(f"Đã xóa sinh viên {del_id} và toàn bộ điểm liên quan.")
                st.rerun()


def render_grades_tab(spark) -> None:
    """Tab 2: Quản lý Điểm học phần theo Mã sinh viên."""
    st.markdown('<div class="propr-kicker">TRANSCRIPT</div>', unsafe_allow_html=True)
    st.markdown('<div class="propr-section-title">Quản lý Điểm học phần</div>', unsafe_allow_html=True)

    selected_sid = st.text_input(
        "Nhập Mã sinh viên cần tra cứu / cập nhật điểm",
        value="A44001",
        placeholder="VD: A44001 (K35), A46901 (K36), A55170 (K39)",
        key="grades_selected_student_input",
    ).strip().upper()

    if not selected_sid:
        st.info("Vui lòng nhập Mã sinh viên.")
        return

    student_rows = read_students(spark).filter(F.col("student_id") == selected_sid).limit(1).collect()
    if not student_rows:
        st.warning(f"Không tìm thấy sinh viên có mã {selected_sid}.")
        return

    sv = student_rows[0]
    st.markdown(
        f"""
        <div class="propr-student-banner">
            <div>
                <span class="propr-student-id">{html.escape(sv['student_id'])}</span>
                <span class="propr-student-name">{html.escape(sv['full_name'])}</span>
            </div>
            <div class="propr-student-meta">
                Lớp: {html.escape(sv['class_name'])} &nbsp;·&nbsp; {html.escape(sv['faculty'])}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    grades_pdf = get_grades_by_student(spark, selected_sid).toPandas()

    def _to_letter_and_4(s: float) -> tuple[str, float]:
        if s >= 9.0:
            return ("A+", 4.0)
        if s >= 8.5:
            return ("A", 4.0)
        if s >= 8.0:
            return ("B+", 3.5)
        if s >= 7.0:
            return ("B", 3.0)
        if s >= 6.5:
            return ("C+", 2.5)
        if s >= 5.5:
            return ("C", 2.0)
        if s >= 5.0:
            return ("D+", 1.5)
        if s >= 4.0:
            return ("D", 1.0)
        return ("F", 0.0)

    if grades_pdf.empty:
        _render_kpi_grid(
            [
                ("Số học phần", "0", "Chưa có dữ liệu", False),
                ("Tổng tín chỉ", "0", "Khung 130 TC", False),
                ("GPA (hệ 4)", "—", "Thang ĐHTL 2026", True),
                ("GPA (hệ 10)", "—", "Trọng số tín chỉ", False),
                ("Học phần F", "0", "Ngưỡng < 4.0", False),
            ]
        )
    else:
        total_credits = int(grades_pdf["credits"].sum())
        weighted_gpa10 = round(
            float((grades_pdf["score"] * grades_pdf["credits"]).sum() / total_credits), 2
        )
        pts4 = grades_pdf["score"].apply(lambda s: _to_letter_and_4(s)[1])
        weighted_gpa4 = round(float((pts4 * grades_pdf["credits"]).sum() / total_credits), 2)
        failed_count = int((grades_pdf["score"] < 4.0).sum())
        pct_progress = min(100.0, round((total_credits / 130.0) * 100.0, 1))

        _render_kpi_grid(
            [
                ("Số học phần", f"{len(grades_pdf)}", "Đã ghi nhận", False),
                ("Tổng tín chỉ", f"{total_credits}", f"{pct_progress}% khung 130 TC", False),
                ("GPA (hệ 4)", f"{weighted_gpa4:.2f}", "Thang ĐHTL 2026", True),
                ("GPA (hệ 10)", f"{weighted_gpa10:.2f}", "Trọng số tín chỉ", False),
                ("Học phần F", f"{failed_count}", "Điểm < 4.0", False),
            ]
        )

    st.markdown('<div class="propr-card-title">Bảng điểm chi tiết</div>', unsafe_allow_html=True)
    if grades_pdf.empty:
        st.info(f"Sinh viên {selected_sid} chưa có điểm học phần nào.")
    else:
        display_grades = grades_pdf.copy()
        display_grades["letter"] = display_grades["score"].apply(lambda s: _to_letter_and_4(s)[0])
        display_grades["point_4"] = display_grades["score"].apply(lambda s: _to_letter_and_4(s)[1])
        display_grades["status"] = display_grades["score"].apply(
            lambda s: "Đạt" if s >= 4.0 else "Không đạt (F)"
        )
        display_grades = display_grades.rename(
            columns={
                "student_id": "Mã SV",
                "subject_name": "Học phần",
                "credits": "Tín chỉ",
                "score": "Điểm (hệ 10)",
                "letter": "Điểm chữ",
                "point_4": "Điểm (hệ 4)",
                "status": "Trạng thái",
            }
        )
        st.dataframe(display_grades, use_container_width=True, hide_index=True)

    st.divider()
    col_add, col_edit, col_del = st.columns(3)

    # --- Add Grade ---
    with col_add:
        st.markdown('<div class="propr-card-title">Thêm điểm học phần</div>', unsafe_allow_html=True)
        with st.form("form_add_grade", clear_on_submit=True):
            subj_name = st.text_input("Tên học phần *", placeholder="VD: AIS1401 - Trí tuệ nhân tạo")
            subj_credits = st.number_input("Số tín chỉ *", min_value=1, max_value=10, value=3, step=1)
            subj_score = st.number_input(
                "Điểm số (0.0 - 10.0) *", min_value=0.0, max_value=10.0, value=8.0, step=0.1
            )
            add_btn = st.form_submit_button("Thêm điểm", type="primary", use_container_width=True)

            if add_btn:
                try:
                    create_grade(spark, selected_sid, subj_name, int(subj_credits), float(subj_score))
                    st.success(f"Đã thêm điểm học phần {subj_name.strip()} cho {selected_sid}.")
                    st.rerun()
                except ValueError as err:
                    st.error(str(err))

    # --- Edit Grade ---
    with col_edit:
        st.markdown('<div class="propr-card-title">Sửa điểm học phần</div>', unsafe_allow_html=True)
        if grades_pdf.empty:
            st.info("Chưa có học phần để sửa.")
        else:
            subjects = grades_pdf["subject_name"].tolist()
            edit_subj = st.selectbox("Chọn học phần cần sửa", options=subjects, key="edit_grade_subject")
            cur_grade = grades_pdf[grades_pdf["subject_name"] == edit_subj].iloc[0]

            with st.form("form_edit_grade"):
                upd_subj_name = st.text_input("Tên học phần", value=cur_grade["subject_name"])
                upd_credits = st.number_input(
                    "Số tín chỉ", min_value=1, max_value=10, value=int(cur_grade["credits"]), step=1
                )
                upd_score = st.number_input(
                    "Điểm số (0.0 - 10.0)",
                    min_value=0.0,
                    max_value=10.0,
                    value=float(cur_grade["score"]),
                    step=0.1,
                )
                upd_btn = st.form_submit_button("Cập nhật điểm", use_container_width=True)

                if upd_btn:
                    try:
                        update_grade(
                            spark,
                            selected_sid,
                            edit_subj,
                            upd_subj_name,
                            int(upd_credits),
                            float(upd_score),
                        )
                        st.success(f"Đã cập nhật điểm học phần {upd_subj_name.strip()}.")
                        st.rerun()
                    except ValueError as err:
                        st.error(str(err))

    # --- Delete Grade ---
    with col_del:
        st.markdown('<div class="propr-card-title">Xóa điểm học phần</div>', unsafe_allow_html=True)
        if grades_pdf.empty:
            st.info("Chưa có học phần để xóa.")
        else:
            subjects = grades_pdf["subject_name"].tolist()
            del_subj = st.selectbox("Chọn học phần cần xóa", options=subjects, key="delete_grade_subject")
            st.warning(f"Xóa điểm học phần {del_subj} của sinh viên {selected_sid}?")
            if st.button("Xác nhận xóa điểm", type="secondary", use_container_width=True):
                delete_grade(spark, selected_sid, del_subj)
                st.success(f"Đã xóa điểm học phần {del_subj}.")
                st.rerun()


def render_analytics_tab(spark) -> None:
    """Tab 3: Phân tích kết quả học tập bằng Apache Spark."""
    st.markdown('<div class="propr-kicker">TRANSPARENCY · SPARK ANALYTICS</div>', unsafe_allow_html=True)
    st.markdown('<div class="propr-section-title">Phân tích Kết quả Học tập Toàn trường</div>', unsafe_allow_html=True)

    t0 = time.perf_counter()
    overview = compute_overview_metrics(spark)
    gpa_df = compute_student_gpa(spark)
    rank_dist_pdf = compute_rank_distribution(gpa_df).toPandas()
    faculty_stats_pdf = compute_faculty_pass_stats(spark).toPandas()
    elapsed = time.perf_counter() - t0

    st.markdown(
        f'<div class="propr-telemetry">Apache Spark tổng hợp <strong>{overview["total_students"]:,}</strong> '
        f'sinh viên và <strong>{overview["total_exams"]:,}</strong> lượt thi trong '
        f'<strong>{elapsed:.2f}s</strong></div>',
        unsafe_allow_html=True,
    )

    _render_kpi_grid(
        [
            ("Tổng số sinh viên", f"{overview['total_students']:,}", "K31 – K39 · TLU", False),
            ("GPA TB (hệ 4)", f"{overview['avg_gpa_4']:.2f}", "Thang quy đổi 4.0", True),
            ("GPA TB (hệ 10)", f"{overview['avg_gpa']:.2f}", "Trọng số tín chỉ", False),
            ("Tỷ lệ qua môn", f"{overview['overall_pass_rate']:.2f}%", "Ngưỡng >= 4.0 (D)", True),
            ("Tổng lượt thi", f"{overview['total_exams']:,}", "Bản ghi Parquet", False),
        ]
    )

    col_chart1, col_chart2 = st.columns(2)

    # --- Chart 1: Academic Rank Distribution ---
    with col_chart1:
        st.markdown('<div class="propr-card-title">Phân bố xếp loại học lực toàn trường (Thang 4)</div>', unsafe_allow_html=True)
        if rank_dist_pdf.empty:
            st.info("Chưa có dữ liệu điểm để xếp loại học lực.")
        else:
            rank_full = pd.DataFrame({"rank": RANK_ORDER}).merge(
                rank_dist_pdf, on="rank", how="left"
            )
            rank_full["student_count"] = rank_full["student_count"].fillna(0).astype(int)

            fig_rank = px.bar(
                rank_full,
                x="rank",
                y="student_count",
                text="student_count",
                color="rank",
                color_discrete_map={
                    "Xuất sắc": "#34d399",
                    "Giỏi": "#60a5fa",
                    "Khá": "#a78bfa",
                    "Trung bình": "#fbbf24",
                    "Yếu": "#71717a",
                    "Kém": "#f43f5e",
                },
                labels={"rank": "Xếp loại học lực", "student_count": "Số sinh viên"},
            )
            fig_rank.update_traces(
                texttemplate="%{text:,}",
                textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=11, color="#fafafa"),
                marker_line_width=0,
            )
            _apply_propr_plotly_layout(fig_rank)
            fig_rank.update_layout(showlegend=False)
            st.plotly_chart(fig_rank, use_container_width=True)

    # --- Chart 2: Pass/Fail Rate by Faculty ---
    with col_chart2:
        st.markdown('<div class="propr-card-title">Tỷ lệ qua môn / trượt môn theo Khoa</div>', unsafe_allow_html=True)
        if faculty_stats_pdf.empty:
            st.info("Chưa có dữ liệu điểm để thống kê theo khoa.")
        else:
            melted = faculty_stats_pdf.melt(
                id_vars=["faculty"],
                value_vars=["pass_rate", "fail_rate"],
                var_name="Trạng thái",
                value_name="Tỷ lệ (%)",
            )
            melted["Trạng thái"] = melted["Trạng thái"].map(
                {"pass_rate": "Qua môn (%)", "fail_rate": "Trượt môn (%)"}
            )
            fig_faculty = px.bar(
                melted,
                x="faculty",
                y="Tỷ lệ (%)",
                color="Trạng thái",
                barmode="group",
                text="Tỷ lệ (%)",
                color_discrete_map={
                    "Qua môn (%)": "#34d399",
                    "Trượt môn (%)": "#52525b",
                },
                labels={"faculty": ""},
            )
            fig_faculty.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=10, color="#d4d4d8"),
                marker_line_width=0,
            )
            _apply_propr_plotly_layout(fig_faculty, y_range=[0, 115])
            st.plotly_chart(fig_faculty, use_container_width=True)

    # --- Table: Faculty Pass/Fail Stats ---
    st.markdown('<div class="propr-card-title">Bảng thống kê chi tiết theo Khoa</div>', unsafe_allow_html=True)
    if faculty_stats_pdf.empty:
        st.info("Chưa có dữ liệu thống kê theo khoa.")
    else:
        display_faculty = faculty_stats_pdf.rename(
            columns={
                "faculty": "Khoa",
                "total_exams": "Tổng lượt thi",
                "passed": "Lượt qua môn",
                "failed": "Lượt trượt môn",
                "pass_rate": "Tỷ lệ qua môn (%)",
                "fail_rate": "Tỷ lệ trượt (%)",
            }
        )
        st.dataframe(display_faculty, use_container_width=True, hide_index=True)

    st.divider()

    # --- Table: Top-N Student GPA & Ranking ---
    st.markdown('<div class="propr-kicker">LEADERBOARD</div>', unsafe_allow_html=True)
    st.markdown('<div class="propr-section-title">Bảng xếp hạng GPA sinh viên (Top-N)</div>', unsafe_allow_html=True)
    faculties = ["Tất cả"] + sorted(
        faculty_stats_pdf["faculty"].tolist() if not faculty_stats_pdf.empty else DEFAULT_FACULTIES
    )
    c1, c2, c3 = st.columns([2, 1.4, 0.9])
    with c1:
        gpa_keyword = st.text_input(
            "Tìm theo Mã SV / Họ tên",
            placeholder="VD: A44001...",
            key="gpa_search_kw",
        )
    with c2:
        sel_fac = st.selectbox("Lọc theo Khoa", options=faculties, key="gpa_faculty_filter")
    with c3:
        top_n = st.selectbox("Hiển thị Top", options=[50, 100, 500], index=1, key="gpa_top_n")

    filtered_gpa_df = gpa_df
    if sel_fac != "Tất cả":
        filtered_gpa_df = filtered_gpa_df.filter(F.col("faculty") == sel_fac)
    if gpa_keyword.strip():
        kw = gpa_keyword.strip().lower()
        filtered_gpa_df = filtered_gpa_df.filter(
            F.lower(F.col("student_id")).contains(kw) | F.lower(F.col("full_name")).contains(kw)
        )

    gpa_pdf = filtered_gpa_df.limit(top_n).toPandas()
    if gpa_pdf.empty:
        st.info("Không có sinh viên nào phù hợp.")
    else:
        display_gpa = gpa_pdf.rename(
            columns={
                "student_id": "Mã SV",
                "full_name": "Họ và tên",
                "class_name": "Lớp",
                "faculty": "Khoa",
                "subject_count": "Số môn",
                "total_credits": "Tổng tín chỉ",
                "gpa": "GPA (hệ 10)",
                "gpa_4": "GPA (hệ 4)",
                "rank": "Xếp loại (ĐHTL)",
            }
        )
        st.dataframe(display_gpa, use_container_width=True, hide_index=True)


def render_ml_tab(spark) -> None:
    """Tab 4: Spark MLlib — Early Warning (RandomForest / LogisticRegression) & K-Means Clustering."""
    st.markdown('<div class="propr-kicker">SPARK MLLIB · PREDICTIVE ANALYTICS</div>', unsafe_allow_html=True)
    st.markdown('<div class="propr-section-title">Dự đoán Sớm Nguy cơ & Phân cụm Hồ sơ Sinh viên</div>', unsafe_allow_html=True)
    st.caption(
        "Huấn luyện trực tiếp trên Apache Spark MLlib (Pipeline: VectorAssembler -> StandardScaler -> Model) "
        "từ 5 đặc trưng học tập năm 1–2."
    )

    # =========================================================================
    # SECTION A: EARLY WARNING (SUPERVISED LEARNING)
    # =========================================================================
    st.markdown('<div class="propr-kicker">01 · SUPERVISED LEARNING</div>', unsafe_allow_html=True)
    st.markdown('<div class="propr-card-title">Dự đoán sớm nguy cơ rớt học lực (Early Warning cho K38–K39)</div>', unsafe_allow_html=True)

    c_mod, c_btn = st.columns([2, 1])
    with c_mod:
        model_choice = st.selectbox(
            "Thuật toán phân loại (Spark MLlib)",
            options=["RandomForest", "LogisticRegression"],
            format_func=lambda m: (
                "RandomForestClassifier (40 cây quyết định, phi tuyến)"
                if m == "RandomForest"
                else "LogisticRegression (Hồi quy logistic tuyến tính)"
            ),
            key="ml_ew_model_choice",
        )
    with c_btn:
        st.markdown("<div style='height: 26px'></div>", unsafe_allow_html=True)
        run_ew = st.button("Huấn luyện & Dự đoán Early Warning", type="primary", use_container_width=True)

    if run_ew:
        with st.spinner(f"Đang huấn luyện {model_choice} trên K31–K36 và dự đoán cho K38–K39..."):
            st.session_state["ml_ew_result"] = train_early_warning_model(
                spark, model_type=model_choice, top_k_predictions=300
            )

    ew_res = st.session_state.get("ml_ew_result")
    if ew_res is None:
        st.info(
            "Nhấn 'Huấn luyện & Dự đoán Early Warning' để Spark MLlib học từ dữ liệu khóa K31–K36 "
            "và chấm xác suất rủi ro cho sinh viên năm 1–2 (K38–K39)."
        )
    else:
        st.markdown(
            f'<div class="propr-telemetry">Mô hình <strong>{html.escape(ew_res["model_type"])}</strong> '
            f'huấn luyện trên <strong>{ew_res["train_count"]:,}</strong> SV, kiểm thử trên '
            f'<strong>{ew_res["test_count"]:,}</strong> SV trong <strong>{ew_res["elapsed"]:.2f}s</strong></div>',
            unsafe_allow_html=True,
        )
        _render_kpi_grid(
            [
                ("AUC-ROC (Test)", f"{ew_res['auc_roc']:.4f}", "Khả năng phân tách", True),
                ("Độ chính xác", f"{ew_res['accuracy']:.2f}%", "Tập kiểm thử 20%", False),
                ("F1-Score", f"{ew_res['f1_score']:.4f}", "Cân bằng Precision/Recall", False),
                ("SV K38–K39 đã soi", f"{ew_res['total_scored']:,}", "Năm 1–2 đang học", False),
                ("Nguy cơ cao (>=50%)", f"{ew_res['high_risk_count']:,}", "Cần cố vấn hỗ trợ", True),
            ]
        )

        col_imp, col_risk = st.columns([1, 1.5])
        with col_imp:
            st.markdown('<div class="propr-card-title">Mức độ ảnh hưởng của từng đặc trưng (%)</div>', unsafe_allow_html=True)
            imp_pdf = ew_res["importance_pdf"]
            fig_imp = px.bar(
                imp_pdf.sort_values("importance", ascending=True),
                x="importance",
                y="feature",
                orientation="h",
                text="importance",
                color_discrete_sequence=["#34d399"],
                labels={"importance": "Trọng số (%)", "feature": ""},
            )
            fig_imp.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=11, color="#fafafa"),
                marker_line_width=0,
            )
            _apply_propr_plotly_layout(fig_imp)
            fig_imp.update_layout(showlegend=False, xaxis=dict(range=[0, max(100, float(imp_pdf["importance"].max()) * 1.2)]))
            st.plotly_chart(fig_imp, use_container_width=True)

        with col_risk:
            st.markdown('<div class="propr-card-title">Danh sách Cảnh báo sớm Sinh viên K38–K39</div>', unsafe_allow_html=True)
            preds_pdf = ew_res["predictions_pdf"].copy()
            fac_list = ["Tất cả"] + sorted(preds_pdf["faculty"].dropna().unique().tolist())
            sel_ew_fac = st.selectbox("Lọc danh sách cảnh báo theo Khoa", options=fac_list, key="ml_ew_fac_filter")
            if sel_ew_fac != "Tất cả":
                preds_pdf = preds_pdf[preds_pdf["faculty"] == sel_ew_fac]

            display_preds = preds_pdf.rename(
                columns={
                    "student_id": "Mã SV",
                    "full_name": "Họ và tên",
                    "class_name": "Lớp",
                    "faculty": "Khoa",
                    "cohort": "Khóa",
                    "total_credits": "TC hiện tại",
                    "gpa_4": "GPA4 hiện tại",
                    "avg_early_core": "TB Cơ sở",
                    "avg_english": "TB Ngoại ngữ",
                    "fail_rate_early": "Tỷ lệ trượt (%)",
                    "risk_prob": "Xác suất rủi ro (%)",
                    "risk_level": "Mức cảnh báo",
                }
            )
            st.dataframe(display_preds, use_container_width=True, hide_index=True)

    st.divider()

    # =========================================================================
    # SECTION B: STUDENT CLUSTERING (UNSUPERVISED LEARNING - K-MEANS)
    # =========================================================================
    st.markdown('<div class="propr-kicker">02 · UNSUPERVISED LEARNING</div>', unsafe_allow_html=True)
    st.markdown('<div class="propr-card-title">Phân cụm hồ sơ học tập toàn trường (Spark MLlib K-Means)</div>', unsafe_allow_html=True)

    c_k, c_kbtn = st.columns([2, 1])
    with c_k:
        k_clusters = st.slider("Số cụm hồ sơ sinh viên (k)", min_value=3, max_value=6, value=4, step=1, key="ml_km_k")
    with c_kbtn:
        st.markdown("<div style='height: 22px'></div>", unsafe_allow_html=True)
        run_km = st.button("Chạy phân cụm K-Means", type="primary", use_container_width=True)

    if run_km:
        with st.spinner(f"Đang chạy K-Means (k={k_clusters}) trên toàn bộ sinh viên..."):
            st.session_state["ml_km_result"] = run_student_clustering(spark, k=k_clusters)

    km_res = st.session_state.get("ml_km_result")
    if km_res is None:
        st.info("Nhấn 'Chạy phân cụm K-Means' để Spark MLlib tự động phân nhóm toàn bộ sinh viên theo đặc trưng học tập.")
    else:
        st.markdown(
            f'<div class="propr-telemetry">K-Means (<strong>k = {km_res["k"]}</strong>) phân cụm '
            f'<strong>{km_res["total_students"]:,}</strong> sinh viên trong <strong>{km_res["elapsed"]:.2f}s</strong> '
            f'— Silhouette Score: <strong>{km_res["silhouette"]:.4f}</strong></div>',
            unsafe_allow_html=True,
        )

        col_sc, col_prof = st.columns([1.25, 1])
        with col_sc:
            st.markdown('<div class="propr-card-title">Bản đồ phân cụm: Chuyên ngành vs Ngoại ngữ (mẫu 2,000 SV)</div>', unsafe_allow_html=True)
            scatter_pdf = km_res["scatter_pdf"]
            fig_sc = px.scatter(
                scatter_pdf,
                x="avg_early_core",
                y="avg_english",
                color="cluster_name",
                hover_data=["student_id", "full_name", "class_name", "faculty", "gpa_4"],
                opacity=0.72,
                color_discrete_sequence=["#34d399", "#60a5fa", "#fbbf24", "#f43f5e", "#a78bfa", "#71717a"],
                labels={
                    "avg_early_core": "Điểm TB Cơ sở ngành (hệ 10)",
                    "avg_english": "Điểm TB Ngoại ngữ (hệ 10)",
                    "cluster_name": "Nhóm hồ sơ",
                },
            )
            fig_sc.update_traces(marker=dict(size=6, line=dict(width=0)))
            _apply_propr_plotly_layout(fig_sc)
            st.plotly_chart(fig_sc, use_container_width=True)

        with col_prof:
            st.markdown('<div class="propr-card-title">Đặc trưng trung bình của từng cụm</div>', unsafe_allow_html=True)
            prof_pdf = km_res["profile_pdf"][
                [
                    "cluster_name",
                    "student_count",
                    "share_pct",
                    "mean_gpa_4",
                    "mean_core",
                    "mean_english",
                    "mean_std",
                    "mean_fail_pct",
                ]
            ].rename(
                columns={
                    "cluster_name": "Tên cụm hồ sơ",
                    "student_count": "Số SV",
                    "share_pct": "Tỷ trọng (%)",
                    "mean_gpa_4": "GPA4 TB",
                    "mean_core": "TB Cơ sở",
                    "mean_english": "TB Ngoại ngữ",
                    "mean_std": "Độ lệch chuẩn",
                    "mean_fail_pct": "Tỷ lệ trượt (%)",
                }
            )
            st.dataframe(prof_pdf, use_container_width=True, hide_index=True)


def main() -> None:
    """Main Streamlit entry point."""
    inject_darkveil_background()
    inject_propr_theme()

    st.markdown(
        """
        <div class="propr-hero">
            <div class="propr-pill">
                <span class="propr-pill-dot"></span>
                Thang Long University · PySpark Analytics Engine
            </div>
            <h1 class="propr-hero-title">Quản lý Sinh viên & Phân tích Học tập</h1>
            <p class="propr-hero-subtitle">
                Hệ thống quản trị hồ sơ tín chỉ 8 Khoa (K31 – K39, mã sinh viên Axxxxx) xử lý phân tán
                trên Apache Spark DataFrame, lưu trữ Parquet và quy đổi xếp loại học lực theo Quy chế ĐH Thăng Long 2026.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    spark = get_spark_session()

    if not STUDENTS_PARQUET.exists() and not GRADES_PARQUET.exists():
        init_sample_data(start_cohort=31, end_cohort=39)

    render_sidebar(spark)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Quản lý Sinh viên",
            "Quản lý Điểm học phần",
            "Phân tích kết quả (Spark Analytics)",
            "Dự đoán & Phân cụm (Spark MLlib)",
        ]
    )

    with tab1:
        render_students_tab(spark)
    with tab2:
        render_grades_tab(spark)
    with tab3:
        render_analytics_tab(spark)
    with tab4:
        render_ml_tab(spark)


if __name__ == "__main__":
    main()
