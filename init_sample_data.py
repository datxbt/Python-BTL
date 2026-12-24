"""Generate synthetic Parquet datasets matching verified Thang Long University (TLU) conventions."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.crud_service import GRADES_ARROW_SCHEMA, STUDENTS_ARROW_SCHEMA
from src.spark_session import GRADES_PARQUET, STUDENTS_PARQUET

LAST_NAMES = [
    "Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Huỳnh", "Phan",
    "Vũ", "Võ", "Đặng", "Bùi", "Đỗ", "Hồ", "Ngô", "Dương", "Lý",
]
MIDDLE_NAMES = [
    "Văn", "Thị", "Minh", "Hoàng", "Quốc", "Thanh", "Ngọc",
    "Đức", "Thu", "Hải", "Anh", "Gia", "Khánh", "Xuân", "Thảo",
]
FIRST_NAMES = [
    "An", "Bình", "Cường", "Dũng", "Đức", "Hà", "Hải", "Hùng",
    "Huy", "Khang", "Khôi", "Lan", "Linh", "Long", "Mai", "Nam",
    "Nga", "Ngọc", "Phong", "Phúc", "Quân", "Quỳnh", "Sơn", "Tâm",
    "Thảo", "Trang", "Trường", "Tuấn", "Vy", "Yến",
]

MAX_COHORT = 39  # K39 là khóa mới nhất (2026-2027)

# Dải Mã sinh viên thực tế đối chiếu từ thông báo/danh sách công khai trên thanglong.edu.vn
# Mỗi khóa từ K31 đến K39 khớp đúng đầu số thực tế (K35: A440xx..A468xx, K36: A469xx..A495xx, ..., K39: A55170..A58169)
TLU_COHORT_RANGES: dict[int, tuple[int, int]] = {
    31: (32_001, 34_900),   # 2,900 SV (thực tế ghi nhận A322xx–A325xx+)
    32: (34_901, 37_800),   # 2,900 SV
    33: (37_801, 40_800),   # 3,000 SV (thực tế ghi nhận A354xx–A406xx)
    34: (40_801, 44_000),   # 3,200 SV (thực tế ghi nhận A415xx–A430xx+)
    35: (44_001, 46_900),   # 2,900 SV (thực tế ghi nhận A44081–A46896)
    36: (46_901, 49_580),   # 2,680 SV (thực tế ghi nhận A46908–A49566)
    37: (49_581, 52_200),   # 2,620 SV (thực tế ghi nhận A49584–A52196)
    38: (52_201, 55_169),   # 2,969 SV (thực tế ghi nhận A52202–A55152)
    39: (55_170, 58_169),   # 3,000 SV (thực tế ghi nhận A55170–A57799+, biên nhận 01–3000)
}

# Khối GDĐC chuẩn cũ (2 chữ + 3 số, áp dụng cho K31-K38) — 12 học phần = 28 tín chỉ
GEN_ED_LEGACY: list[tuple[str, int]] = [
    ("PL101 - Triết học Mác - Lênin", 3),
    ("PL102 - Kinh tế chính trị Mác - Lênin", 2),
    ("PL103 - Chủ nghĩa xã hội khoa học", 2),
    ("PL104 - Lịch sử Đảng Cộng sản Việt Nam", 2),
    ("PL105 - Tư tưởng Hồ Chí Minh", 2),
    ("LW100 - Pháp luật đại cương", 2),
    ("GE101 - Tiếng Anh tổng quát 1", 3),
    ("GE102 - Tiếng Anh tổng quát 2", 3),
    ("GE103 - Tiếng Anh tổng quát 3", 3),
    ("CS100 - Tin học đại cương", 2),
    ("SK101 - Kỹ năng mềm và giao tiếp", 2),
    ("SK102 - Phương pháp nghiên cứu khoa học", 2),
]

# Khối GDĐC chuẩn mới 2025-2026 (3 chữ + 4 số, áp dụng cho K39) — 12 học phần = 28 tín chỉ
GEN_ED_NEW_2025: list[tuple[str, int]] = [
    ("PLE1101 - Triết học Mác - Lênin", 3),
    ("PLE1102 - Kinh tế chính trị Mác - Lênin", 2),
    ("PLE1103 - Chủ nghĩa xã hội khoa học", 2),
    ("PLE1104 - Lịch sử Đảng Cộng sản Việt Nam", 2),
    ("PLE1105 - Tư tưởng Hồ Chí Minh", 2),
    ("LAW1100 - Pháp luật đại cương", 2),
    ("ENG1101 - Tiếng Anh tổng quát 1", 3),
    ("ENG1102 - Tiếng Anh tổng quát 2", 3),
    ("ENG1214 - Tiếng Anh học thuật", 3),
    ("FIT1100 - Tin học đại cương", 2),
    ("SKL1101 - Kỹ năng mềm và giao tiếp", 2),
    ("SKL1102 - Phương pháp nghiên cứu khoa học", 2),
]


def _build_40_subjects(
    prefix_legacy: str,
    prefix_new: str,
    core_titles: list[str],
    elective_label: str,
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """
    Build 40 progressive faculty-specific subjects summing to exactly 102 credits
    in both legacy (2 letters + 3 digits) and 2025/K39 (3 letters + 4 digits) formats.
    Combined with 12 General Ed courses (28 TC) => 52 subjects = 130 credits (avg 2.5 TC/môn).
    """
    titles = list(core_titles)
    idx = 1
    while len(titles) < 40:
        titles.append(f"Chuyên đề {elective_label} {idx}")
        idx += 1
    titles = titles[:40]

    legacy_list: list[tuple[str, int]] = []
    new_list: list[tuple[str, int]] = []

    credits_arr = [3 if (i % 9 < 5) else 2 for i in range(40)]
    # Điều chỉnh chính xác tổng = 102 tín chỉ (22 môn 3 TC + 18 môn 2 TC)
    diff = 102 - sum(credits_arr)
    for k in range(len(credits_arr) - 1, -1, -1):
        if diff == 0:
            break
        if diff > 0 and credits_arr[k] == 2:
            credits_arr[k] = 3
            diff -= 1
        elif diff < 0 and credits_arr[k] == 3:
            credits_arr[k] = 2
            diff += 1

    for i, (title, cr) in enumerate(zip(titles, credits_arr)):
        year_digit = (i // 10) + 1
        seq = (i % 10) * 5 + 1
        code_legacy = f"{prefix_legacy}{year_digit}{seq:02d}"
        code_new = f"{prefix_new}1{year_digit}{seq:02d}"
        legacy_list.append((f"{code_legacy} - {title}", cr))
        new_list.append((f"{code_new} - {title}", cr))

    return GEN_ED_LEGACY + legacy_list, GEN_ED_NEW_2025 + new_list


def _make_faculty_entry(
    weight: float,
    class_prefixes: list[str],
    score_mean: float,
    score_std: float,
    prefix_legacy: str,
    prefix_new: str,
    titles: list[str],
    elective_label: str,
) -> dict:
    subj_legacy, subj_new = _build_40_subjects(prefix_legacy, prefix_new, titles, elective_label)
    return {
        "weight": weight,
        "class_prefixes": class_prefixes,
        "score_mean": score_mean,
        "score_std": score_std,
        "subjects_legacy": subj_legacy,
        "subjects_new": subj_new,
    }


# 8 Khoa / Bộ môn chính thức của ĐH Thăng Long kèm đúng tiền tố lớp 2 chữ cái thực tế
TLU_FACULTY_CONFIG = {
    "Khoa Công nghệ thông tin": _make_faculty_entry(
        weight=0.22,
        class_prefixes=["TI", "TC", "TA", "TT"],  # TI=CNTT, TC/TA/TT=KHMT, AI, HTTT
        score_mean=7.0,
        score_std=1.65,
        prefix_legacy="CS",
        prefix_new="FIT",
        titles=[
            "Giải tích 1", "Đại số tuyến tính", "Xác suất thống kê", "Toán rời rạc",
            "Lập trình cơ sở", "Kỹ thuật lập trình", "Kiến trúc máy tính", "Hệ điều hành",
            "Lập trình hướng đối tượng", "Cấu trúc dữ liệu và giải thuật", "Cơ sở dữ liệu",
            "Hệ quản trị cơ sở dữ liệu", "Mạng máy tính", "An toàn thông tin",
            "Phân tích thiết kế hệ thống", "Công nghệ phần mềm", "Công nghệ Web",
            "Phát triển ứng dụng di động", "Lập trình Python ứng dụng", "Lập trình Java nâng cao",
            "Trí tuệ nhân tạo", "Học máy cơ bản", "Học sâu (Deep Learning)", "Xử lý ngôn ngữ tự nhiên",
            "Thị giác máy tính", "Khai phá dữ liệu", "Xử lý dữ liệu lớn (Big Data)",
            "Điện toán đám mây", "Kiểm thử phần mềm", "Quản trị dự án CNTT",
            "Hệ thống phân tán", "DevOps và CI/CD", "Thiết kế giao diện người dùng",
            "Kho dữ liệu và BI", "Blockchain cơ bản", "Internet vạn vật (IoT)",
            "Đạo đức nghề nghiệp CNTT", "Thực tập cơ sở", "Thực tập tốt nghiệp", "Khóa luận tốt nghiệp",
        ],
        elective_label="CNTT",
    ),
    "Khoa Kinh tế - Quản lý": _make_faculty_entry(
        weight=0.28,
        class_prefixes=["QA", "QB", "QC", "QE", "QF", "QI", "QL", "QN"],
        score_mean=7.3,
        score_std=1.5,
        prefix_legacy="EC",
        prefix_new="ECO",
        titles=[
            "Toán cao cấp cho kinh tế", "Xác suất thống kê kinh tế", "Kinh tế vi mô", "Kinh tế vĩ mô",
            "Nguyên lý kế toán", "Quản trị học", "Marketing căn bản", "Tài chính tiền tệ",
            "Luật kinh doanh", "Kinh tế lượng", "Kinh tế quốc tế", "Thống kê doanh nghiệp",
            "Tài chính doanh nghiệp", "Kế toán tài chính 1", "Kế toán tài chính 2", "Kế toán quản trị",
            "Kiểm toán căn bản", "Thuế và kế toán thuế", "Quản trị nhân lực", "Quản trị chiến lược",
            "Quản trị vận hành", "Quản trị bán hàng", "Nghiên cứu Marketing", "Marketing số (Digital Marketing)",
            "Hành vi người tiêu dùng", "Quản trị thương hiệu", "Thương mại điện tử", "Thanh toán quốc tế",
            "Logistics căn bản", "Quản trị chuỗi cung ứng", "Thị trường chứng khoán", "Ngân hàng thương mại",
            "Phân tích dữ liệu kinh doanh", "Khởi nghiệp kinh doanh", "Đàm phán kinh doanh",
            "Quản trị rủi ro tài chính", "Đạo đức kinh doanh", "Thực tập nghề nghiệp",
            "Thực tập tốt nghiệp", "Khóa luận tốt nghiệp",
        ],
        elective_label="Kinh tế - Quản lý",
    ),
    "Khoa Truyền thông đa phương tiện": _make_faculty_entry(
        weight=0.12,
        class_prefixes=["XC", "XD"],  # XC=Truyền thông ĐPT, XD=Thiết kế đồ họa
        score_mean=7.5,
        score_std=1.4,
        prefix_legacy="MC",
        prefix_new="MMC",
        titles=[
            "Nhập môn truyền thông", "Lịch sử nghệ thuật", "Mỹ học đại cương", "Nhiếp ảnh cơ bản",
            "Nguyên lý thiết kế đồ họa", "Typography và bố cục", "Vẽ phác thảo ý tưởng", "Kỹ thuật quay phim",
            "Biên tập âm thanh số", "Dựng phim và hậu kỳ", "Viết kịch bản truyền thông", "Báo chí đa phương tiện",
            "Thiết kế nhận diện thương hiệu", "Thiết kế ấn phẩm in ấn", "Thiết kế đồ họa 2D",
            "Thiết kế đồ họa 3D cơ bản", "Đồ họa chuyển động (Motion Graphics)", "Thiết kế UI/UX",
            "Thiết kế Web đa phương tiện", "Quan hệ công chúng (PR)", "Tổ chức sự kiện truyền thông",
            "Quảng cáo sáng tạo", "Truyền thông số và mạng xã hội", "Xây dựng nội dung số (Content)",
            "Quản trị khủng hoảng truyền thông", "Kỹ năng dẫn chương trình", "Sản xuất Podcast",
            "Sản xuất phim tài liệu ngắn", "Phân tích dữ liệu truyền thông", "Pháp luật và đạo đức truyền thông",
            "Tâm lý tiếp nhận truyền thông", "Kỹ thuật ánh sáng phim trường", "Kỹ xảo hình ảnh (VFX)",
            "Kể chuyện bằng hình ảnh", "Quản trị dự án truyền thông", "Chiến lược truyền thông tích hợp",
            "Portfolio sáng tạo", "Thực tập cơ sở", "Thực tập tốt nghiệp", "Đồ án tốt nghiệp",
        ],
        elective_label="Truyền thông",
    ),
    "Khoa Ngoại ngữ": _make_faculty_entry(
        weight=0.14,
        class_prefixes=["NE", "NJ", "NK", "NZ"],  # NE=Anh, NJ=Nhật, NK=Hàn, NZ=Trung
        score_mean=7.6,
        score_std=1.35,
        prefix_legacy="EN",
        prefix_new="ENG",
        titles=[
            "Nghe nói 1", "Đọc viết 1", "Ngữ âm học thực hành", "Ngữ pháp thực hành 1",
            "Nghe nói 2", "Đọc viết 2", "Ngữ pháp nâng cao", "Từ vựng học",
            "Nghe nói 3", "Đọc hiểu học thuật 1", "Viết học thuật 1", "Dẫn luận ngôn ngữ học",
            "Nghe nói 4", "Đọc hiểu học thuật 2", "Viết học thuật 2", "Ngữ nghĩa học",
            "Ngữ dụng học", "Phân tích diễn ngôn", "Văn hóa các nước nói tiếng Anh", "Văn học Anh - Mỹ",
            "Giao tiếp liên văn hóa", "Ngôn ngữ học đối chiếu", "Lý thuyết dịch", "Biên dịch 1",
            "Biên dịch 2", "Phiên dịch 1", "Phiên dịch 2", "Biên dịch kinh tế - thương mại",
            "Phiên dịch hội nghị", "Ngoại ngữ thương mại", "Ngoại ngữ du lịch - khách sạn",
            "Kỹ năng thuyết trình bằng ngoại ngữ", "Phương pháp giảng dạy ngoại ngữ", "Kiểm tra đánh giá ngôn ngữ",
            "Ứng dụng CNTT trong dịch thuật", "Ngoại ngữ 2 cơ bản", "Ngoại ngữ 2 nâng cao",
            "Thực tập chuyên ngành", "Thực tập tốt nghiệp", "Khóa luận tốt nghiệp",
        ],
        elective_label="Ngoại ngữ",
    ),
    "Khoa Du lịch": _make_faculty_entry(
        weight=0.08,
        class_prefixes=["QD", "QR", "QT"],
        score_mean=7.4,
        score_std=1.45,
        prefix_legacy="TR",
        prefix_new="TOU",
        titles=[
            "Tổng quan du lịch", "Địa lý du lịch Việt Nam", "Địa lý du lịch thế giới", "Cơ sở văn hóa Việt Nam",
            "Lịch sử văn minh thế giới", "Tâm lý khách du lịch", "Giao tiếp trong du lịch", "Kinh tế du lịch",
            "Nghiệp vụ lễ tân khách sạn", "Nghiệp vụ buồng phòng", "Nghiệp vụ nhà hàng", "Nghiệp vụ pha chế đồ uống",
            "Quản trị lưu trú", "Quản trị ẩm thực (F&B)", "Vệ sinh an toàn thực phẩm", "Thiết kế và điều hành tour",
            "Nghiệp vụ hướng dẫn du lịch", "Tuyến điểm du lịch Việt Nam", "Du lịch sinh thái và bền vững",
            "Du lịch văn hóa di sản", "Du lịch MICE", "Quản trị lữ hành", "Marketing du lịch - khách sạn",
            "Quản trị chất lượng dịch vụ", "Quản trị doanh thu khách sạn", "Quản trị sự kiện",
            "Ứng dụng công nghệ trong du lịch", "Hệ thống đặt giữ chỗ (GDS/PMS)", "Luật du lịch",
            "Quản trị nhân lực khách sạn", "Kế toán du lịch - khách sạn", "Tiếng Anh chuyên ngành du lịch 1",
            "Tiếng Anh chuyên ngành du lịch 2", "Quản trị rủi ro trong du lịch", "Khởi nghiệp du lịch",
            "Thực địa tuyến Bắc", "Thực địa tuyến Trung - Nam", "Thực tập nghiệp vụ",
            "Thực tập tốt nghiệp", "Khóa luận tốt nghiệp",
        ],
        elective_label="Du lịch - Khách sạn",
    ),
    "Khoa Khoa học xã hội và nhân văn": _make_faculty_entry(
        weight=0.07,
        class_prefixes=["XL", "XV"],  # XL=Luật kinh tế, XV=Việt Nam học
        score_mean=7.3,
        score_std=1.4,
        prefix_legacy="LW",
        prefix_new="LAW",
        titles=[
            "Lý luận nhà nước và pháp luật", "Luật Hiến pháp", "Luật Hành chính", "Luật Dân sự 1",
            "Luật Dân sự 2", "Luật Hình sự 1", "Luật Hình sự 2", "Luật Thương mại 1",
            "Luật Thương mại 2", "Luật Doanh nghiệp", "Luật Đầu tư", "Luật Lao động",
            "Luật Đất đai", "Luật Tài chính - Ngân hàng", "Luật Thuế", "Luật Cạnh tranh",
            "Luật Sở hữu trí tuệ", "Luật Môi trường", "Luật Hôn nhân và gia đình", "Tố tụng dân sự",
            "Tố tụng hình sự", "Tố tụng hành chính", "Công pháp quốc tế", "Tư pháp quốc tế",
            "Luật Thương mại quốc tế", "Kỹ năng soạn thảo hợp đồng", "Kỹ năng tư vấn pháp luật",
            "Giải quyết tranh chấp bằng trọng tài", "Xã hội học đại cương", "Tâm lý học đại cương",
            "Nhân học đại cương", "Cơ sở văn hóa Việt Nam", "Công tác xã hội đại cương", "An sinh xã hội",
            "Chính sách công", "Đạo đức nghề luật", "Pháp chế doanh nghiệp",
            "Thực tập cơ sở", "Thực tập tốt nghiệp", "Khóa luận tốt nghiệp",
        ],
        elective_label="KHXH & Luật",
    ),
    "Khoa Khoa học sức khỏe": _make_faculty_entry(
        weight=0.06,
        class_prefixes=["SN"],  # SN=Điều dưỡng
        score_mean=6.8,
        score_std=1.6,
        prefix_legacy="NU",
        prefix_new="NUR",
        titles=[
            "Giải phẫu người", "Sinh lý học", "Hóa sinh y học", "Sinh học và di truyền",
            "Vi sinh - Ký sinh trùng", "Miễn dịch - Sinh lý bệnh", "Dược lý học", "Dinh dưỡng cơ bản",
            "Kiểm soát nhiễm khuẩn", "Tâm lý y học và đạo đức điều dưỡng", "Giáo dục sức khỏe", "Điều dưỡng cơ bản 1",
            "Điều dưỡng cơ bản 2", "Kỹ thuật điều dưỡng lâm sàng", "Chăm sóc sức khỏe người lớn Nội khoa 1",
            "Chăm sóc sức khỏe người lớn Nội khoa 2", "Chăm sóc sức khỏe người lớn Ngoại khoa 1",
            "Chăm sóc sức khỏe người lớn Ngoại khoa 2", "Chăm sóc sức khỏe trẻ em", "Chăm sóc sức khỏe phụ nữ và sản phụ",
            "Chăm sóc người bệnh cấp cứu", "Chăm sóc người bệnh hồi sức tích cực", "Chăm sóc người cao tuổi",
            "Chăm sóc sức khỏe tâm thần", "Chăm sóc người bệnh truyền nhiễm", "Phục hồi chức năng",
            "Y học cổ truyền trong điều dưỡng", "Điều dưỡng cộng đồng", "Quản lý điều dưỡng",
            "Dinh dưỡng lâm sàng", "An toàn thực phẩm và dinh dưỡng", "Dịch tễ học",
            "Thống kê y sinh học", "Tiếng Anh chuyên ngành y khoa", "Thực hành tiền lâm sàng 1",
            "Thực hành tiền lâm sàng 2", "Thực tập lâm sàng bệnh viện 1", "Thực tập lâm sàng bệnh viện 2",
            "Thực tập tốt nghiệp", "Khóa luận tốt nghiệp",
        ],
        elective_label="Điều dưỡng",
    ),
    "Khoa Âm nhạc ứng dụng": _make_faculty_entry(
        weight=0.03,
        class_prefixes=["AN"],  # AN=Thanh nhạc / Âm nhạc
        score_mean=7.8,
        score_std=1.25,
        prefix_legacy="MU",
        prefix_new="MUS",
        titles=[
            "Lý thuyết âm nhạc cơ bản", "Ký xướng âm 1", "Ký xướng âm 2", "Ký xướng âm 3",
            "Thanh nhạc cơ bản 1", "Thanh nhạc cơ bản 2", "Thanh nhạc cơ bản 3", "Thanh nhạc cơ bản 4",
            "Piano phổ thông 1", "Piano phổ thông 2", "Piano đệm hát 1", "Piano đệm hát 2",
            "Hòa âm cổ điển", "Hòa âm nhạc nhẹ", "Phân tích tác phẩm âm nhạc", "Lịch sử âm nhạc Việt Nam",
            "Lịch sử âm nhạc thế giới", "Âm nhạc dân gian Việt Nam", "Hợp xướng 1", "Hợp xướng 2",
            "Thanh nhạc chuyên ngành 1", "Thanh nhạc chuyên ngành 2", "Thanh nhạc chuyên ngành 3",
            "Thanh nhạc chuyên ngành 4", "Kỹ thuật biểu diễn sân khấu 1", "Kỹ thuật biểu diễn sân khấu 2",
            "Hình thể và giải phóng hình thể", "Kỹ thuật thu âm phòng thu", "Hòa âm phối khí bằng máy tính",
            "Xử lý âm thanh số (Mixing)", "Sáng tác ca khúc cơ bản", "Chỉ huy hợp xướng cơ bản",
            "Nghệ thuật hát nhạc kịch", "Nghệ thuật hát nhạc Jazz - Pop", "Quản trị dự án âm nhạc",
            "Tổ chức biểu diễn nghệ thuật", "Phương pháp sư phạm thanh nhạc", "Thực tập biểu diễn",
            "Thực tập tốt nghiệp", "Biểu diễn tốt nghiệp",
        ],
        elective_label="Âm nhạc ứng dụng",
    ),
}


def _subject_range_for_cohort(cohort: int, max_cohort: int = MAX_COHORT) -> tuple[int, int]:
    """Variable number of completed subjects depending on cohort age (K39 newest -> K35+ ~130 TC)."""
    years = max_cohort - cohort
    if years <= 0:
        return (9, 14)   # K39: Năm 1 (gồm GDĐC, Tiếng Anh và 1-2 môn cơ sở ngành)
    if years == 1:
        return (16, 24)  # K38: Năm 2
    if years == 2:
        return (28, 37)  # K37: Năm 3
    if years == 3:
        return (40, 48)  # K36: Năm 4
    return (49, 52)      # K35 trở về trước: hoàn thành ~130 TC


def _format_tlu_class_names(
    prefixes: np.ndarray,
    cohort: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Format administrative class names strictly matching TLU conventions:
      - K36-K39: <2 letters><cohort><2 digits>       (e.g., TI3601, QE3704, NE3901)
      - K35:     <2 letters>35CL<2 digits>           (e.g., QF35CL01, TI35CL02)
      - K31-K34: <2 letters><cohort><e|h><1 digit>   (e.g., QC33h2, QL34e1)
    """
    n = len(prefixes)
    if cohort >= 36:
        nums = rng.integers(1, 9, size=n)
        return np.array([f"{p}{cohort}{num:02d}" for p, num in zip(prefixes, nums)], dtype=object)
    if cohort == 35:
        nums = rng.integers(1, 7, size=n)
        return np.array([f"{p}35CL{num:02d}" for p, num in zip(prefixes, nums)], dtype=object)
    letters = rng.choice(["e", "h"], size=n)
    nums = rng.integers(1, 5, size=n)
    return np.array(
        [f"{p}{cohort}{ch}{num}" for p, ch, num in zip(prefixes, letters, nums)],
        dtype=object,
    )


def _cohort_id_range(cohort: int, per_cohort: int | None) -> tuple[int, int]:
    """Return inclusive (start_id, end_id) for a cohort."""
    if per_cohort is None and cohort in TLU_COHORT_RANGES:
        return TLU_COHORT_RANGES[cohort]
    step = per_cohort or 3_000
    start = 44_001 + (cohort - 35) * step
    return (start, start + step - 1)


def init_sample_data(
    start_cohort: int = 31,
    end_cohort: int = MAX_COHORT,
    students_per_cohort: int | None = None,
    seed: int = 42,
    students_path: Path = STUDENTS_PARQUET,
    grades_path: Path = GRADES_PARQUET,
) -> tuple[int, int, float]:
    """
    Generate TLU-authentic Parquet datasets:
    - Real cohort student ID ranges (K31: A32001..A34900 -> K35: A44001..A46900 -> K39: A55170..A58169),
      or custom `students_per_cohort` (e.g. 6,000) for larger Big Data benchmarks.
    - Exact TLU 2-letter class naming (`TI3601`, `QF35CL01`, `QC33h2`, `NE3901`).
    - Exact TLU course codes: legacy `2 letters + 3 digits` (K31-K38) and new `3 letters + 4 digits` (K39).
    - 130-credit 4-year curriculum (52 subjects, avg 2.5 credits/subject), variable subject counts per cohort.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    students_path = Path(students_path)
    grades_path = Path(grades_path)
    students_path.parent.mkdir(parents=True, exist_ok=True)

    cohorts = list(range(start_cohort, end_cohort + 1))
    faculties_list = list(TLU_FACULTY_CONFIG.keys())
    faculty_weights = [TLU_FACULTY_CONFIG[f]["weight"] for f in faculties_list]

    all_sids, all_names, all_classes, all_faculties = [], [], [], []
    grade_sids_parts, grade_subjs_parts, grade_creds_parts, grade_scores_parts = [], [], [], []

    for cohort in cohorts:
        id_start, id_end = _cohort_id_range(cohort, students_per_cohort)
        n_cohort = id_end - id_start + 1

        c_sids = np.array([f"A{id_start + i}" for i in range(n_cohort)], dtype=object)

        last = rng.choice(LAST_NAMES, size=n_cohort)
        mid = rng.choice(MIDDLE_NAMES, size=n_cohort)
        first = rng.choice(FIRST_NAMES, size=n_cohort)
        c_names = np.array([f"{l} {m} {f}" for l, m, f in zip(last, mid, first)], dtype=object)

        c_faculties = rng.choice(faculties_list, size=n_cohort, p=faculty_weights)
        c_classes = np.empty(n_cohort, dtype=object)

        min_subj, max_subj = _subject_range_for_cohort(cohort, end_cohort)
        c_num_subjects = rng.integers(min_subj, max_subj + 1, size=n_cohort)

        subj_key = "subjects_new" if cohort >= 39 else "subjects_legacy"

        for fac, cfg in TLU_FACULTY_CONFIG.items():
            mask = c_faculties == fac
            n_fac = int(mask.sum())
            if n_fac == 0:
                continue

            chosen_prefixes = rng.choice(cfg["class_prefixes"], size=n_fac)
            c_classes[mask] = _format_tlu_class_names(chosen_prefixes, cohort, rng)

            fac_sids = c_sids[mask]
            fac_counts = c_num_subjects[mask]
            total_fac_grades = int(fac_counts.sum())

            subj_list = cfg[subj_key]
            subj_names_arr = np.array([s[0] for s in subj_list], dtype=object)
            subj_creds_arr = np.array([s[1] for s in subj_list], dtype=np.int32)

            repeated_sids = np.repeat(fac_sids, fac_counts)
            cum = np.cumsum(fac_counts)
            starts = np.repeat(cum - fac_counts, fac_counts)
            subj_idx = np.arange(total_fac_grades) - starts

            # 4 nhóm hồ sơ học tập thực tế để phục vụ cả Analytics và Spark MLlib (Early Warning + K-Means):
            # 0: Ổn định / Học tốt (32%), 1: Giỏi chuyên ngành - Yếu ngoại ngữ (24%),
            # 2: Trung bình / Thất thường (29%), 3: Nguy cơ rớt học lực (15%)
            archetypes = rng.choice([0, 1, 2, 3], size=n_fac, p=[0.32, 0.24, 0.29, 0.15])
            student_ability = np.where(
                archetypes == 0,
                rng.normal(1.25, 0.45, size=n_fac),
                np.where(
                    archetypes == 1,
                    rng.normal(0.85, 0.45, size=n_fac),
                    np.where(
                        archetypes == 2,
                        rng.normal(-0.25, 0.55, size=n_fac),
                        rng.normal(-2.15, 0.55, size=n_fac),
                    ),
                ),
            )
            english_shift = np.where(
                archetypes == 1,
                rng.normal(-2.7, 0.45, size=n_fac),
                np.where(
                    archetypes == 0,
                    rng.normal(0.4, 0.35, size=n_fac),
                    rng.normal(0.0, 0.45, size=n_fac),
                ),
            )
            student_noise_scale = np.where(
                archetypes == 2,
                cfg["score_std"] * 0.95,
                np.where(archetypes == 0, cfg["score_std"] * 0.42, cfg["score_std"] * 0.62),
            )

            repeated_ability = np.repeat(student_ability, fac_counts)
            repeated_eng_shift = np.repeat(english_shift, fac_counts)
            repeated_noise = np.repeat(student_noise_scale, fac_counts)

            # Học phần Tiếng Anh nằm ở chỉ số 6, 7, 8 trong khối GDĐC
            is_english_grade = (subj_idx >= 6) & (subj_idx <= 8)
            raw_scores = (
                cfg["score_mean"]
                + repeated_ability
                + np.where(is_english_grade, repeated_eng_shift, 0.0)
                + rng.normal(0.0, 1.0, size=total_fac_grades) * repeated_noise
            )
            scores = np.round(np.clip(raw_scores, 0.0, 10.0), 1).astype(np.float64)

            grade_sids_parts.append(repeated_sids)
            grade_subjs_parts.append(subj_names_arr[subj_idx])
            grade_creds_parts.append(subj_creds_arr[subj_idx])
            grade_scores_parts.append(scores)

        all_sids.append(c_sids)
        all_names.append(c_names)
        all_classes.append(c_classes)
        all_faculties.append(c_faculties)

    students_table = pa.table(
        {
            "student_id": pa.array(np.concatenate(all_sids), type=pa.string()),
            "full_name": pa.array(np.concatenate(all_names), type=pa.string()),
            "class_name": pa.array(np.concatenate(all_classes), type=pa.string()),
            "faculty": pa.array(np.concatenate(all_faculties), type=pa.string()),
        },
        schema=STUDENTS_ARROW_SCHEMA,
    )
    pq.write_table(students_table, students_path, compression="snappy")

    grades_table = pa.table(
        {
            "student_id": pa.array(np.concatenate(grade_sids_parts), type=pa.string()),
            "subject_name": pa.array(np.concatenate(grade_subjs_parts), type=pa.string()),
            "credits": pa.array(np.concatenate(grade_creds_parts), type=pa.int32()),
            "score": pa.array(np.concatenate(grade_scores_parts), type=pa.float64()),
        },
        schema=GRADES_ARROW_SCHEMA,
    )
    pq.write_table(grades_table, grades_path, compression="snappy")

    elapsed = round(time.perf_counter() - t0, 2)
    return len(students_table), len(grades_table), elapsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sinh dữ liệu sinh viên ĐH Thăng Long chuẩn quy ước thực tế (K31..K39, ~130 TC)."
    )
    parser.add_argument("--start-cohort", type=int, default=31, help="Khóa bắt đầu (mặc định: 31 -> K31)")
    parser.add_argument("--end-cohort", type=int, default=MAX_COHORT, help="Khóa cao nhất (mặc định: 39 -> K39)")
    parser.add_argument(
        "--per-cohort",
        type=int,
        default=None,
        help="Số SV mỗi khóa (bỏ trống = dùng đúng dải số thực tế ĐH Thăng Long; VD: 6000 cho quy mô lớn)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    n_sv, n_gr, elapsed = init_sample_data(
        start_cohort=args.start_cohort,
        end_cohort=args.end_cohort,
        students_per_cohort=args.per_cohort,
        seed=args.seed,
    )
    sv_mb = STUDENTS_PARQUET.stat().st_size / (1024 * 1024)
    gr_mb = GRADES_PARQUET.stat().st_size / (1024 * 1024)
    print(
        f"Đã tạo thành công K{args.start_cohort}..K{args.end_cohort} "
        f"=> {n_sv:,} sinh viên & {n_gr:,} bản ghi điểm trong {elapsed:.2f}s!"
    )
    print(f"- {STUDENTS_PARQUET} ({sv_mb:.2f} MB)")
    print(f"- {GRADES_PARQUET} ({gr_mb:.2f} MB)")


if __name__ == "__main__":
    main()
