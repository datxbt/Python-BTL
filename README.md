# 🎓 Student Spark App — Quản lý Sinh viên & Phân tích Kết quả Học tập

Ứng dụng demo **Apache Spark (PySpark) + Streamlit + Parquet** chạy cục bộ (`local[*]`) trên Windows.

## Cấu trúc thư mục

```text
student-spark-app/
├── data/
│   ├── students.parquet     # Dữ liệu sinh viên
│   └── grades.parquet       # Dữ liệu điểm môn học
├── src/
│   ├── spark_session.py     # Khởi tạo & cấu hình SparkSession (cache cho Streamlit)
│   ├── crud_service.py      # Các hàm Thêm/Sửa/Xóa/Tìm kiếm trên Spark DataFrame
│   └── analytics_service.py # Các hàm tính GPA, xếp loại, thống kê tỷ lệ qua môn theo khoa
├── app.py                   # Giao diện Streamlit 3 Tab
├── init_sample_data.py      # Script tạo dữ liệu mẫu ban đầu
└── requirements.txt         # Thư viện Python cần thiết
```

## Hướng dẫn cài đặt & chạy trên Windows

### 1. Yêu cầu môi trường
- **Python 3.10+**
- **Java JDK 17** (hoặc JDK 21). `src/spark_session.py` tự động ưu tiên `C:\Program Files\Java\jdk-17` nếu `JAVA_HOME` chưa được đặt.

### 2. Cài đặt thư viện
```powershell
pip install -r requirements.txt
```

### 3. Khởi tạo dữ liệu mẫu
```powershell
python init_sample_data.py
```

### 4. Chạy ứng dụng Streamlit
```powershell
streamlit run app.py
```
Mở trình duyệt tại địa chỉ `http://localhost:8501`.
