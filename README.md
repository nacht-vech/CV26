# Hệ thống Đánh giá Mức độ Tập trung của Sinh viên trong Lớp học

<!-- === [SECTION 12.1]: GIỚI THIỆU TỔNG QUAN === -->
## 1. Giới thiệu tổng quan

Hệ thống xây dựng bằng **Python (OpenCV, NumPy, FastAPI)** nhằm tự động nhận diện khuôn mặt sinh viên, ước lượng tư thế đầu 3D (Yaw, Pitch, Roll), phân tích độ mở mắt và chấm điểm mức độ tập trung theo 4 trạng thái trong lớp học.

<!-- === [SECTION 12.2]: CẤU TRÚC THƯ MỤC DỰ ÁN === -->
## 2. Cấu trúc thư mục

```text
DAMH/
├── config.py                         # Cấu hình trung tâm (ngưỡng góc, lưới LBP 8x8, trọng số điểm)
├── modules/
│   ├── __init__.py                   # Xuất 5 module cốt lõi
│   ├── preprocessor.py               # Grayscale, Gaussian Blur 5x5, CLAHE, Sobel, PSNR
│   ├── face_detector.py              # Haar Cascade frontal + profile, Otsu eye_open_score, 6 điểm mốc 2D
│   ├── face_recognizer.py            # LBP lưới 8x8 vector hóa, Chi-squared, cv2.ml.SVM, cv2.ml.KNearest
│   ├── head_pose.py                  # Mô hình Pinhole Camera + cv2.solvePnP -> Yaw, Pitch, Roll, Gaze 2D
│   └── concentration_evaluator.py    # Điểm 0-100%, cửa sổ trượt 5 khung hình, Rule-based & RBF-SVM (4 lớp)
├── pipeline.py                       # Liên kết 5 module, vẽ Bounding Box đổi màu + mũi tên hướng nhìn, xuất CSV
├── app.py                            # FastAPI Web Backend với 6 API endpoint
├── templates/
│   └── index.html                    # Web Dashboard tiếng Việt (Đăng ký SV, Phân tích ảnh, Bảng chi tiết)
├── evaluate_and_test.py              # Kiểm thử tự động PSNR/CLAHE, MAE/RMSE, F1/ROC-AUC, CM 4x4, FPS, TestClient
├── requirements.txt                  # Danh sách thư viện phụ thuộc
└── README.md                         # Tài liệu hướng dẫn sử dụng và bảo vệ đồ án
```

<!-- === [SECTION 12.3]: QUY TRÌNH THUẬT TOÁN 5 MODULE === -->
## 3. Quy trình thuật toán 5 module

1. **Tiền xử lý ảnh (`modules/preprocessor.py`)**:
   - Chuyển ảnh mức xám (`Grayscale`) $\rightarrow$ Khử nhiễu `Gaussian Blur 5x5` $\rightarrow$ Cân bằng tương phản cục bộ `CLAHE` (`clipLimit=2.0`, lưới `8x8`) $\rightarrow$ Phát hiện biên `Sobel`.
2. **Phát hiện khuôn mặt & phân đoạn mắt (`modules/face_detector.py`)**:
   - Kết hợp Haar Cascade chính diện (`frontalface_default`) và nghiêng trái/phải (`profileface` + ảnh lật ngang), hợp nhất bằng Non-Maximum Suppression (NMS).
   - Phân đoạn mắt bằng `Otsu Thresholding` tính `eye_open_score` $\in [0, 1]$ và ước lượng 6 điểm mốc khuôn mặt 2D.
3. **Nhận diện khuôn mặt (`modules/face_recognizer.py`)**:
   - Trích xuất Uniform LBP lưới `8x8` (64 ô $\times$ 59 bin = 3.776 chiều) hoàn toàn vector hóa bằng NumPy.
   - Hỗ trợ đồng thời 3 phương pháp so khớp/phân lớp: **Chi-squared**, **`cv2.ml.SVM`** (Linear + One-vs-Rest) và **`cv2.ml.KNearest`**.
4. **Ước lượng tư thế đầu (`modules/head_pose.py`)**:
   - Thiết lập ma trận nội tại `Pinhole Camera` và giải `cv2.solvePnP` trên 6 cặp điểm 3D–2D để suy ra 3 góc Euler (`Yaw`, `Pitch`, `Roll`) cùng vector hướng nhìn 2D.
5. **Đánh giá mức độ tập trung (`modules/concentration_evaluator.py`)**:
   - Chấm điểm `0–100%` theo trọng số `Yaw (40%)`, `Pitch (30%)`, `Roll (10%)`, `Eye (20%)`.
   - Làm mượt theo thời gian bằng cửa sổ trượt `5 khung hình`.
   - Phân lớp 4 trạng thái bằng **Rule-based** và **RBF-SVM (`cv2.ml.SVM`)**:
     - Lớp `0`: **Gục đầu/Buồn ngủ** (Đỏ)
     - Lớp `1`: **Mất tập trung** (Cam)
     - Lớp `2`: **Tập trung** (Xanh dương)
     - Lớp `3`: **Tập trung cao** (Xanh lá)

<!-- === [SECTION 12.4]: HƯỚNG DẪN CÀI ĐẶT VÀ CHẠY HỆ THỐNG === -->
## 4. Hướng dẫn cài đặt và vận hành

### Tạo môi trường ảo và cài đặt thư viện
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Chạy bộ kiểm thử và đánh giá tự động
```powershell
python evaluate_and_test.py
```

### Khởi chạy Web Dashboard (FastAPI + Uvicorn)
```powershell
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```
Sau đó mở trình duyệt tại địa chỉ: `http://127.0.0.1:8000`

<!-- === [SECTION 12.5]: DANH SÁCH API FASTAPI === -->
## 5. Danh sách API Backend

| Phương thức | Đường dẫn | Mô tả chức năng |
| :--- | :--- | :--- |
| `GET` | `/` | Giao diện Web Dashboard tiếng Việt |
| `GET` | `/api/health` | Kiểm tra tình trạng hoạt động và phiên bản thư viện |
| `POST` | `/api/enroll` | Đăng ký sinh viên (`student_id`, `student_name`, `file`) |
| `POST` | `/api/analyze` | Phân tích ảnh lớp học (`file`, `recognition_method`, `classifier_mode`) |
| `GET` | `/api/stats` | Lấy thống kê phiên làm việc và danh sách SV đã đăng ký |
| `POST` | `/api/reset` | Đặt lại thống kê phiên (`?clear_enrolled=true/false`) |

<!-- === [SECTION 12.6]: GHI CHÚ BẢO VỆ ĐỒ ÁN === -->
## 6. Tra cứu nhanh khi bảo vệ đồ án

Mọi file mã nguồn đều được đánh dấu tiêu đề từng khối theo chuẩn `# === [SECTION X.Y]: TÊN PHẦN ===` bằng tiếng Việt:
- `SECTION 1.x`: Cấu hình tham số trong `config.py`
- `SECTION 2.x`: Tiền xử lý ảnh trong `modules/preprocessor.py`
- `SECTION 3.x`: Phát hiện khuôn mặt & Otsu mắt trong `modules/face_detector.py`
- `SECTION 4.x`: LBP 8x8 + SVM / KNN / Chi-squared trong `modules/face_recognizer.py`
- `SECTION 5.x`: Pinhole Camera + solvePnP trong `modules/head_pose.py`
- `SECTION 6.x`: Điểm tập trung, cửa sổ trượt 5 khung & Rule/RBF-SVM trong `modules/concentration_evaluator.py`
- `SECTION 7.x`: Pipeline tổng hợp, vẽ trực quan & CSV trong `pipeline.py`
- `SECTION 8.x`: FastAPI Backend trong `app.py`
- `SECTION 9.x`: Giao diện Web Dashboard trong `templates/index.html`
- `SECTION 10.x`: Kiểm thử & đánh giá định lượng trong `evaluate_and_test.py`
