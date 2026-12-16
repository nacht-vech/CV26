# Hệ thống Đánh giá Mức độ Tập trung của Sinh viên trong Lớp học

<!-- === [SECTION 12.1]: GIỚI THIỆU TỔNG QUAN === -->
## 1. Giới thiệu tổng quan

Hệ thống xây dựng bằng **Python (OpenCV, MediaPipe, NumPy, FastAPI)** nhằm tự động phát hiện đa khuôn mặt trong lớp học, nhận diện danh tính sinh viên theo thời gian thực hoặc qua ảnh tĩnh, ước lượng tư thế đầu 3D (Yaw, Pitch, Roll), phân tích độ mở mắt và chấm điểm mức độ tập trung theo 4 trạng thái kèm giao diện Web Dashboard & Live Camera.

<!-- === [SECTION 12.2]: CẤU TRÚC THƯ MỤC DỰ ÁN === -->
## 2. Cấu trúc thư mục

```text
DAMH/
├── config.py                                 # Cấu hình trung tâm (ngưỡng góc, lưới LBP 8x8, trọng số điểm)
├── modules/
│   ├── __init__.py                           # Xuất 5 module cốt lõi
│   ├── preprocessor.py                       # Grayscale, Gaussian Blur 5x5, CLAHE, Sobel (tùy chọn), PSNR
│   ├── face_detector.py                      # OpenCV YuNet + MediaPipe Face Landmarker (478 điểm/EAR) + fallback 3 tầng
│   ├── face_recognizer.py                    # LBP lưới 8x8 vector hóa, Chi-squared, cv2.ml.SVM, cv2.ml.KNearest, lưu/nạp .npz
│   ├── head_pose.py                          # Mô hình Pinhole Camera + cv2.solvePnP -> Yaw, Pitch, Roll, Gaze 2D
│   └── concentration_evaluator.py            # Điểm 0-100%, cửa sổ trượt 5 khung hình, Rule-based & RBF-SVM (4 lớp)
├── data/
│   ├── logs/
│   │   └── concentration_log.csv             # Nhật ký đánh giá tập trung xuất tự động (UTF-8 BOM)
│   └── models/
│       ├── face_detection_yunet_2023mar.onnx # Mô hình OpenCV YuNet phát hiện đa khuôn mặt
│       ├── face_landmarker.task              # Mô hình MediaPipe Face Landmarker (478 điểm mốc)
│       └── enrolled_db.npz                   # Cơ sở dữ liệu sinh viên đã đăng ký (vector LBP + nhãn)
├── pipeline.py                               # Pipeline 5 module, Live Cam tracking cache IoU, vẽ trực quan & xuất CSV
├── app.py                                    # FastAPI Web Backend với 13 API endpoint & LiveCameraManager
├── templates/
│   └── index.html                            # Web Dashboard tiếng Việt (Live Camera, Ảnh tĩnh, Đăng ký SV, Bảng chi tiết)
├── evaluate_and_test.py                      # Kiểm thử tự động PSNR/CLAHE, MAE/RMSE, F1/ROC-AUC, CM 4x4, FPS, TestClient
├── requirements.txt                          # Danh sách thư viện phụ thuộc (opencv-contrib-python<5, mediapipe, FastAPI...)
└── README.md                                 # Tài liệu hướng dẫn sử dụng và bảo vệ đồ án
```

<!-- === [SECTION 12.3]: QUY TRÌNH THUẬT TOÁN 5 MODULE & PIPELINE === -->
## 3. Quy trình thuật toán 5 module & tối ưu Live Camera

1. **Tiền xử lý ảnh (`modules/preprocessor.py`)**:
   - Chuyển ảnh mức xám (`Grayscale`) $\rightarrow$ Khử nhiễu `Gaussian Blur 5x5` $\rightarrow$ Cân bằng tương phản cục bộ `CLAHE` (`clipLimit=2.0`, lưới `8x8`) $\rightarrow$ Phát hiện biên `Sobel` (có tùy chọn `compute_sobel=False` để tăng FPS khi chạy Live Camera).
2. **Phát hiện khuôn mặt & trích xuất điểm mốc (`modules/face_detector.py`)**:
   - **Tầng chính (YuNet + MediaPipe)**: Sử dụng OpenCV YuNet (`cv2.FaceDetectorYN` với `face_detection_yunet_2023mar.onnx`) để phát hiện chính xác nhiều khuôn mặt đa góc độ; sau đó chạy MediaPipe Face Landmarker (`478` điểm mốc với `face_landmarker.task`) trên từng vùng mặt để trích 6 điểm mốc 2D thực tế và tính chỉ số mở mắt theo **EAR (Eye Aspect Ratio)**.
   - **Cơ chế dự phòng 3 tầng**: Tự động chuyển sang tầng 2 (**YuNet 5 điểm mốc gốc + Otsu mắt**) nếu thiếu MediaPipe, và tầng 3 (**Haar Cascade + Otsu Thresholding**) nếu chưa có tệp mô hình YuNet.
3. **Nhận diện khuôn mặt (`modules/face_recognizer.py`)**:
   - Trích xuất Uniform LBP lưới `8x8` (64 ô $\times$ 59 bin = 3.776 chiều) hoàn toàn vector hóa bằng NumPy.
   - Hỗ trợ đồng thời 3 phương pháp so khớp/phân lớp: **Chi-squared**, **`cv2.ml.SVM`** (Linear + One-vs-Rest) và **`cv2.ml.KNearest`**.
   - Hỗ trợ lưu và nạp bền vững cơ sở dữ liệu sinh viên qua `save_database()` / `load_database()` (`data/models/enrolled_db.npz`).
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
6. **Điều phối & tối ưu Live Camera (`pipeline.py`)**:
   - An toàn đa luồng với `threading.RLock`, tự động nạp dữ liệu sinh viên từ `data/models/enrolled_db.npz` khi khởi động và lưu lại sau mỗi lần đăng ký/đặt lại.
   - Chế độ thời gian thực `analyze_live_frame()` tối ưu tốc độ khung hình bằng cách tắt Sobel (`compute_sobel=False`), cache kết quả nhận diện theo IoU Track Cache (ngưỡng `IoU >= 0.30`, nhận diện lại định kỳ mỗi `recog_interval=10` khung hình), và ghi nhật ký CSV định kỳ mỗi `1.0` giây.

<!-- === [SECTION 12.4]: HƯỚNG DẪN CÀI ĐẶT VÀ CHẠY HỆ THỐNG === -->
## 4. Hướng dẫn cài đặt và vận hành

### Tạo môi trường ảo và cài đặt thư viện
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Chạy bộ kiểm thử và đánh giá tự động
```powershell
.\.venv\Scripts\python.exe evaluate_and_test.py
```

### Khởi chạy Web Dashboard (FastAPI + Uvicorn)
```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```
*(Nếu đã bật `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` trên PowerShell, có thể kích hoạt `.venv\Scripts\Activate.ps1` rồi chạy `uvicorn app:app --host 127.0.0.1 --port 8000 --reload`.)*

Sau đó mở trình duyệt tại địa chỉ: `http://127.0.0.1:8000`

<!-- === [SECTION 12.5]: DANH SÁCH API FASTAPI === -->
## 5. Danh sách API Backend (13 Endpoints)

| Phương thức | Đường dẫn | Mô tả chức năng |
| :--- | :--- | :--- |
| `GET` | `/` | Giao diện Web Dashboard tiếng Việt (Live Camera & Ảnh tĩnh) |
| `GET` | `/api/health` | Kiểm tra tình trạng hoạt động, phiên bản thư viện và trạng thái camera |
| `POST` | `/api/enroll` | Đăng ký sinh viên qua ảnh tải lên (`student_id`, `student_name`, `file`) |
| `POST` | `/api/analyze` | Phân tích ảnh tĩnh lớp học (`file`, `recognition_method`, `classifier_mode`, `save_csv`) |
| `GET` | `/api/stats` | Lấy thống kê phiên làm việc và danh sách sinh viên đã đăng ký |
| `POST` | `/api/reset` | Đặt lại thống kê phiên (`?clear_enrolled=true/false`) |
| `POST` | `/api/camera/start` | Bắt đầu luồng Live Camera từ Webcam hoặc URL RTSP/IP (`source`, `recognition_method`, `classifier_mode`) |
| `GET` | `/api/camera/devices` | Tự động quét danh sách các camera khả dụng trên máy (`?max_index=5`) |
| `POST` | `/api/camera/stop` | Dừng luồng Live Camera và giải phóng thiết bị |
| `GET` | `/api/video_feed` | Luồng hình ảnh MJPEG trực tiếp đã vẽ Bounding Box và mũi tên hướng nhìn |
| `GET` | `/api/camera/status` | Lấy trạng thái camera và kết quả phân tích khung hình mới nhất |
| `POST` | `/api/enroll_live` | Chụp liên tiếp nhiều khung hình từ Live Camera để đăng ký sinh viên (`student_id`, `student_name`, `num_samples`) |
| `GET` | `/api/export-csv` | Tải xuống tệp nhật ký đánh giá `concentration_log.csv` |
