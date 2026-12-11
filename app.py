"""
FastAPI Web Backend cho hệ thống Đánh giá mức độ tập trung sinh viên trong lớp học.
Cung cấp 6 endpoint chính:
- GET  /            : Giao diện Web Dashboard tiếng Việt
- GET  /api/health  : Kiểm tra trạng thái hoạt động hệ thống
- POST /api/enroll  : Đăng ký ảnh khuôn mặt sinh viên mới
- POST /api/analyze : Phân tích ảnh lớp học (nhận diện, tư thế đầu, tập trung)
- GET  /api/stats   : Lấy thống kê tổng hợp phiên làm việc
- POST /api/reset   : Đặt lại dữ liệu phiên làm việc (tùy chọn xóa SV đã đăng ký)
"""

import base64
from typing import Any, Dict
import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import numpy as np

import config
from pipeline import ClassroomConcentrationPipeline


# === [SECTION 8.1]: KHỞI TẠO ỨNG DỤNG FASTAPI VÀ PIPELINE ===
app = FastAPI(
    title=config.APP_TITLE,
    version=config.APP_VERSION,
    description="API nhận diện khuôn mặt LBP 8x8, ước lượng tư thế đầu solvePnP và đánh giá tập trung sinh viên.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory=str(config.TEMPLATES_DIR))
pipeline = ClassroomConcentrationPipeline()


# === [SECTION 8.2]: HÀM TIỆN ÍCH GIẢI MÃ ẢNH TẢI LÊN VÀ MÃ HÓA BASE64 ===
def decode_upload_image(file_bytes: bytes) -> np.ndarray:
    """Giải mã luồng byte ảnh (JPEG/PNG/BMP) thành mảng OpenCV BGR."""
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Tệp ảnh tải lên rỗng.")
    np_buf = np.frombuffer(file_bytes, dtype=np.uint8)
    image = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise HTTPException(
            status_code=400,
            detail="Không thể giải mã tệp ảnh. Vui lòng dùng định dạng JPG hoặc PNG hợp lệ.",
        )
    return image


def encode_image_base64(image_bgr: np.ndarray, quality: int = 88) -> str:
    """Mã hóa ảnh kết quả OpenCV BGR thành chuỗi Data URI Base64 để hiển thị trực tiếp trên Web."""
    ok, encoded = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise HTTPException(status_code=500, detail="Lỗi mã hóa ảnh kết quả sang JPEG.")
    b64_str = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64_str}"


# === [SECTION 8.3]: ENDPOINT GIAO DIỆN CHÍNH (GET /) VÀ KIỂM TRA SỨC KHỎE (GET /api/health) ===
@app.get("/", response_class=HTMLResponse)
async def home_dashboard(request: Request) -> HTMLResponse:
    """Trả về giao diện Web Dashboard tiếng Việt."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "app_title": config.APP_TITLE,
            "app_version": config.APP_VERSION,
        },
    )


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    """Kiểm tra tình trạng sẵn sàng của hệ thống và các mô hình xử lý ảnh."""
    return {
        "status": "ok",
        "service": config.APP_TITLE,
        "version": config.APP_VERSION,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "enrolled_students": pipeline.recognizer.enrolled_count,
        "total_samples": pipeline.recognizer.total_samples,
        "lbp_grid": f"{config.LBP_GRID_X}x{config.LBP_GRID_Y}",
        "lbp_feature_dim": pipeline.recognizer.feature_dim,
        "smoothing_window": config.SMOOTHING_WINDOW_SIZE,
    }


# === [SECTION 8.4]: ENDPOINT ĐĂNG KÝ SINH VIÊN (POST /api/enroll) ===
@app.post("/api/enroll")
async def enroll_student_api(
    student_id: str = Form(..., description="Mã số sinh viên"),
    student_name: str = Form(..., description="Họ và tên sinh viên"),
    file: UploadFile = File(..., description="Ảnh khuôn mặt sinh viên"),
) -> Dict[str, Any]:
    """Nhận ảnh khuôn mặt và thông tin sinh viên, trích xuất LBP 8x8 và huấn luyện lại SVM/KNN."""
    if not student_id.strip():
        raise HTTPException(status_code=400, detail="Mã sinh viên không được để trống.")

    file_bytes = await file.read()
    image_bgr = decode_upload_image(file_bytes)

    try:
        result = pipeline.enroll_student(
            student_id=student_id,
            student_name=student_name,
            image_bgr=image_bgr,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return result


# === [SECTION 8.5]: ENDPOINT PHÂN TÍCH ẢNH LỚP HỌC (POST /api/analyze) ===
@app.post("/api/analyze")
async def analyze_classroom_api(
    file: UploadFile = File(..., description="Ảnh chụp lớp học hoặc sinh viên"),
    recognition_method: str = Form(
        "auto", description="Phương pháp nhận diện: auto, svm, knn, chi_squared"
    ),
    classifier_mode: str = Form(
        "hybrid", description="Bộ phân lớp tập trung: hybrid, rule, svm"
    ),
    save_csv: bool = Form(True, description="Có ghi nhật ký CSV hay không"),
) -> Dict[str, Any]:
    """Phân tích ảnh lớp học, vẽ khung trực quan và trả về chi tiết từng sinh viên."""
    allowed_recog = {"auto", "svm", "knn", "chi_squared", "chi2"}
    allowed_cls = {"hybrid", "rule", "svm"}
    if recognition_method.lower() not in allowed_recog:
        raise HTTPException(
            status_code=400,
            detail=f"recognition_method không hợp lệ. Chọn một trong: {sorted(allowed_recog)}",
        )
    if classifier_mode.lower() not in allowed_cls:
        raise HTTPException(
            status_code=400,
            detail=f"classifier_mode không hợp lệ. Chọn một trong: {sorted(allowed_cls)}",
        )

    file_bytes = await file.read()
    image_bgr = decode_upload_image(file_bytes)

    result = pipeline.analyze_image(
        image_bgr=image_bgr,
        recognition_method=recognition_method,
        classifier_mode=classifier_mode,
        save_csv=save_csv,
    )

    annotated_b64 = encode_image_base64(result["annotated_image"])
    return {
        "frame_id": result["frame_id"],
        "timestamp": result["timestamp"],
        "annotated_image_base64": annotated_b64,
        "students": result["students"],
        "classroom_summary": result["classroom_summary"],
        "preprocessing_metrics": result["preprocessing_metrics"],
        "processing_time_ms": result["processing_time_ms"],
        "fps": result["fps"],
        "csv_log_path": result["csv_log_path"],
    }


# === [SECTION 8.6]: ENDPOINT THỐNG KÊ (GET /api/stats) VÀ ĐẶT LẠI (POST /api/reset) ===
@app.get("/api/stats")
async def get_stats_api() -> Dict[str, Any]:
    """Trả về thống kê tổng hợp sinh viên đã đăng ký và lịch sử đánh giá phiên hiện tại."""
    return pipeline.get_stats()


@app.post("/api/reset")
async def reset_session_api(
    clear_enrolled: bool = Query(
        False, description="True nếu muốn xóa cả dữ liệu sinh viên đã đăng ký"
    ),
) -> Dict[str, Any]:
    """Đặt lại thống kê phiên, cửa sổ trượt 5 khung hình và tùy chọn xóa danh sách SV."""
    return pipeline.reset_session(clear_enrolled=clear_enrolled)


# === [SECTION 8.7]: ĐIỂM KHỞI CHẠY SERVER UVICORN ===
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host=config.DEFAULT_HOST,
        port=config.DEFAULT_PORT,
        reload=False,
    )
