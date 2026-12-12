"""
FastAPI Web Backend cho hệ thống Đánh giá mức độ tập trung sinh viên trong lớp học.
Cung cấp các endpoint chính:
- GET  /                  : Giao diện Web Dashboard tiếng Việt
- GET  /api/health        : Kiểm tra trạng thái hoạt động hệ thống
- POST /api/enroll        : Đăng ký ảnh khuôn mặt sinh viên mới
- POST /api/analyze       : Phân tích ảnh lớp học (nhận diện, tư thế đầu, tập trung)
- GET  /api/stats         : Lấy thống kê tổng hợp phiên làm việc
- POST /api/reset         : Đặt lại dữ liệu phiên làm việc (tùy chọn xóa SV đã đăng ký)
- POST /api/camera/start  : Bắt đầu luồng Live Camera (Webcam / RTSP)
- POST /api/camera/stop   : Dừng luồng Live Camera
- GET  /api/video_feed    : Luồng hình ảnh MJPEG trực tiếp từ Live Camera
- GET  /api/camera/status : Lấy trạng thái camera và kết quả phân tích khung hình mới nhất
- POST /api/enroll_live   : Chụp nhanh nhiều khung hình từ Live Camera để đăng ký sinh viên
- GET  /api/export-csv    : Tải xuống tệp nhật ký CSV
"""

import atexit
import base64
import threading
import time
from typing import Any, Dict, Generator, List, Optional, Union
import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
import numpy as np

import config
from pipeline import ClassroomConcentrationPipeline


# === [SECTION 8.1]: KHỞI TẠO ỨNG DỤNG FASTAPI, PIPELINE & LIVE CAMERA MANAGER ===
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


class LiveCameraManager:
    """Quản lý luồng đọc Webcam/RTSP và xử lý thời gian thực ở luồng nền."""

    def __init__(self, pipe: ClassroomConcentrationPipeline) -> None:
        self.pipeline = pipe
        self._lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self.running: bool = False
        self.source: Union[int, str] = 0
        self.recognition_method: str = "auto"
        self.classifier_mode: str = "hybrid"
        self.error: Optional[str] = None
        self._latest_raw_bgr: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._latest_meta: Dict[str, Any] = {}

    def start(
        self,
        source: Union[int, str] = 0,
        recognition_method: str = "auto",
        classifier_mode: str = "hybrid",
    ) -> Dict[str, Any]:
        self.stop()
        # Dùng DirectShow trên Windows giúp mở webcam nhanh và ổn định hơn
        cap = (
            cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if isinstance(source, int)
            else cv2.VideoCapture(source)
        )
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise HTTPException(
                status_code=400,
                detail=f"Không thể mở camera nguồn '{source}'. Kiểm tra lại webcam hoặc quyền truy cập.",
            )
            
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        with self._lock:
            self._cap = cap
            self.source = source
            self.recognition_method = recognition_method
            self.classifier_mode = classifier_mode
            self.running = True
            self.error = None

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return {"status": "started", "source": str(source)}

    def stop(self) -> Dict[str, Any]:
        self.running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._latest_jpeg = None
            self._latest_raw_bgr = None
        return {"status": "stopped"}

    def _loop(self) -> None:
        while self.running:
            cap = self._cap
            if cap is None or not cap.isOpened():
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.03)
                continue

            try:
                res = self.pipeline.analyze_live_frame(
                    image_bgr=frame,
                    recognition_method=self.recognition_method,
                    classifier_mode=self.classifier_mode,
                )
                enc_ok, buf = cv2.imencode(
                    ".jpg", res["annotated_image"], [int(cv2.IMWRITE_JPEG_QUALITY), 90]
                )
                with self._lock:
                    self._latest_raw_bgr = frame.copy()
                    if enc_ok:
                        self._latest_jpeg = buf.tobytes()
                    self._latest_meta = {
                        "frame_id": res["frame_id"],
                        "timestamp": res["timestamp"],
                        "students": res["students"],
                        "classroom_summary": res["classroom_summary"],
                        "preprocessing_metrics": res["preprocessing_metrics"],
                        "processing_time_ms": res["processing_time_ms"],
                        "fps": res["fps"],
                        "csv_log_path": res["csv_log_path"],
                    }
            except Exception as exc:
                self.error = str(exc)
                time.sleep(0.05)

    def get_frame_stream(self) -> Generator[bytes, None, None]:
        while self.running:
            with self._lock:
                frame_bytes = self._latest_jpeg
            if frame_bytes is None:
                time.sleep(0.03)
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
            time.sleep(0.03)

    def capture_raw_frames(self, count: int = 3, interval_sec: float = 0.15) -> List[np.ndarray]:
        frames: List[np.ndarray] = []
        for _ in range(max(1, min(count, 10))):
            with self._lock:
                raw = None if self._latest_raw_bgr is None else self._latest_raw_bgr.copy()
            if raw is not None:
                frames.append(raw)
            time.sleep(interval_sec)
        return frames

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self.running,
                "source": str(self.source),
                "error": self.error,
                "latest": self._latest_meta,
            }


camera_manager = LiveCameraManager(pipeline)
atexit.register(camera_manager.stop)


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
        "camera_running": camera_manager.running,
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


# === [SECTION 8.7]: ENDPOINT LIVE CAMERA (WEBCAM/RTSP), ĐĂNG KÝ TRỰC TIẾP & XUẤT CSV ===
@app.post("/api/camera/start")
async def start_camera_api(
    source: str = Form("0", description="Chỉ số webcam (0, 1...) hoặc URL RTSP"),
    recognition_method: str = Form("auto"),
    classifier_mode: str = Form("hybrid"),
) -> Dict[str, Any]:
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

    parsed_source: Union[int, str] = int(source) if source.strip().isdigit() else source.strip()
    return camera_manager.start(
        source=parsed_source,
        recognition_method=recognition_method,
        classifier_mode=classifier_mode,
    )

@app.get("/api/camera/devices")
async def list_camera_devices_api(max_index: int = Query(5, ge=1, le=10)) -> Dict[str, Any]:
    """Tự động quét các chỉ số camera khả dụng (0..max_index-1) trên máy."""
    devices: List[Dict[str, Any]] = []
    active_int = camera_manager.source if (camera_manager.running and isinstance(camera_manager.source, int)) else None

    for idx in range(max_index):
        if idx == active_int:
            devices.append({"source": str(idx), "label": f"Camera #{idx} (Đang hoạt động)"})
            continue
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                devices.append({"source": str(idx), "label": f"Camera #{idx} ({w}x{h})"})
        cap.release()

    return {"devices": devices, "count": len(devices)}

@app.post("/api/camera/stop")
async def stop_camera_api() -> Dict[str, Any]:
    return camera_manager.stop()


@app.get("/api/video_feed")
def video_feed_api() -> StreamingResponse:
    if not camera_manager.running:
        raise HTTPException(status_code=400, detail="Camera chưa được bật.")
    return StreamingResponse(
        camera_manager.get_frame_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/camera/status")
async def camera_status_api() -> Dict[str, Any]:
    return camera_manager.get_status()


@app.post("/api/enroll_live")
async def enroll_live_api(
    student_id: str = Form(..., description="Mã số sinh viên"),
    student_name: str = Form(..., description="Họ và tên sinh viên"),
    num_samples: int = Form(3, description="Số khung hình chụp liên tiếp (1-10)"),
) -> Dict[str, Any]:
    if not student_id.strip():
        raise HTTPException(status_code=400, detail="Mã sinh viên không được để trống.")
    if not camera_manager.running:
        raise HTTPException(status_code=400, detail="Hãy bật Live Camera trước khi chụp đăng ký.")

    frames = camera_manager.capture_raw_frames(count=num_samples, interval_sec=0.15)
    if not frames:
        raise HTTPException(status_code=400, detail="Chưa nhận được khung hình từ camera.")

    last_res: Dict[str, Any] = {}
    for frame in frames:
        last_res = pipeline.enroll_student(
            student_id=student_id,
            student_name=student_name,
            image_bgr=frame,
        )
    last_res["captured_frames"] = len(frames)
    return last_res


@app.get("/api/export-csv")
async def export_csv_api() -> FileResponse:
    csv_path = pipeline.csv_log_path
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Chưa có tệp nhật ký CSV.")
    return FileResponse(
        path=str(csv_path),
        filename="concentration_log.csv",
        media_type="text/csv",
    )


# === [SECTION 8.8]: ĐIỂM KHỞI CHẠY SERVER UVICORN ===
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host=config.DEFAULT_HOST,
        port=config.DEFAULT_PORT,
        reload=False,
    )