"""
Cấu hình trung tâm cho hệ thống Đánh giá mức độ tập trung của sinh viên trong lớp học
dựa trên nhận diện khuôn mặt và ước lượng tư thế đầu.
"""

from pathlib import Path
import cv2
import numpy as np


# === [SECTION 1.1]: ĐƯỜNG DẪN THƯ MỤC VÀ TỆP DỮ LIỆU ===
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = DATA_DIR / "logs"
MODELS_DIR = DATA_DIR / "models"
TEMPLATES_DIR = BASE_DIR / "templates"

CSV_LOG_PATH = LOGS_DIR / "concentration_log.csv"


def ensure_directories() -> None:
    """Tạo sẵn các thư mục lưu trữ dữ liệu và nhật ký nếu chưa tồn tại."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


# === [SECTION 1.2]: CẤU HÌNH TIỀN XỬ LÝ ẢNH (PREPROCESSOR) ===
GAUSSIAN_KERNEL_SIZE = (5, 5)
GAUSSIAN_SIGMA_X = 0.0

CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

SOBEL_KSIZE = 3


# === [SECTION 1.3]: CẤU HÌNH PHÁT HIỆN KHUÔN MẶT VÀ MẮT (FACE DETECTOR) ===
HAAR_FRONTAL_FACE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
HAAR_PROFILE_FACE_PATH = cv2.data.haarcascades + "haarcascade_profileface.xml"
HAAR_EYE_PATH = cv2.data.haarcascades + "haarcascade_eye.xml"

FACE_SCALE_FACTOR = 1.1
FACE_MIN_NEIGHBORS = 5
FACE_MIN_SIZE = (48, 48)
PROFILE_MIN_NEIGHBORS = 4
NMS_IOU_THRESHOLD = 0.35

# Cấu hình phân đoạn mắt Otsu và chuẩn hóa điểm mở mắt (eye_open_score)
EYE_REGION_Y_START = 0.18
EYE_REGION_Y_END = 0.55
EYE_OPEN_MIN_DARK_RATIO = 0.05
EYE_OPEN_MAX_DARK_RATIO = 0.25
DEFAULT_EYE_OPEN_SCORE = 0.72

# Kích thước chuẩn vùng khuôn mặt (ROI) dùng cho trích xuất đặc trưng LBP
FACE_ROI_SIZE = (128, 128)


# === [SECTION 1.4]: CẤU HÌNH NHẬN DIỆN KHUÔN MẶT LBP LƯỚI 8x8 + SVM / KNN ===
LBP_GRID_X = 8
LBP_GRID_Y = 8
LBP_USE_UNIFORM = True
LBP_NUM_BINS = 59 if LBP_USE_UNIFORM else 256
LBP_FEATURE_DIM = LBP_GRID_X * LBP_GRID_Y * LBP_NUM_BINS

# Ngưỡng và siêu tham số bộ phân lớp nhận diện khuôn mặt
CHI_SQUARED_EPS = 1e-10
CHI_SQUARED_THRESHOLD = 28.0
SVM_C = 10.0
SVM_GAMMA = 0.01
KNN_K = 3
RECOGNITION_CONFIDENCE_THRESHOLD = 0.45


# === [SECTION 1.5]: CẤU HÌNH ƯỚC LƯỢNG TƯ THẾ ĐẦU (PINHOLE + SOLVEPNP) ===
# Mô hình 6 điểm mốc 3D khuôn mặt chuẩn (đơn vị: mm; trục X sang phải, Y hướng lên, Z hướng ra camera)
MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # 0: Đỉnh mũi (Nose tip)
        (0.0, -330.0, -65.0),     # 1: Cằm (Chin)
        (-225.0, 170.0, -135.0),  # 2: Khóe ngoài mắt trái (Left eye left corner)
        (225.0, 170.0, -135.0),   # 3: Khóe ngoài mắt phải (Right eye right corner)
        (-150.0, -150.0, -125.0), # 4: Khóe miệng trái (Left mouth corner)
        (150.0, -150.0, -125.0),  # 5: Khóe miệng phải (Right mouth corner)
    ],
    dtype=np.float64,
)

# Ngưỡng 3 góc Euler (đơn vị: độ) đánh giá hướng nhìn và tư thế đầu
YAW_HIGH_FOCUS = 12.0       # |Yaw| <= 12 độ: hướng nhìn rất tập trung về bảng
YAW_FOCUS = 22.0            # |Yaw| <= 22 độ: hướng nhìn chấp nhận được
YAW_MAX_PENALTY = 50.0      # |Yaw| >= 50 độ: mất điểm hướng ngang hoàn toàn

PITCH_HIGH_FOCUS = 10.0     # |Pitch| <= 10 độ: đầu thẳng tự nhiên
PITCH_FOCUS = 20.0          # |Pitch| <= 20 độ: góc ngẩng/cúi chấp nhận được
PITCH_DROWSY_DOWN = -22.0   # Pitch <= -22 độ: cúi sâu / gục đầu buồn ngủ
PITCH_DISTRACTED_UP = 24.0  # Pitch >= +24 độ: ngước nhìn trần / mất tập trung
PITCH_MAX_PENALTY = 45.0

ROLL_HIGH_FOCUS = 10.0      # |Roll| <= 10 độ: đầu cân bằng
ROLL_FOCUS = 18.0           # |Roll| <= 18 độ: nghiêng nhẹ
ROLL_MAX_PENALTY = 35.0     # |Roll| >= 35 độ: nghiêng đầu mạnh

# Độ dài trục 3D vẽ mũi tên hướng nhìn từ đỉnh mũi
GAZE_ARROW_LENGTH_3D = 500.0


# === [SECTION 1.6]: CẤU HÌNH ĐÁNH GIÁ MỨC ĐỘ TẬP TRUNG (4 TRẠNG THÁI) ===
# Trọng số tính điểm tập trung tổng hợp (tổng = 1.0)
WEIGHT_YAW = 0.40
WEIGHT_PITCH = 0.30
WEIGHT_ROLL = 0.10
WEIGHT_EYE = 0.20

# Kích thước cửa sổ trượt làm mượt điểm số theo thời gian
SMOOTHING_WINDOW_SIZE = 5

# Ngưỡng điểm (0 - 100%) và ngưỡng mắt
SCORE_HIGH_FOCUS = 80.0
SCORE_FOCUS = 60.0
SCORE_DISTRACTED = 35.0
EYE_DROWSY_THRESHOLD = 0.30

# Ánh xạ 4 lớp trạng thái tập trung
STATE_LABELS = {
    0: "Gục đầu/Buồn ngủ",
    1: "Mất tập trung",
    2: "Tập trung",
    3: "Tập trung cao",
}

# Nhãn không dấu dùng cho OpenCV putText (tránh lỗi font Unicode trên ảnh)
STATE_LABELS_ASCII = {
    0: "Guc dau/Buon ngu",
    1: "Mat tap trung",
    2: "Tap trung",
    3: "Tap trung cao",
}

# Màu sắc BGR cho Bounding Box theo từng trạng thái tập trung
STATE_COLORS_BGR = {
    0: (40, 40, 230),    # Đỏ - Gục đầu/Buồn ngủ
    1: (0, 150, 255),    # Cam - Mất tập trung
    2: (235, 165, 25),   # Xanh dương - Tập trung
    3: (60, 200, 60),    # Xanh lá - Tập trung cao
}

# Cấu hình mô hình RBF-SVM phân lớp 4 trạng thái
CONCENTRATION_SVM_C = 5.0
CONCENTRATION_SVM_GAMMA = 2.0


# === [SECTION 1.7]: CẤU HÌNH WEB BACKEND FASTAPI ===
APP_TITLE = "Hệ thống Đánh giá Mức độ Tập trung Sinh viên"
APP_VERSION = "1.0.0"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
