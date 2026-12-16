"""
Cấu hình trung tâm cho hệ thống Đánh giá mức độ tập trung của sinh viên trong lớp học
dựa trên nhận diện khuôn mặt và ước lượng tư thế đầu.
"""

from pathlib import Path
import cv2
import numpy as np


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


GAUSSIAN_KERNEL_SIZE = (5, 5)
GAUSSIAN_SIGMA_X = 0.0

CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

SOBEL_KSIZE = 3


HAAR_FRONTAL_FACE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
HAAR_PROFILE_FACE_PATH = cv2.data.haarcascades + "haarcascade_profileface.xml"
HAAR_EYE_PATH = cv2.data.haarcascades + "haarcascade_eye.xml"

FACE_SCALE_FACTOR = 1.1
FACE_MIN_NEIGHBORS = 5
FACE_MIN_SIZE = (48, 48)
PROFILE_MIN_NEIGHBORS = 4
NMS_IOU_THRESHOLD = 0.35

EYE_REGION_Y_START = 0.18
EYE_REGION_Y_END = 0.55
EYE_OPEN_MIN_DARK_RATIO = 0.05
EYE_OPEN_MAX_DARK_RATIO = 0.25
DEFAULT_EYE_OPEN_SCORE = 0.72

FACE_ROI_SIZE = (128, 128)


LBP_GRID_X = 8
LBP_GRID_Y = 8
LBP_USE_UNIFORM = True
LBP_NUM_BINS = 59 if LBP_USE_UNIFORM else 256
LBP_FEATURE_DIM = LBP_GRID_X * LBP_GRID_Y * LBP_NUM_BINS

CHI_SQUARED_EPS = 1e-10
CHI_SQUARED_THRESHOLD = 28.0
SVM_C = 10.0
SVM_GAMMA = 0.01
KNN_K = 3
RECOGNITION_CONFIDENCE_THRESHOLD = 0.45


MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ],
    dtype=np.float64,
)

YAW_HIGH_FOCUS = 12.0
YAW_FOCUS = 22.0
YAW_MAX_PENALTY = 50.0

PITCH_HIGH_FOCUS = 10.0
PITCH_FOCUS = 20.0
PITCH_DROWSY_DOWN = -22.0
PITCH_DISTRACTED_UP = 24.0
PITCH_MAX_PENALTY = 45.0

ROLL_HIGH_FOCUS = 10.0
ROLL_FOCUS = 18.0
ROLL_MAX_PENALTY = 35.0

GAZE_ARROW_LENGTH_3D = 500.0


WEIGHT_YAW = 0.40
WEIGHT_PITCH = 0.30
WEIGHT_ROLL = 0.10
WEIGHT_EYE = 0.20

SMOOTHING_WINDOW_SIZE = 5

SCORE_HIGH_FOCUS = 80.0
SCORE_FOCUS = 60.0
SCORE_DISTRACTED = 35.0
EYE_DROWSY_THRESHOLD = 0.30

STATE_LABELS = {
    0: "Gục đầu/Buồn ngủ",
    1: "Mất tập trung",
    2: "Tập trung",
    3: "Tập trung cao",
}

STATE_LABELS_ASCII = {
    0: "Guc dau/Buon ngu",
    1: "Mat tap trung",
    2: "Tap trung",
    3: "Tap trung cao",
}

STATE_COLORS_BGR = {
    0: (40, 40, 230),
    1: (0, 150, 255),
    2: (235, 165, 25),
    3: (60, 200, 60),
}

CONCENTRATION_SVM_C = 5.0
CONCENTRATION_SVM_GAMMA = 2.0


APP_TITLE = "Hệ thống Đánh giá Mức độ Tập trung Sinh viên"
APP_VERSION = "1.0.0"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
