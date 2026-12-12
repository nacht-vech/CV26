"""
Module phát hiện khuôn mặt và điểm mốc 2D nâng cấp với OpenCV YuNet + MediaPipe Face Landmarker:
- Phát hiện khuôn mặt chính xác, đa góc độ (3-10+ sinh viên) bằng OpenCV YuNet (cv2.FaceDetectorYN)
  — khắc phục triệt để lỗi nhận nhầm vùng cổ, tai nghe, bóng đổ của Haar Cascade.
- Trích xuất 6 điểm mốc khuôn mặt 2D thực tế (đỉnh mũi, cằm, 2 khóe mắt ngoài, 2 khóe miệng)
  và tính chỉ số mở mắt EAR (Eye Aspect Ratio) bằng MediaPipe Face Landmarker (478 điểm).
- Tự động tải 2 tệp mô hình nhẹ về data/models/ ở lần chạy đầu tiên; tự fallback an toàn
  về YuNet 5 điểm hoặc Haar Cascade + Otsu nếu thiếu mạng hoặc chưa cài mediapipe.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
import urllib.request
import cv2
import numpy as np

import config

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    MEDIAPIPE_AVAILABLE = True
except Exception:
    mp = None
    mp_python = None
    mp_vision = None
    MEDIAPIPE_AVAILABLE = False


# === [SECTION 3.0]: CẤU HÌNH MÔ HÌNH YUNET & MEDIAPIPE ===
YUNET_MODEL_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/"
    "face_detection_yunet_2023mar.onnx"
)

MP_LANDMARKER_MODEL_NAME = "face_landmarker.task"
MP_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)

# 6 điểm mắt (trái/phải trên ảnh) theo chỉ số MediaPipe 478 điểm để tính EAR
MP_LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
MP_RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

# Ngưỡng chuẩn hóa EAR -> eye_open_score [0..1]
EAR_CLOSED_THRESHOLD = 0.14
EAR_OPEN_THRESHOLD = 0.30


# === [SECTION 3.1]: ĐỊNH NGHĨA CẤU TRÚC DỮ LIỆU PHÁT HIỆN KHUÔN MẶT ===
@dataclass
class FaceDetection:
    """Thông tin chi tiết một khuôn mặt phát hiện được trong khung hình."""

    bbox: Tuple[int, int, int, int]                 # (x, y, w, h)
    orientation: str                                # "frontal", "profile_left", "profile_right"
    confidence: float                               # Độ tin cậy [0..1]
    eye_open_score: float                           # Chỉ số mở mắt [0..1] (EAR hoặc Otsu)
    eye_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    landmarks_2d: np.ndarray = field(default_factory=lambda: np.zeros((6, 2), dtype=np.float64))
    face_roi_gray: np.ndarray = field(default_factory=lambda: np.zeros((1, 1), dtype=np.uint8))


# === [SECTION 3.2]: KHỞI TẠO BỘ PHÁT HIỆN YUNET + MEDIAPIPE (+ FALLBACK HAAR) ===
class FaceDetector:
    """Phát hiện khuôn mặt bằng YuNet, trích 6 điểm mốc thật + EAR bằng MediaPipe."""

    def __init__(
        self,
        frontal_cascade_path: str = config.HAAR_FRONTAL_FACE_PATH,
        profile_cascade_path: str = config.HAAR_PROFILE_FACE_PATH,
        eye_cascade_path: str = config.HAAR_EYE_PATH,
        scale_factor: float = config.FACE_SCALE_FACTOR,
        min_neighbors: int = config.FACE_MIN_NEIGHBORS,
        min_size: Tuple[int, int] = config.FACE_MIN_SIZE,
        nms_iou_threshold: float = config.NMS_IOU_THRESHOLD,
        yunet_score_threshold: float = 0.65,
        auto_download: bool = True,
    ) -> None:
        config.ensure_directories()

        # Giữ Haar Cascade làm dự phòng khi ảnh xám tổng hợp hoặc chưa có model YuNet
        self.frontal_cascade = cv2.CascadeClassifier(frontal_cascade_path)
        self.profile_cascade = cv2.CascadeClassifier(profile_cascade_path)
        self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.nms_iou_threshold = nms_iou_threshold
        self.yunet_score_threshold = float(yunet_score_threshold)

        self._yunet = None
        self._yunet_input_size: Tuple[int, int] = (0, 0)
        self._landmarker = None

        self._init_yunet(auto_download=auto_download)
        self._init_mediapipe(auto_download=auto_download)

    @staticmethod
    def _ensure_model_file(filename: str, url: str, auto_download: bool) -> Optional[Path]:
        """Kiểm tra file mô hình trong data/models/ và tự tải nếu chưa có."""
        model_path = config.MODELS_DIR / filename
        if model_path.exists() and model_path.stat().st_size > 1024:
            return model_path
        if not auto_download:
            return None
        try:
            print(f"[FaceDetector] Đang tải mô hình {filename}...", flush=True)
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0 (CV26-StudentConcentration)"}
            )
            with urllib.request.urlopen(req, timeout=25) as resp, model_path.open("wb") as out:
                out.write(resp.read())
            print(f"[FaceDetector] Đã tải xong {model_path}", flush=True)
            return model_path
        except Exception as exc:
            print(f"[FaceDetector] Không thể tải {filename}: {exc}", flush=True)
            if model_path.exists():
                model_path.unlink(missing_ok=True)
            return None

    def _init_yunet(self, auto_download: bool = True) -> None:
        """Khởi tạo OpenCV YuNet (cv2.FaceDetectorYN)."""
        if not hasattr(cv2, "FaceDetectorYN_create"):
            return
        model_path = self._ensure_model_file(YUNET_MODEL_NAME, YUNET_MODEL_URL, auto_download)
        if model_path is None:
            return
        try:
            self._yunet = cv2.FaceDetectorYN_create(
                model=str(model_path),
                config="",
                input_size=(640, 480),
                score_threshold=self.yunet_score_threshold,
                nms_threshold=self.nms_iou_threshold,
                top_k=500,
            )
            self._yunet_input_size = (640, 480)
        except Exception as exc:
            print(f"[FaceDetector] Lỗi khởi tạo YuNet: {exc}", flush=True)
            self._yunet = None

    def _init_mediapipe(self, auto_download: bool = True) -> None:
        """Khởi tạo MediaPipe Face Landmarker (chế độ IMAGE trên từng vùng khuôn mặt)."""
        if not MEDIAPIPE_AVAILABLE or mp_python is None or mp_vision is None:
            return
        model_path = self._ensure_model_file(
            MP_LANDMARKER_MODEL_NAME, MP_LANDMARKER_MODEL_URL, auto_download
        )
        if model_path is None:
            return
        try:
            base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.4,
                min_face_presence_confidence=0.4,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:
            print(f"[FaceDetector] Lỗi khởi tạo MediaPipe Face Landmarker: {exc}", flush=True)
            self._landmarker = None

    # === [SECTION 3.3]: LOẠI BỎ KHUNG TRÙNG LẶP (IOU & NMS) ===
    @staticmethod
    def _compute_iou(
        box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]
    ) -> float:
        """Tính tỷ số giao trên hợp (Intersection over Union) của hai khung (x, y, w, h)."""
        ax1, ay1, aw, ah = box_a
        bx1, by1, bw, bh = box_b
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = float(inter_w * inter_h)
        if inter_area <= 0.0:
            return 0.0

        union_area = float(aw * ah + bw * bh) - inter_area
        return inter_area / max(union_area, 1e-6)

    def non_max_suppression(
        self, candidates: List[Tuple[Tuple[int, int, int, int], str, float]]
    ) -> List[Tuple[Tuple[int, int, int, int], str, float]]:
        """Hợp nhất các khung chồng lấn."""
        if not candidates:
            return []
        sorted_candidates = sorted(
            candidates,
            key=lambda item: (1 if item[1] == "frontal" else 0, item[2], item[0][2] * item[0][3]),
            reverse=True,
        )
        kept: List[Tuple[Tuple[int, int, int, int], str, float]] = []
        for cand in sorted_candidates:
            if not any(
                self._compute_iou(cand[0], k[0]) >= self.nms_iou_threshold for k in kept
            ):
                kept.append(cand)
        return kept

    # === [SECTION 3.4]: TÍNH EAR & TRÍCH 6 ĐIỂM MỐC THẬT BẰNG MEDIAPIPE ===
    @staticmethod
    def _compute_ear(pts_px: np.ndarray, indices: List[int]) -> float:
        """Tính Eye Aspect Ratio (EAR) từ 6 điểm quanh một mắt."""
        p = pts_px[indices]
        v1 = float(np.linalg.norm(p[1] - p[5]))
        v2 = float(np.linalg.norm(p[2] - p[4]))
        h = float(np.linalg.norm(p[0] - p[3]))
        if h <= 1e-6:
            return 0.0
        return (v1 + v2) / (2.0 * h)

    def _extract_mediapipe_landmarks_and_ear(
        self,
        image_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> Optional[Tuple[np.ndarray, float]]:
        """
        Chạy MediaPipe Face Landmarker trên vùng khuôn mặt mở rộng (+30% lề)
        để lấy 6 điểm mốc 2D thật cho solvePnP và eye_open_score theo EAR.
        """
        if self._landmarker is None or mp is None:
            return None

        img_h, img_w = image_bgr.shape[:2]
        x, y, w, h = bbox
        pad_x = int(w * 0.30)
        pad_y = int(h * 0.30)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(img_w, x + w + pad_x)
        y2 = min(img_h, y + h + pad_y)

        crop_bgr = image_bgr[y1:y2, x1:x2]
        if crop_bgr.size == 0 or crop_bgr.shape[0] < 16 or crop_bgr.shape[1] < 16:
            return None

        crop_rgb = np.ascontiguousarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
        result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None

        lms = result.face_landmarks[0]
        ch, cw = crop_bgr.shape[:2]
        pts_px = np.array(
            [[x1 + lm.x * cw, y1 + lm.y * ch] for lm in lms], dtype=np.float64
        )

        # Ánh xạ 6 điểm tương ứng config.MODEL_POINTS_3D:
        # 0: Đỉnh mũi (1), 1: Cằm (152), 2: Mắt trái ảnh (33), 3: Mắt phải ảnh (263),
        # 4: Khóe miệng trái ảnh (61), 5: Khóe miệng phải ảnh (291)
        nose_tip = pts_px[1]
        chin = pts_px[152]
        eye_a, eye_b = pts_px[33], pts_px[263]
        if eye_a[0] <= eye_b[0]:
            left_eye_outer, right_eye_outer = eye_a, eye_b
        else:
            left_eye_outer, right_eye_outer = eye_b, eye_a

        mouth_a, mouth_b = pts_px[61], pts_px[291]
        if mouth_a[0] <= mouth_b[0]:
            left_mouth, right_mouth = mouth_a, mouth_b
        else:
            left_mouth, right_mouth = mouth_b, mouth_a

        landmarks_6 = np.vstack(
            [nose_tip, chin, left_eye_outer, right_eye_outer, left_mouth, right_mouth]
        ).astype(np.float64)

        ear_left = self._compute_ear(pts_px, MP_LEFT_EYE_IDX)
        ear_right = self._compute_ear(pts_px, MP_RIGHT_EYE_IDX)
        ear_avg = 0.5 * (ear_left + ear_right)
        eye_open_score = float(
            np.clip(
                (ear_avg - EAR_CLOSED_THRESHOLD) / (EAR_OPEN_THRESHOLD - EAR_CLOSED_THRESHOLD),
                0.0,
                1.0,
            )
        )
        return landmarks_6, eye_open_score

    @staticmethod
    def _landmarks_6_from_yunet_5(
        bbox: Tuple[int, int, int, int], yunet_row: np.ndarray
    ) -> np.ndarray:
        """Chuyển 5 điểm mốc gốc của YuNet sang 6 điểm chuẩn cho solvePnP (dự phòng khi thiếu MediaPipe)."""
        x, y, w, h = bbox
        # YuNet: [x, y, w, h, rx, ry, lx, ly, nx, ny, rmx, rmy, lmx, lmy, score]
        eye1 = np.array([float(yunet_row[4]), float(yunet_row[5])], dtype=np.float64)
        eye2 = np.array([float(yunet_row[6]), float(yunet_row[7])], dtype=np.float64)
        nose = np.array([float(yunet_row[8]), float(yunet_row[9])], dtype=np.float64)
        mouth1 = np.array([float(yunet_row[10]), float(yunet_row[11])], dtype=np.float64)
        mouth2 = np.array([float(yunet_row[12]), float(yunet_row[13])], dtype=np.float64)

        left_eye, right_eye = (eye1, eye2) if eye1[0] <= eye2[0] else (eye2, eye1)
        left_mouth, right_mouth = (mouth1, mouth2) if mouth1[0] <= mouth2[0] else (mouth2, mouth1)

        # Dịch nhẹ tâm mắt ra khóe ngoài và ước lượng cằm theo trục mắt-miệng
        eye_vec = right_eye - left_eye
        left_eye_outer = left_eye - 0.18 * eye_vec
        right_eye_outer = right_eye + 0.18 * eye_vec
        mid_mouth = 0.5 * (left_mouth + right_mouth)
        chin = np.array([mid_mouth[0], min(y + h * 0.96, mid_mouth[1] + 0.24 * h)], dtype=np.float64)

        return np.vstack(
            [nose, chin, left_eye_outer, right_eye_outer, left_mouth, right_mouth]
        ).astype(np.float64)

    @staticmethod
    def _infer_orientation(landmarks_6: np.ndarray) -> str:
        """Suy ra hướng mặt sơ bộ từ tỷ lệ khoảng cách mũi tới hai khóe mắt."""
        nose_x = float(landmarks_6[0, 0])
        left_eye_x = float(landmarks_6[2, 0])
        right_eye_x = float(landmarks_6[3, 0])
        span = max(right_eye_x - left_eye_x, 1.0)
        rel = (nose_x - left_eye_x) / span
        if rel < 0.32:
            return "profile_left"
        if rel > 0.68:
            return "profile_right"
        return "frontal"

    # === [SECTION 3.5]: PHÂN ĐOẠN MẮT OTSU & 6 ĐIỂM MỐC HEURISTIC (DỰ PHÒNG + TƯƠNG THÍCH TEST) ===
    @staticmethod
    def segment_eye_otsu(eye_roi_gray: np.ndarray) -> Tuple[float, np.ndarray]:
        """Phân đoạn vùng mắt bằng Otsu Thresholding để tính chỉ số mở mắt [0..1]."""
        if (
            eye_roi_gray is None
            or eye_roi_gray.size == 0
            or eye_roi_gray.shape[0] < 4
            or eye_roi_gray.shape[1] < 4
        ):
            return config.DEFAULT_EYE_OPEN_SCORE, np.zeros((1, 1), dtype=np.uint8)

        eh, ew = eye_roi_gray.shape[:2]
        y1, y2 = int(eh * 0.15), max(int(eh * 0.85), int(eh * 0.15) + 2)
        x1, x2 = int(ew * 0.12), max(int(ew * 0.88), int(ew * 0.12) + 2)
        inner = eye_roi_gray[y1:y2, x1:x2]

        blurred_eye = cv2.GaussianBlur(inner, (3, 3), 0)
        eye_std = float(np.std(blurred_eye))
        _, binary_inv = cv2.threshold(
            blurred_eye, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        contrast_factor = float(np.clip((eye_std - 5.0) / 25.0, 0.0, 1.0))

        dark_pixels = binary_inv > 0
        dark_ratio = float(np.mean(dark_pixels))

        row_dark_counts = np.sum(dark_pixels, axis=1)
        active_rows = np.where(row_dark_counts >= max(1, inner.shape[1] * 0.12))[0]
        if len(active_rows) > 0:
            vertical_span = float((active_rows[-1] - active_rows[0] + 1) / max(inner.shape[0], 1))
        else:
            vertical_span = 0.0

        min_r = config.EYE_OPEN_MIN_DARK_RATIO
        max_r = config.EYE_OPEN_MAX_DARK_RATIO
        if dark_ratio <= min_r:
            ratio_score = 0.0
        elif dark_ratio <= max_r:
            ratio_score = (dark_ratio - min_r) / (max_r - min_r)
        elif dark_ratio <= 0.55:
            ratio_score = 1.0
        else:
            ratio_score = max(0.35, 1.0 - (dark_ratio - 0.55) * 1.5)

        vertical_score = float(np.clip(vertical_span / 0.65, 0.0, 1.0))
        raw_open_score = (0.45 * ratio_score + 0.55 * vertical_score) * (
            0.30 + 0.70 * contrast_factor
        )
        return float(np.clip(raw_open_score, 0.0, 1.0)), binary_inv

    def detect_eyes_and_score(
        self, face_roi_gray: np.ndarray, orientation: str
    ) -> Tuple[float, List[Tuple[int, int, int, int]]]:
        """Tính điểm mở mắt dự phòng bằng Haar Eye + Otsu khi không có MediaPipe."""
        fh, fw = face_roi_gray.shape[:2]
        y_start = int(fh * config.EYE_REGION_Y_START)
        y_end = max(y_start + 8, int(fh * config.EYE_REGION_Y_END))
        upper_face = face_roi_gray[y_start:y_end, :]

        eye_boxes: List[Tuple[int, int, int, int]] = []
        if not self.eye_cascade.empty():
            eyes_raw = self.eye_cascade.detectMultiScale(
                upper_face,
                scaleFactor=1.08,
                minNeighbors=4,
                minSize=(max(10, fw // 10), max(8, fh // 12)),
                maxSize=(max(12, fw // 2), max(10, fh // 2)),
            )
            if len(eyes_raw) > 0:
                eyes_sorted = sorted(eyes_raw, key=lambda b: b[2] * b[3], reverse=True)[:2]
                eyes_sorted = sorted(eyes_sorted, key=lambda b: b[0])
                for ex, ey, ew, eh in eyes_sorted:
                    eye_boxes.append((int(ex), int(ey + y_start), int(ew), int(eh)))

        scores: List[float] = []
        if eye_boxes:
            for ex, ey, ew, eh in eye_boxes:
                score, _ = self.segment_eye_otsu(face_roi_gray[ey : ey + eh, ex : ex + ew])
                scores.append(score)
        else:
            eye_y1 = int(fh * 0.27)
            eye_y2 = max(eye_y1 + 6, int(fh * 0.44))
            for patch in (
                face_roi_gray[eye_y1:eye_y2, int(fw * 0.16) : int(fw * 0.44)],
                face_roi_gray[eye_y1:eye_y2, int(fw * 0.56) : int(fw * 0.84)],
            ):
                if patch.size > 0:
                    score, _ = self.segment_eye_otsu(patch)
                    scores.append(score)

        eye_open_score = float(np.mean(scores)) if scores else config.DEFAULT_EYE_OPEN_SCORE
        if orientation != "frontal":
            eye_open_score = float(np.clip(max(eye_open_score, 0.50), 0.0, 1.0))
        return eye_open_score, eye_boxes

    @staticmethod
    def estimate_6_landmarks(
        bbox: Tuple[int, int, int, int],
        eye_boxes: List[Tuple[int, int, int, int]],
        orientation: str = "frontal",
    ) -> np.ndarray:
        """Ước lượng 6 điểm mốc 2D dự phòng khi chạy fallback Haar."""
        x, y, w, h = bbox
        left_eye_outer = np.array([x + 0.25 * w, y + 0.36 * h], dtype=np.float64)
        right_eye_outer = np.array([x + 0.75 * w, y + 0.36 * h], dtype=np.float64)
        nose_tip = np.array([x + 0.50 * w, y + 0.58 * h], dtype=np.float64)
        chin = np.array([x + 0.50 * w, y + 0.94 * h], dtype=np.float64)
        left_mouth = np.array([x + 0.34 * w, y + 0.76 * h], dtype=np.float64)
        right_mouth = np.array([x + 0.66 * w, y + 0.76 * h], dtype=np.float64)

        if orientation == "profile_left":
            nose_tip = np.array([x + 0.24 * w, y + 0.57 * h], dtype=np.float64)
            chin = np.array([x + 0.34 * w, y + 0.93 * h], dtype=np.float64)
            left_eye_outer = np.array([x + 0.26 * w, y + 0.36 * h], dtype=np.float64)
            right_eye_outer = np.array([x + 0.62 * w, y + 0.36 * h], dtype=np.float64)
            left_mouth = np.array([x + 0.24 * w, y + 0.76 * h], dtype=np.float64)
            right_mouth = np.array([x + 0.50 * w, y + 0.76 * h], dtype=np.float64)
        elif orientation == "profile_right":
            nose_tip = np.array([x + 0.76 * w, y + 0.57 * h], dtype=np.float64)
            chin = np.array([x + 0.66 * w, y + 0.93 * h], dtype=np.float64)
            left_eye_outer = np.array([x + 0.38 * w, y + 0.36 * h], dtype=np.float64)
            right_eye_outer = np.array([x + 0.74 * w, y + 0.36 * h], dtype=np.float64)
            left_mouth = np.array([x + 0.50 * w, y + 0.76 * h], dtype=np.float64)
            right_mouth = np.array([x + 0.76 * w, y + 0.76 * h], dtype=np.float64)

        return np.vstack(
            [nose_tip, chin, left_eye_outer, right_eye_outer, left_mouth, right_mouth]
        ).astype(np.float64)

    # === [SECTION 3.6]: HÀM TỔNG HỢP PHÁT HIỆN KHUÔN MẶT (YUNET + MEDIAPIPE) ===
    def _detect_with_haar_fallback(self, enhanced_gray: np.ndarray) -> List[FaceDetection]:
        """Fallback Haar Cascade khi chưa có tệp mô hình YuNet."""
        img_h, img_w = enhanced_gray.shape[:2]
        candidates: List[Tuple[Tuple[int, int, int, int], str, float]] = []
        if not self.frontal_cascade.empty():
            faces = self.frontal_cascade.detectMultiScale(
                enhanced_gray,
                scaleFactor=self.scale_factor,
                minNeighbors=self.min_neighbors,
                minSize=self.min_size,
            )
            for x, y, w, h in faces:
                candidates.append(((int(x), int(y), int(w), int(h)), "frontal", 0.90))

        kept = self.non_max_suppression(candidates)
        results: List[FaceDetection] = []
        for (x, y, w, h), orient, conf in kept:
            x1 = max(0, min(x, img_w - 1))
            y1 = max(0, min(y, img_h - 1))
            w1 = max(1, min(w, img_w - x1))
            h1 = max(1, min(h, img_h - y1))
            roi = enhanced_gray[y1 : y1 + h1, x1 : x1 + w1]
            eye_score, eye_boxes = self.detect_eyes_and_score(roi, orient)
            lm6 = self.estimate_6_landmarks((x1, y1, w1, h1), eye_boxes, orient)
            results.append(
                FaceDetection(
                    bbox=(x1, y1, w1, h1),
                    orientation=orient,
                    confidence=conf,
                    eye_open_score=eye_score,
                    eye_boxes=eye_boxes,
                    landmarks_2d=lm6,
                    face_roi_gray=roi.copy(),
                )
            )
        results.sort(key=lambda d: (d.bbox[0], d.bbox[1]))
        return results

    def detect(
        self,
        enhanced_gray: np.ndarray,
        image_bgr: Optional[np.ndarray] = None,
    ) -> List[FaceDetection]:
        """
        Phát hiện khuôn mặt bằng YuNet trên ảnh màu BGR (nếu có) và trích xuất
        6 điểm mốc 2D thật + EAR bằng MediaPipe Face Landmarker.
        """
        if self._yunet is None:
            return self._detect_with_haar_fallback(enhanced_gray)

        color_img = (
            image_bgr
            if image_bgr is not None and image_bgr.ndim == 3
            else cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR)
        )
        img_h, img_w = color_img.shape[:2]

        if self._yunet_input_size != (img_w, img_h):
            self._yunet.setInputSize((img_w, img_h))
            self._yunet_input_size = (img_w, img_h)

        _, faces = self._yunet.detect(color_img)
        if faces is None or len(faces) == 0:
            return []

        results: List[FaceDetection] = []
        min_w, min_h = self.min_size

        for row in faces:
            x = int(round(float(row[0])))
            y = int(round(float(row[1])))
            w = int(round(float(row[2])))
            h = int(round(float(row[3])))
            conf = float(row[14])

            x1 = max(0, min(x, img_w - 1))
            y1 = max(0, min(y, img_h - 1))
            w1 = max(1, min(w, img_w - x1))
            h1 = max(1, min(h, img_h - y1))
            if w1 < min_w // 2 or h1 < min_h // 2:
                continue

            bbox = (x1, y1, w1, h1)
            face_roi_gray = enhanced_gray[y1 : y1 + h1, x1 : x1 + w1]

            # Ưu tiên lấy 6 điểm mốc thật + EAR từ MediaPipe Face Landmarker
            mp_out = self._extract_mediapipe_landmarks_and_ear(color_img, bbox)
            if mp_out is not None:
                landmarks_2d, eye_open_score = mp_out
                orientation = self._infer_orientation(landmarks_2d)
                eye_boxes: List[Tuple[int, int, int, int]] = []
            else:
                # Dự phòng bằng 5 điểm mốc thật của YuNet + Otsu mắt
                landmarks_2d = self._landmarks_6_from_yunet_5(bbox, row)
                orientation = self._infer_orientation(landmarks_2d)
                eye_open_score, eye_boxes = self.detect_eyes_and_score(face_roi_gray, orientation)

            results.append(
                FaceDetection(
                    bbox=bbox,
                    orientation=orientation,
                    confidence=conf,
                    eye_open_score=eye_open_score,
                    eye_boxes=eye_boxes,
                    landmarks_2d=landmarks_2d,
                    face_roi_gray=face_roi_gray.copy(),
                )
            )

        # Sắp xếp từ trái sang phải để đánh số nhất quán
        results.sort(key=lambda d: (d.bbox[0], d.bbox[1]))
        return results