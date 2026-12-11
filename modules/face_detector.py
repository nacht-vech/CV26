"""
Module phát hiện khuôn mặt và đặc trưng hình học mắt:
- Phát hiện khuôn mặt bằng Haar Cascade kết hợp chính diện (Frontal) và nghiêng trái/phải (Profile)
- Loại bỏ khung trùng lặp bằng Non-Maximum Suppression (NMS)
- Phân đoạn vùng mắt bằng Otsu Thresholding để tính chỉ số mở mắt eye_open_score
- Ước lượng 6 điểm mốc khuôn mặt 2D phục vụ thuật toán solvePnP
"""

from dataclasses import dataclass, field
from typing import List, Tuple
import cv2
import numpy as np

import config


# === [SECTION 3.1]: ĐỊNH NGHĨA CẤU TRÚC DỮ LIỆU PHÁT HIỆN KHUÔN MẶT ===
@dataclass
class FaceDetection:
    """Thông tin chi tiết một khuôn mặt phát hiện được trong khung hình."""

    bbox: Tuple[int, int, int, int]                 # (x, y, w, h)
    orientation: str                                # "frontal", "profile_left", "profile_right"
    confidence: float                               # Độ tin cậy ước lượng [0..1]
    eye_open_score: float                           # Chỉ số mở mắt từ Otsu [0..1]
    eye_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    landmarks_2d: np.ndarray = field(default_factory=lambda: np.zeros((6, 2), dtype=np.float64))
    face_roi_gray: np.ndarray = field(default_factory=lambda: np.zeros((1, 1), dtype=np.uint8))


# === [SECTION 3.2]: KHỞI TẠO BỘ PHÁT HIỆN HAAR CASCADE (FRONTAL + PROFILE + EYE) ===
class FaceDetector:
    """Phát hiện khuôn mặt đa hướng, phân đoạn mắt Otsu và ước lượng 6 điểm mốc 2D."""

    def __init__(
        self,
        frontal_cascade_path: str = config.HAAR_FRONTAL_FACE_PATH,
        profile_cascade_path: str = config.HAAR_PROFILE_FACE_PATH,
        eye_cascade_path: str = config.HAAR_EYE_PATH,
        scale_factor: float = config.FACE_SCALE_FACTOR,
        min_neighbors: int = config.FACE_MIN_NEIGHBORS,
        min_size: Tuple[int, int] = config.FACE_MIN_SIZE,
        nms_iou_threshold: float = config.NMS_IOU_THRESHOLD,
    ) -> None:
        self.frontal_cascade = cv2.CascadeClassifier(frontal_cascade_path)
        self.profile_cascade = cv2.CascadeClassifier(profile_cascade_path)
        self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)

        if self.frontal_cascade.empty():
            raise RuntimeError(f"Không thể nạp Haar Cascade frontal: {frontal_cascade_path}")
        if self.profile_cascade.empty():
            raise RuntimeError(f"Không thể nạp Haar Cascade profile: {profile_cascade_path}")
        if self.eye_cascade.empty():
            raise RuntimeError(f"Không thể nạp Haar Cascade eye: {eye_cascade_path}")

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.nms_iou_threshold = nms_iou_threshold

    # === [SECTION 3.3]: LOẠI BỎ KHUNG TRÙNG LẶP (NON-MAXIMUM SUPPRESSION) ===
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
        """Hợp nhất các phát hiện frontal/profile bị chồng lấn, ưu tiên frontal và độ tin cậy cao."""
        if not candidates:
            return []

        # Ưu tiên khuôn mặt chính diện (frontal) trước, sau đó đến độ tin cậy và diện tích
        sorted_candidates = sorted(
            candidates,
            key=lambda item: (
                1 if item[1] == "frontal" else 0,
                item[2],
                item[0][2] * item[0][3],
            ),
            reverse=True,
        )

        kept: List[Tuple[Tuple[int, int, int, int], str, float]] = []
        for cand in sorted_candidates:
            box_c = cand[0]
            overlapped = any(
                self._compute_iou(box_c, kept_item[0]) >= self.nms_iou_threshold
                for kept_item in kept
            )
            if not overlapped:
                kept.append(cand)
        return kept

    # === [SECTION 3.4]: PHÁT HIỆN KHUÔN MẶT CHÍNH DIỆN VÀ NGHIÊNG (FRONTAL + PROFILE) ===
    def _detect_raw_faces(
        self, gray_image: np.ndarray
    ) -> List[Tuple[Tuple[int, int, int, int], str, float]]:
        """Chạy song song Haar frontal, profile trái và profile phải (qua ảnh lật ngang)."""
        img_h, img_w = gray_image.shape[:2]
        candidates: List[Tuple[Tuple[int, int, int, int], str, float]] = []

        # 1. Phát hiện khuôn mặt chính diện (Frontal)
        frontal_faces = self.frontal_cascade.detectMultiScale(
            gray_image,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )
        for x, y, w, h in frontal_faces:
            candidates.append(((int(x), int(y), int(w), int(h)), "frontal", 0.92))

        # 2. Phát hiện khuôn mặt nghiêng trái (Profile Left)
        profile_left = self.profile_cascade.detectMultiScale(
            gray_image,
            scaleFactor=self.scale_factor,
            minNeighbors=config.PROFILE_MIN_NEIGHBORS,
            minSize=self.min_size,
        )
        for x, y, w, h in profile_left:
            candidates.append(((int(x), int(y), int(w), int(h)), "profile_left", 0.78))

        # 3. Lật ngang ảnh để phát hiện khuôn mặt nghiêng phải (Profile Right)
        flipped = cv2.flip(gray_image, 1)
        profile_right = self.profile_cascade.detectMultiScale(
            flipped,
            scaleFactor=self.scale_factor,
            minNeighbors=config.PROFILE_MIN_NEIGHBORS,
            minSize=self.min_size,
        )
        for fx, y, w, h in profile_right:
            orig_x = max(0, img_w - int(fx) - int(w))
            candidates.append(((orig_x, int(y), int(w), int(h)), "profile_right", 0.78))

        # Giới hạn biên khung hình an toàn
        clamped: List[Tuple[Tuple[int, int, int, int], str, float]] = []
        for (x, y, w, h), orient, conf in candidates:
            x1 = max(0, min(x, img_w - 1))
            y1 = max(0, min(y, img_h - 1))
            w1 = max(1, min(w, img_w - x1))
            h1 = max(1, min(h, img_h - y1))
            clamped.append(((x1, y1, w1, h1), orient, conf))

        return self.non_max_suppression(clamped)

    # === [SECTION 3.5]: PHÂN ĐOẠN MẮT BẰNG OTSU THRESHOLDING VÀ TÍNH EYE_OPEN_SCORE ===
    @staticmethod
    def segment_eye_otsu(eye_roi_gray: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Phân đoạn vùng mắt bằng thuật toán Otsu Thresholding (THRESH_BINARY_INV + THRESH_OTSU)
        và tính chỉ số mở mắt [0.0 .. 1.0] dựa trên tỷ lệ điểm ảnh tối (đồng tử/mống mắt)
        cùng độ trải theo phương đứng của vùng tối.
        """
        if eye_roi_gray is None or eye_roi_gray.size == 0 or eye_roi_gray.shape[0] < 4 or eye_roi_gray.shape[1] < 4:
            return config.DEFAULT_EYE_OPEN_SCORE, np.zeros((1, 1), dtype=np.uint8)

        # Cắt bỏ viền ngoài 15% để giảm nhiễu lông mày và vùng da biên
        eh, ew = eye_roi_gray.shape[:2]
        y1, y2 = int(eh * 0.15), max(int(eh * 0.85), int(eh * 0.15) + 2)
        x1, x2 = int(ew * 0.12), max(int(ew * 0.88), int(ew * 0.12) + 2)
        inner = eye_roi_gray[y1:y2, x1:x2]

        blurred_eye = cv2.GaussianBlur(inner, (3, 3), 0)
        # Kiểm tra độ tương phản nội tại: mắt nhắm/da đồng nhất có độ lệch chuẩn thấp
        eye_std = float(np.std(blurred_eye))
        otsu_thresh, binary_inv = cv2.threshold(
            blurred_eye, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # Chỉ giữ những điểm tối rõ rệt so với mức nền để tránh Otsu khuếch đại nhiễu đồng nhất
        contrast_factor = float(np.clip((eye_std - 5.0) / 25.0, 0.0, 1.0))

        dark_pixels = binary_inv > 0
        dark_ratio = float(np.mean(dark_pixels))

        # Tính độ trải theo chiều dọc của vùng tối (mắt mở có mống mắt tròn -> trải dọc lớn;
        # mắt nhắm chỉ là một khe ngang mảnh -> trải dọc nhỏ)
        row_dark_counts = np.sum(dark_pixels, axis=1)
        active_rows = np.where(row_dark_counts >= max(1, inner.shape[1] * 0.12))[0]
        if len(active_rows) > 0:
            vertical_span = float((active_rows[-1] - active_rows[0] + 1) / max(inner.shape[0], 1))
        else:
            vertical_span = 0.0

        # Chuẩn hóa tỷ lệ điểm ảnh tối về khoảng [0, 1]
        min_r = config.EYE_OPEN_MIN_DARK_RATIO
        max_r = config.EYE_OPEN_MAX_DARK_RATIO
        if dark_ratio <= min_r:
            ratio_score = 0.0
        elif dark_ratio <= max_r:
            ratio_score = (dark_ratio - min_r) / (max_r - min_r)
        elif dark_ratio <= 0.55:
            ratio_score = 1.0
        else:
            # Quá tối (bóng đổ dày) giảm nhẹ độ tin cậy mở mắt
            ratio_score = max(0.35, 1.0 - (dark_ratio - 0.55) * 1.5)

        vertical_score = float(np.clip(vertical_span / 0.65, 0.0, 1.0))

        # Kết hợp độ tương phản vùng mắt, tỷ lệ đồng tử tối và độ mở theo trục dọc
        raw_open_score = (0.45 * ratio_score + 0.55 * vertical_score) * (0.30 + 0.70 * contrast_factor)
        eye_open_score = float(np.clip(raw_open_score, 0.0, 1.0))
        return eye_open_score, binary_inv

    def detect_eyes_and_score(
        self, face_roi_gray: np.ndarray, orientation: str
    ) -> Tuple[float, List[Tuple[int, int, int, int]]]:
        """Tìm vùng mắt trong nửa trên khuôn mặt và tính điểm mở mắt trung bình bằng Otsu."""
        fh, fw = face_roi_gray.shape[:2]
        y_start = int(fh * config.EYE_REGION_Y_START)
        y_end = max(y_start + 8, int(fh * config.EYE_REGION_Y_END))
        upper_face = face_roi_gray[y_start:y_end, :]

        eyes_raw = self.eye_cascade.detectMultiScale(
            upper_face,
            scaleFactor=1.08,
            minNeighbors=4,
            minSize=(max(10, fw // 10), max(8, fh // 12)),
            maxSize=(fw // 2, fh // 2),
        )

        # Sắp xếp mắt từ trái sang phải, lấy tối đa 2 vùng mắt rõ nhất
        eye_boxes: List[Tuple[int, int, int, int]] = []
        if len(eyes_raw) > 0:
            eyes_sorted = sorted(eyes_raw, key=lambda b: b[2] * b[3], reverse=True)[:2]
            eyes_sorted = sorted(eyes_sorted, key=lambda b: b[0])
            for ex, ey, ew, eh in eyes_sorted:
                eye_boxes.append((int(ex), int(ey + y_start), int(ew), int(eh)))

        scores: List[float] = []
        if eye_boxes:
            for ex, ey, ew, eh in eye_boxes:
                eye_patch = face_roi_gray[ey : ey + eh, ex : ex + ew]
                score, _ = self.segment_eye_otsu(eye_patch)
                scores.append(score)
        else:
            # Nếu Haar Eye không phát hiện được (đeo kính/góc nghiêng), trích vùng giải phẫu mắt
            eye_y1 = int(fh * 0.27)
            eye_y2 = max(eye_y1 + 6, int(fh * 0.44))
            left_patch = face_roi_gray[eye_y1:eye_y2, int(fw * 0.16) : int(fw * 0.44)]
            right_patch = face_roi_gray[eye_y1:eye_y2, int(fw * 0.56) : int(fw * 0.84)]
            for patch in (left_patch, right_patch):
                if patch.size > 0:
                    score, _ = self.segment_eye_otsu(patch)
                    scores.append(score)

        eye_open_score = float(np.mean(scores)) if scores else config.DEFAULT_EYE_OPEN_SCORE
        if orientation != "frontal":
            # Với mặt nghiêng, một mắt bị khuất nên tránh phạt quá mạnh
            eye_open_score = float(np.clip(max(eye_open_score, 0.50), 0.0, 1.0))

        return eye_open_score, eye_boxes

    # === [SECTION 3.6]: ƯỚC LƯỢNG 6 ĐIỂM MỐC KHUÔN MẶT 2D (6-POINT LANDMARKS) ===
    @staticmethod
    def estimate_6_landmarks(
        bbox: Tuple[int, int, int, int],
        eye_boxes: List[Tuple[int, int, int, int]],
        orientation: str = "frontal",
    ) -> np.ndarray:
        """
        Ước lượng 6 điểm mốc 2D tương ứng mô hình 3D (config.MODEL_POINTS_3D):
        0: Đỉnh mũi, 1: Cằm, 2: Khóe ngoài mắt trái, 3: Khóe ngoài mắt phải,
        4: Khóe miệng trái, 5: Khóe miệng phải.
        """
        x, y, w, h = bbox

        # Tọa độ mặc định dựa trên tỷ lệ nhân trắc học khuôn mặt chính diện
        left_eye_outer = np.array([x + 0.25 * w, y + 0.36 * h], dtype=np.float64)
        right_eye_outer = np.array([x + 0.75 * w, y + 0.36 * h], dtype=np.float64)
        nose_tip = np.array([x + 0.50 * w, y + 0.58 * h], dtype=np.float64)
        chin = np.array([x + 0.50 * w, y + 0.94 * h], dtype=np.float64)
        left_mouth = np.array([x + 0.34 * w, y + 0.76 * h], dtype=np.float64)
        right_mouth = np.array([x + 0.66 * w, y + 0.76 * h], dtype=np.float64)

        # Tinh chỉnh vị trí mắt và độ nghiêng (Roll) nếu phát hiện được đủ 2 mắt
        if len(eye_boxes) >= 2 and orientation == "frontal":
            ex1, ey1, ew1, eh1 = eye_boxes[0]
            ex2, ey2, ew2, eh2 = eye_boxes[1]
            c1 = np.array([x + ex1 + 0.5 * ew1, y + ey1 + 0.5 * eh1], dtype=np.float64)
            c2 = np.array([x + ex2 + 0.5 * ew2, y + ey2 + 0.5 * eh2], dtype=np.float64)

            # Kiểm tra khoảng cách hai mắt hợp lý để tránh nhiễu
            eye_dx = c2[0] - c1[0]
            if eye_dx > 0.18 * w:
                left_eye_outer = np.array([x + ex1 + 0.15 * ew1, c1[1]], dtype=np.float64)
                right_eye_outer = np.array([x + ex2 + 0.85 * ew2, c2[1]], dtype=np.float64)

                # Tính độ nghiêng đường nối hai mắt để xoay nhẹ mũi, miệng, cằm đồng bộ
                mid_eye = 0.5 * (c1 + c2)
                angle = np.arctan2(c2[1] - c1[1], eye_dx)
                cos_a, sin_a = float(np.cos(angle)), float(np.sin(angle))
                rot_2d = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)

                nose_tip = mid_eye + rot_2d @ np.array([0.0, 0.22 * h])
                chin = mid_eye + rot_2d @ np.array([0.0, 0.57 * h])
                left_mouth = mid_eye + rot_2d @ np.array([-0.16 * w, 0.40 * h])
                right_mouth = mid_eye + rot_2d @ np.array([0.16 * w, 0.40 * h])

        # Điều chỉnh phối cảnh cho khuôn mặt nghiêng trái/phải để solvePnP suy ra góc Yaw lớn
        elif orientation == "profile_left":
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

    # === [SECTION 3.7]: HÀM TỔNG HỢP PHÁT HIỆN KHUÔN MẶT ===
    def detect(self, enhanced_gray: np.ndarray) -> List[FaceDetection]:
        """Phát hiện toàn bộ khuôn mặt, phân đoạn mắt Otsu và ước lượng 6 điểm mốc 2D."""
        raw_faces = self._detect_raw_faces(enhanced_gray)
        results: List[FaceDetection] = []

        for bbox, orientation, confidence in raw_faces:
            x, y, w, h = bbox
            face_roi = enhanced_gray[y : y + h, x : x + w]
            eye_open_score, eye_boxes = self.detect_eyes_and_score(face_roi, orientation)
            landmarks_2d = self.estimate_6_landmarks(bbox, eye_boxes, orientation)

            results.append(
                FaceDetection(
                    bbox=bbox,
                    orientation=orientation,
                    confidence=confidence,
                    eye_open_score=eye_open_score,
                    eye_boxes=eye_boxes,
                    landmarks_2d=landmarks_2d,
                    face_roi_gray=face_roi.copy(),
                )
            )

        # Sắp xếp khuôn mặt từ trái sang phải giúp đánh số sinh viên nhất quán
        results.sort(key=lambda d: (d.bbox[0], d.bbox[1]))
        return results
