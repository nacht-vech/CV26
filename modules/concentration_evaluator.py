"""
Module đánh giá mức độ tập trung của sinh viên và tổng hợp trạng thái lớp học:
- Chấm điểm tập trung theo thang 0 - 100% dựa trên Yaw, Pitch, Roll và eye_open_score
- Làm mượt điểm số theo thời gian bằng cửa sổ trượt 5 khung hình (Sliding Window)
- Phân lớp 4 trạng thái (Gục đầu/Buồn ngủ, Mất tập trung, Tập trung, Tập trung cao)
  bằng đồng thời Luật chuyên gia (Rule-based) và mô hình học máy RBF-SVM (cv2.ml.SVM)
- Tổng hợp chỉ số tập trung toàn lớp học
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple
import cv2
import numpy as np

import config


# === [SECTION 6.1]: ĐỊNH NGHĨA CẤU TRÚC KẾT QUẢ ĐÁNH GIÁ VÀ TỔNG HỢP LỚP HỌC ===
@dataclass
class StudentEvaluation:
    """Kết quả đánh giá mức độ tập trung của một sinh viên tại một khung hình."""

    student_key: str
    raw_score: float
    smoothed_score: float
    window_count: int
    rule_state_id: int
    rule_state_label: str
    svm_state_id: int
    svm_state_label: str
    final_state_id: int
    final_state_label: str
    final_state_ascii: str
    color_bgr: Tuple[int, int, int]


@dataclass
class ClassroomSummary:
    """Báo cáo tổng hợp mức độ tập trung của toàn bộ sinh viên trong lớp học."""

    total_students: int
    average_score: float
    focused_ratio: float
    state_counts: Dict[str, int] = field(default_factory=dict)
    state_percentages: Dict[str, float] = field(default_factory=dict)
    alert_students: List[str] = field(default_factory=list)
    overall_status: str = "Chưa phát hiện sinh viên"


# === [SECTION 6.2]: KHỞI TẠO BỘ ĐÁNH GIÁ TẬP TRUNG VÀ HUẤN LUYỆN RBF-SVM ===
class ConcentrationEvaluator:
    """Đánh giá điểm tập trung 0-100%, làm mượt 5 khung hình và phân lớp 4 trạng thái."""

    def __init__(
        self,
        window_size: int = config.SMOOTHING_WINDOW_SIZE,
        auto_train_svm: bool = True,
    ) -> None:
        self.window_size = max(1, int(window_size))
        self._score_windows: Dict[str, Deque[float]] = {}
        self._rbf_svm: Optional[cv2.ml.SVM] = None

        if auto_train_svm:
            X_train, y_train = self.generate_synthetic_dataset(samples_per_class=120, seed=42)
            self.train_rbf_svm(X_train, y_train)

    # === [SECTION 6.3]: TÍNH ĐIỂM TẬP TRUNG THÔ (0 - 100%) ===
    @staticmethod
    def compute_raw_score(
        yaw: float, pitch: float, roll: float, eye_open_score: float
    ) -> float:
        """
        Tính điểm tập trung tức thời theo thang 0 - 100%:
        S = w_yaw * S_yaw + w_pitch * S_pitch + w_roll * S_roll + w_eye * S_eye
        """
        abs_yaw = abs(float(yaw))
        abs_roll = abs(float(roll))
        pitch_f = float(pitch)
        eye_f = float(np.clip(eye_open_score, 0.0, 1.0))

        # 1. Điểm thành phần góc ngang Yaw (nhìn thẳng bảng đạt điểm tối đa)
        if abs_yaw <= config.YAW_HIGH_FOCUS:
            s_yaw = 100.0 - (abs_yaw / config.YAW_HIGH_FOCUS) * 10.0
        elif abs_yaw < config.YAW_MAX_PENALTY:
            s_yaw = 90.0 * (
                1.0 - (abs_yaw - config.YAW_HIGH_FOCUS) / (config.YAW_MAX_PENALTY - config.YAW_HIGH_FOCUS)
            )
        else:
            s_yaw = 0.0

        # 2. Điểm thành phần góc dọc Pitch (phạt nặng hơn khi cúi sâu gục đầu)
        if pitch_f < 0.0:
            abs_p = abs(pitch_f)
            if abs_p <= config.PITCH_HIGH_FOCUS:
                s_pitch = 100.0 - (abs_p / config.PITCH_HIGH_FOCUS) * 12.0
            elif abs_p < abs(config.PITCH_DROWSY_DOWN) * 1.6:
                s_pitch = 88.0 * (
                    1.0 - (abs_p - config.PITCH_HIGH_FOCUS) / (abs(config.PITCH_DROWSY_DOWN) * 1.6 - config.PITCH_HIGH_FOCUS)
                )
            else:
                s_pitch = 0.0
        else:
            if pitch_f <= config.PITCH_HIGH_FOCUS:
                s_pitch = 100.0 - (pitch_f / config.PITCH_HIGH_FOCUS) * 10.0
            elif pitch_f < config.PITCH_MAX_PENALTY:
                s_pitch = 90.0 * (
                    1.0 - (pitch_f - config.PITCH_HIGH_FOCUS) / (config.PITCH_MAX_PENALTY - config.PITCH_HIGH_FOCUS)
                )
            else:
                s_pitch = 0.0

        # 3. Điểm thành phần góc nghiêng Roll
        if abs_roll <= config.ROLL_HIGH_FOCUS:
            s_roll = 100.0 - (abs_roll / config.ROLL_HIGH_FOCUS) * 10.0
        elif abs_roll < config.ROLL_MAX_PENALTY:
            s_roll = 90.0 * (
                1.0 - (abs_roll - config.ROLL_HIGH_FOCUS) / (config.ROLL_MAX_PENALTY - config.ROLL_HIGH_FOCUS)
            )
        else:
            s_roll = 0.0

        # 4. Điểm thành phần mở mắt Otsu
        s_eye = eye_f * 100.0

        score = (
            config.WEIGHT_YAW * s_yaw
            + config.WEIGHT_PITCH * s_pitch
            + config.WEIGHT_ROLL * s_roll
            + config.WEIGHT_EYE * s_eye
        )

        # Phạt bổ sung cho trường hợp buồn ngủ/gục đầu rõ rệt để điểm đồng nhất với trạng thái
        if pitch_f <= config.PITCH_DROWSY_DOWN and eye_f < 0.45:
            score = min(score, 32.0)
        elif eye_f < config.EYE_DROWSY_THRESHOLD:
            score = min(score, 34.0)

        return float(np.clip(score, 0.0, 100.0))

    # === [SECTION 6.4]: LÀM MƯỢT CỬA SỔ TRƯỢT 5 KHUNG HÌNH (SLIDING WINDOW) ===
    def smooth_score(self, student_key: str, raw_score: float) -> Tuple[float, int]:
        """Lưu điểm vào hàng đợi tối đa 5 khung hình gần nhất và trả về trung bình trượt."""
        if student_key not in self._score_windows:
            self._score_windows[student_key] = deque(maxlen=self.window_size)
        window = self._score_windows[student_key]
        window.append(float(raw_score))
        return float(np.mean(window)), len(window)

    def reset_history(self) -> None:
        """Xóa toàn bộ bộ đệm cửa sổ trượt của các sinh viên."""
        self._score_windows.clear()

    # === [SECTION 6.5]: PHÂN LỚP 4 TRẠNG THÁI BẰNG RULE-BASED ===
    @staticmethod
    def classify_rule_based(
        yaw: float, pitch: float, roll: float, eye_open_score: float, score: float
    ) -> Tuple[int, str]:
        """
        Phân lớp 4 trạng thái tập trung theo tập luật chuyên gia:
        0: Gục đầu/Buồn ngủ
        1: Mất tập trung
        2: Tập trung
        3: Tập trung cao
        """
        abs_yaw = abs(float(yaw))
        abs_roll = abs(float(roll))
        pitch_f = float(pitch)
        eye_f = float(eye_open_score)
        score_f = float(score)

        # Lớp 0: Gục đầu / Buồn ngủ
        if (
            pitch_f <= config.PITCH_DROWSY_DOWN
            or eye_f < config.EYE_DROWSY_THRESHOLD
            or (score_f < config.SCORE_DISTRACTED and (pitch_f < -12.0 or eye_f < 0.45))
        ):
            return 0, config.STATE_LABELS[0]

        # Lớp 1: Mất tập trung (quay ngang mạnh, ngước cao, nghiêng đầu lớn hoặc điểm < 60)
        if (
            abs_yaw > config.YAW_FOCUS
            or pitch_f > config.PITCH_DISTRACTED_UP
            or abs_roll > config.ROLL_MAX_PENALTY * 0.85
            or score_f < config.SCORE_FOCUS
        ):
            return 1, config.STATE_LABELS[1]

        # Lớp 3: Tập trung cao
        if (
            score_f >= config.SCORE_HIGH_FOCUS
            and abs_yaw <= config.YAW_HIGH_FOCUS
            and abs(pitch_f) <= config.PITCH_HIGH_FOCUS
            and eye_f >= 0.65
        ):
            return 3, config.STATE_LABELS[3]

        # Lớp 2: Tập trung
        return 2, config.STATE_LABELS[2]

    # === [SECTION 6.6]: PHÂN LỚP 4 TRẠNG THÁI BẰNG RBF-SVM (CV2.ML.SVM) ===
    @staticmethod
    def build_feature_vector(
        yaw: float, pitch: float, roll: float, eye_open_score: float, score: float
    ) -> np.ndarray:
        """Chuẩn hóa 5 đặc trưng tư thế + mắt + điểm tập trung về khoảng xấp xỉ [-1, 1] cho RBF-SVM."""
        return np.array(
            [
                abs(float(yaw)) / 60.0,
                float(pitch) / 45.0,
                abs(float(roll)) / 45.0,
                float(np.clip(eye_open_score, 0.0, 1.0)),
                float(score) / 100.0,
            ],
            dtype=np.float32,
        )

    @classmethod
    def generate_synthetic_dataset(
        cls, samples_per_class: int = 100, seed: int = 42
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Tạo tập dữ liệu chuẩn cân bằng 4 trạng thái tập trung để huấn luyện và đánh giá RBF-SVM.
        """
        rng = np.random.default_rng(seed)
        features: List[np.ndarray] = []
        labels: List[int] = []

        # Lớp 0: Gục đầu / Buồn ngủ (pitch âm sâu hoặc mắt nhắm)
        for i in range(samples_per_class):
            if i % 2 == 0:
                yaw = rng.uniform(-20.0, 20.0)
                pitch = rng.uniform(-42.0, -23.0)
                roll = rng.uniform(-18.0, 18.0)
                eye = rng.uniform(0.05, 0.42)
            else:
                yaw = rng.uniform(-18.0, 18.0)
                pitch = rng.uniform(-30.0, -5.0)
                roll = rng.uniform(-15.0, 15.0)
                eye = rng.uniform(0.05, 0.27)
            score = cls.compute_raw_score(yaw, pitch, roll, eye)
            features.append(cls.build_feature_vector(yaw, pitch, roll, eye, score))
            labels.append(0)

        # Lớp 1: Mất tập trung (quay trái/phải lớn hoặc ngước cao, mắt vẫn mở)
        for i in range(samples_per_class):
            if i % 3 != 2:
                sign = 1.0 if rng.random() > 0.5 else -1.0
                yaw = sign * rng.uniform(25.0, 52.0)
                pitch = rng.uniform(-14.0, 18.0)
                roll = rng.uniform(-22.0, 22.0)
            else:
                yaw = rng.uniform(-22.0, 22.0)
                pitch = rng.uniform(25.0, 42.0)
                roll = rng.uniform(-18.0, 18.0)
            eye = rng.uniform(0.45, 0.95)
            score = cls.compute_raw_score(yaw, pitch, roll, eye)
            features.append(cls.build_feature_vector(yaw, pitch, roll, eye, score))
            labels.append(1)

        # Lớp 2: Tập trung (góc quay/nghiêng vừa phải, mắt mở trung bình-tốt)
        for _ in range(samples_per_class):
            yaw = rng.choice([-1.0, 1.0]) * rng.uniform(12.5, 21.0)
            pitch = rng.uniform(-18.0, 18.0)
            roll = rng.uniform(-16.0, 16.0)
            eye = rng.uniform(0.50, 0.85)
            score = cls.compute_raw_score(yaw, pitch, roll, eye)
            # Giữ mẫu nằm trong vùng tập trung vừa (60..80)
            if score < config.SCORE_FOCUS:
                yaw *= 0.75
                eye = max(eye, 0.65)
                score = cls.compute_raw_score(yaw, pitch, roll, eye)
            features.append(cls.build_feature_vector(yaw, pitch, roll, eye, score))
            labels.append(2)

        # Lớp 3: Tập trung cao (nhìn thẳng, đầu cân bằng, mắt mở rõ)
        for _ in range(samples_per_class):
            yaw = rng.uniform(-10.5, 10.5)
            pitch = rng.uniform(-9.0, 9.0)
            roll = rng.uniform(-9.0, 9.0)
            eye = rng.uniform(0.70, 1.00)
            score = cls.compute_raw_score(yaw, pitch, roll, eye)
            features.append(cls.build_feature_vector(yaw, pitch, roll, eye, score))
            labels.append(3)

        return np.vstack(features).astype(np.float32), np.array(labels, dtype=np.int32)

    def train_rbf_svm(self, X: np.ndarray, y: np.ndarray) -> None:
        """Huấn luyện mô hình phân lớp 4 trạng thái bằng cv2.ml.SVM nhân RBF."""
        svm = cv2.ml.SVM_create()
        svm.setType(cv2.ml.SVM_C_SVC)
        svm.setKernel(cv2.ml.SVM_RBF)
        svm.setC(config.CONCENTRATION_SVM_C)
        svm.setGamma(config.CONCENTRATION_SVM_GAMMA)
        svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 3000, 1e-6))
        svm.train(X.astype(np.float32), cv2.ml.ROW_SAMPLE, y.astype(np.int32))
        self._rbf_svm = svm

    def classify_rbf_svm(
        self, yaw: float, pitch: float, roll: float, eye_open_score: float, score: float
    ) -> Tuple[int, str]:
        """Dự đoán trạng thái tập trung 4 lớp bằng RBF-SVM."""
        if self._rbf_svm is None:
            return self.classify_rule_based(yaw, pitch, roll, eye_open_score, score)
        feat = self.build_feature_vector(yaw, pitch, roll, eye_open_score, score).reshape(1, -1)
        _, pred = self._rbf_svm.predict(feat)
        cls_id = int(np.clip(int(pred[0, 0]), 0, 3))
        return cls_id, config.STATE_LABELS[cls_id]

    def predict_rbf_svm_batch(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán hàng loạt cho kiểm thử Ma trận nhầm lẫn 4x4."""
        if self._rbf_svm is None:
            raise RuntimeError("Mô hình RBF-SVM chưa được huấn luyện.")
        _, preds = self._rbf_svm.predict(X.astype(np.float32))
        return preds.ravel().astype(np.int32)

    # === [SECTION 6.7]: ĐÁNH GIÁ MỘT SINH VIÊN VÀ TỔNG HỢP LỚP HỌC ===
    def evaluate_student(
        self,
        student_key: str,
        yaw: float,
        pitch: float,
        roll: float,
        eye_open_score: float,
        classifier_mode: str = "hybrid",
    ) -> StudentEvaluation:
        """
        Đánh giá toàn diện một sinh viên:
        - Điểm thô (0-100%)
        - Điểm làm mượt cửa sổ trượt 5 khung hình
        - Kết quả Rule-based và RBF-SVM
        - Trạng thái quyết định cuối cùng theo chế độ ("hybrid", "rule", "svm")
        """
        raw_score = self.compute_raw_score(yaw, pitch, roll, eye_open_score)
        smoothed_score, window_count = self.smooth_score(student_key, raw_score)

        rule_id, rule_label = self.classify_rule_based(
            yaw, pitch, roll, eye_open_score, smoothed_score
        )
        svm_id, svm_label = self.classify_rbf_svm(
            yaw, pitch, roll, eye_open_score, smoothed_score
        )

        mode = classifier_mode.lower().strip()
        if mode == "rule":
            final_id = rule_id
        elif mode == "svm":
            final_id = svm_id
        else:
            # Chế độ hybrid: ưu tiên cảnh báo an toàn nếu Rule phát hiện gục đầu/mất tập trung rõ,
            # ngược lại dùng RBF-SVM giúp ranh giới quyết định mềm mại hơn
            if rule_id == 0:
                final_id = 0
            else:
                final_id = svm_id

        return StudentEvaluation(
            student_key=student_key,
            raw_score=round(raw_score, 2),
            smoothed_score=round(smoothed_score, 2),
            window_count=window_count,
            rule_state_id=rule_id,
            rule_state_label=rule_label,
            svm_state_id=svm_id,
            svm_state_label=svm_label,
            final_state_id=final_id,
            final_state_label=config.STATE_LABELS[final_id],
            final_state_ascii=config.STATE_LABELS_ASCII[final_id],
            color_bgr=config.STATE_COLORS_BGR[final_id],
        )

    @staticmethod
    def summarize_classroom(
        evaluations: List[StudentEvaluation],
        student_display_names: Optional[List[str]] = None,
    ) -> ClassroomSummary:
        """Tổng hợp chỉ số tập trung toàn lớp, phân bố 4 trạng thái và danh sách cần chú ý."""
        state_counts = {label: 0 for label in config.STATE_LABELS.values()}
        total = len(evaluations)

        if total == 0:
            return ClassroomSummary(
                total_students=0,
                average_score=0.0,
                focused_ratio=0.0,
                state_counts=state_counts,
                state_percentages={label: 0.0 for label in config.STATE_LABELS.values()},
                alert_students=[],
                overall_status="Chưa phát hiện sinh viên",
            )

        alert_students: List[str] = []
        scores: List[float] = []

        for idx, ev in enumerate(evaluations):
            state_counts[ev.final_state_label] = state_counts.get(ev.final_state_label, 0) + 1
            scores.append(ev.smoothed_score)
            if ev.final_state_id in (0, 1):
                name = (
                    student_display_names[idx]
                    if student_display_names and idx < len(student_display_names)
                    else ev.student_key
                )
                alert_students.append(f"{name} ({ev.final_state_label})")

        avg_score = float(np.mean(scores))
        focused_count = (
            state_counts[config.STATE_LABELS[2]] + state_counts[config.STATE_LABELS[3]]
        )
        focused_ratio = float(focused_count / total * 100.0)
        state_percentages = {
            label: round(count / total * 100.0, 1) for label, count in state_counts.items()
        }

        if avg_score >= config.SCORE_HIGH_FOCUS:
            overall = "Lớp học rất tập trung"
        elif avg_score >= config.SCORE_FOCUS:
            overall = "Lớp học tập trung ổn định"
        elif avg_score >= config.SCORE_DISTRACTED:
            overall = "Lớp học có dấu hiệu mất tập trung"
        else:
            overall = "Cảnh báo: Lớp học thiếu tập trung nghiêm trọng"

        return ClassroomSummary(
            total_students=total,
            average_score=round(avg_score, 2),
            focused_ratio=round(focused_ratio, 1),
            state_counts=state_counts,
            state_percentages=state_percentages,
            alert_students=alert_students,
            overall_status=overall,
        )
