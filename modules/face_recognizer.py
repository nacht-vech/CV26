"""
Module nhận diện khuôn mặt dựa trên đặc trưng cục bộ LBP lưới 8x8:
- Trích xuất đặc trưng Local Binary Patterns (LBP) lưới 8x8 hoàn toàn vector hóa bằng NumPy
- So khớp trực tiếp bằng khoảng cách Chi-squared
- Huấn luyện và phân loại khuôn mặt bằng cv2.ml.SVM và cv2.ml.KNearest
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import json
from pathlib import Path
import config


# === [SECTION 4.1]: BẢNG TRA CỨU LBP UNIFORM VÀ CẤU TRÚC KẾT QUẢ ===
def _build_uniform_lbp_lut() -> np.ndarray:
    """
    Xây dựng bảng tra cứu 256 phần tử cho Uniform LBP (Ojala et al.):
    - Các mã nhị phân 8-bit có tối đa 2 lần chuyển đổi vòng tròn (0->1 hoặc 1->0)
      được gán vào 58 bin riêng biệt (0..57).
    - Tất cả các mẫu không đồng nhất (non-uniform) gộp vào bin 58.
    Tổng cộng: 59 bin đặc trưng cho mỗi ô lưới.
    """
    lut = np.full(256, 58, dtype=np.uint8)
    uniform_idx = 0
    for code in range(256):
        transitions = 0
        for bit in range(8):
            b1 = (code >> bit) & 1
            b2 = (code >> ((bit + 1) % 8)) & 1
            if b1 != b2:
                transitions += 1
        if transitions <= 2:
            lut[code] = uniform_idx
            uniform_idx += 1
    return lut


UNIFORM_LBP_LUT = _build_uniform_lbp_lut()


@dataclass
class RecognitionResult:
    """Kết quả nhận diện danh tính một khuôn mặt."""

    student_id: str
    student_name: str
    confidence: float
    distance: float
    method: str
    is_known: bool
    class_scores: Dict[str, float] = field(default_factory=dict)


# === [SECTION 4.2]: TRÍCH XUẤT ĐẶC TRƯNG LBP LƯỚI 8x8 VECTOR HÓA ===
class FaceRecognizer:
    """Trích xuất vector đặc trưng LBP lưới 8x8 và nhận diện bằng Chi-squared, SVM, KNN."""

    def __init__(
        self,
        grid_x: int = config.LBP_GRID_X,
        grid_y: int = config.LBP_GRID_Y,
        roi_size: Tuple[int, int] = config.FACE_ROI_SIZE,
        use_uniform: bool = config.LBP_USE_UNIFORM,
        chi_threshold: float = config.CHI_SQUARED_THRESHOLD,
        knn_k: int = config.KNN_K,
    ) -> None:
        self.grid_x = grid_x
        self.grid_y = grid_y
        self.roi_size = roi_size
        self.use_uniform = use_uniform
        self.num_bins = 59 if use_uniform else 256
        self.feature_dim = self.grid_x * self.grid_y * self.num_bins
        self.chi_threshold = chi_threshold
        self.knn_k = knn_k

        # Kho dữ liệu sinh viên đã đăng ký
        self._student_names: Dict[str, str] = {}
        self._student_id_to_label: Dict[str, int] = {}
        self._label_to_student_id: Dict[int, str] = {}
        self._features: List[np.ndarray] = []
        self._labels: List[int] = []
        self._class_centroids: Dict[int, np.ndarray] = {}

        # Mô hình học máy OpenCV
        self._svm: Optional[cv2.ml.SVM] = None
        self._ovr_svms: Dict[int, cv2.ml.SVM] = {}
        self._knn: Optional[cv2.ml.KNearest] = None
        self._is_trained: bool = False

    @staticmethod
    def compute_lbp_image(face_gray: np.ndarray) -> np.ndarray:
        """
        Tính bản đồ mã LBP 8 lân cận (bán kính R=1) hoàn toàn vector hóa bằng NumPy.
        Không dùng vòng lặp theo từng điểm ảnh để tối ưu tốc độ khung hình (FPS).
        """
        if face_gray.ndim == 3:
            face_gray = cv2.cvtColor(face_gray, cv2.COLOR_BGR2GRAY)

        padded = np.pad(face_gray, pad_width=1, mode="edge")
        center = padded[1:-1, 1:-1]

        # 8 điểm lân cận theo chiều kim đồng hồ bắt đầu từ góc trên-trái
        lbp = np.zeros_like(center, dtype=np.uint8)
        lbp |= ((padded[0:-2, 0:-2] >= center).astype(np.uint8) << 7)
        lbp |= ((padded[0:-2, 1:-1] >= center).astype(np.uint8) << 6)
        lbp |= ((padded[0:-2, 2:] >= center).astype(np.uint8) << 5)
        lbp |= ((padded[1:-1, 2:] >= center).astype(np.uint8) << 4)
        lbp |= ((padded[2:, 2:] >= center).astype(np.uint8) << 3)
        lbp |= ((padded[2:, 1:-1] >= center).astype(np.uint8) << 2)
        lbp |= ((padded[2:, 0:-2] >= center).astype(np.uint8) << 1)
        lbp |= ((padded[1:-1, 0:-2] >= center).astype(np.uint8) << 0)
        return lbp

    def extract_lbp_histogram(self, face_roi_gray: np.ndarray) -> np.ndarray:
        """
        Chuẩn hóa ROI khuôn mặt về kích thước cố định, chia lưới 8x8 (64 ô),
        tính lược đồ tần suất LBP vector hóa trên từng ô, chuẩn hóa L1 từng ô
        và ghép nối thành vector đặc trưng 1 chiều float32.
        """
        if face_roi_gray is None or face_roi_gray.size == 0:
            raise ValueError("ROI khuôn mặt rỗng khi trích xuất đặc trưng LBP.")

        if face_roi_gray.ndim == 3:
            face_roi_gray = cv2.cvtColor(face_roi_gray, cv2.COLOR_BGR2GRAY)

        resized = cv2.resize(face_roi_gray, self.roi_size, interpolation=cv2.INTER_AREA)
        lbp_map = self.compute_lbp_image(resized)
        if self.use_uniform:
            lbp_map = UNIFORM_LBP_LUT[lbp_map]

        h, w = lbp_map.shape
        cell_h = h // self.grid_y
        cell_w = w // self.grid_x

        # Cắt vừa khít bội số lưới và biến đổi thành tensor (grid_y * grid_x, cell_h * cell_w)
        cropped = lbp_map[: cell_h * self.grid_y, : cell_w * self.grid_x]
        cells = (
            cropped.reshape(self.grid_y, cell_h, self.grid_x, cell_w)
            .transpose(0, 2, 1, 3)
            .reshape(self.grid_y * self.grid_x, cell_h * cell_w)
        )

        # Tính histogram đồng loạt cho cả 64 ô bằng đánh chỉ số tuyến tính + np.bincount
        num_cells = self.grid_y * self.grid_x
        offsets = (np.arange(num_cells, dtype=np.int32) * self.num_bins)[:, None]
        flat_indices = (cells.astype(np.int32) + offsets).ravel()
        hist_2d = np.bincount(
            flat_indices, minlength=num_cells * self.num_bins
        ).reshape(num_cells, self.num_bins).astype(np.float32)

        # Chuẩn hóa L1 từng ô lưới để bất biến theo kích thước vùng
        row_sums = hist_2d.sum(axis=1, keepdims=True) + config.CHI_SQUARED_EPS
        hist_2d /= row_sums
        return hist_2d.ravel().astype(np.float32)

    # === [SECTION 4.3]: TÍNH KHOẢNG CÁCH CHI-SQUARED ===
    @staticmethod
    def chi_squared_distance(hist1: np.ndarray, hist2: np.ndarray) -> float:
        """
        Khoảng cách Chi-squared giữa hai vector histogram LBP:
        d(h1, h2) = 0.5 * sum( (h1 - h2)^2 / (h1 + h2 + eps) )
        """
        h1 = hist1.astype(np.float64)
        h2 = hist2.astype(np.float64)
        denom = h1 + h2 + config.CHI_SQUARED_EPS
        return float(0.5 * np.sum(((h1 - h2) ** 2) / denom))

    # === [SECTION 4.4]: QUẢN LÝ DỮ LIỆU ĐĂNG KÝ SINH VIÊN (ENROLLMENT) ===
    def add_student_sample(
        self,
        student_id: str,
        student_name: str,
        face_roi_gray: np.ndarray,
        retrain: bool = True,
    ) -> int:
        """Thêm một mẫu khuôn mặt của sinh viên vào cơ sở dữ liệu và tùy chọn huấn luyện lại."""
        student_id = student_id.strip()
        student_name = student_name.strip() or student_id
        if not student_id:
            raise ValueError("Mã sinh viên không được để trống.")

        feature = self.extract_lbp_histogram(face_roi_gray)

        if student_id not in self._student_id_to_label:
            label = len(self._student_id_to_label)
            self._student_id_to_label[student_id] = label
            self._label_to_student_id[label] = student_id
        else:
            label = self._student_id_to_label[student_id]

        self._student_names[student_id] = student_name
        self._features.append(feature)
        self._labels.append(label)

        if retrain:
            self.train()

        return self.get_student_sample_count(student_id)

    def get_student_sample_count(self, student_id: str) -> int:
        """Đếm số ảnh mẫu đã đăng ký của một sinh viên."""
        if student_id not in self._student_id_to_label:
            return 0
        lbl = self._student_id_to_label[student_id]
        return sum(1 for y in self._labels if y == lbl)

    def list_enrolled_students(self) -> List[Dict[str, object]]:
        """Trả về danh sách sinh viên đã đăng ký kèm số mẫu."""
        students = []
        for sid, name in self._student_names.items():
            students.append(
                {
                    "student_id": sid,
                    "student_name": name,
                    "samples": self.get_student_sample_count(sid),
                }
            )
        return students

    def clear(self) -> None:
        """Xóa toàn bộ dữ liệu đăng ký và đặt lại các mô hình nhận diện."""
        self._student_names.clear()
        self._student_id_to_label.clear()
        self._label_to_student_id.clear()
        self._features.clear()
        self._labels.clear()
        self._class_centroids.clear()
        self._svm = None
        self._ovr_svms.clear()
        self._knn = None
        self._is_trained = False

    @property
    def enrolled_count(self) -> int:
        return len(self._student_names)

    @property
    def total_samples(self) -> int:
        return len(self._features)

    # === [SECTION 4.5]: HUẤN LUYỆN MÔ HÌNH CV2.ML.SVM VÀ CV2.ML.KNEAREST ===
    def train(self) -> bool:
        """
        Huấn luyện đồng thời:
        1. Tâm lớp (centroids) cho so khớp Chi-squared
        2. Bộ phân lớp cv2.ml.KNearest
        3. Bộ phân lớp cv2.ml.SVM (đa lớp + One-vs-Rest cho tính điểm xác suất/ROC-AUC)
        """
        if not self._features:
            self._is_trained = False
            return False

        X = np.vstack(self._features).astype(np.float32)
        y = np.array(self._labels, dtype=np.int32)
        unique_labels = sorted(set(self._labels))

        # 1. Tính tâm lớp trung bình cho Chi-squared
        self._class_centroids = {}
        for lbl in unique_labels:
            mask = y == lbl
            self._class_centroids[lbl] = np.mean(X[mask], axis=0).astype(np.float32)

        # 2. Huấn luyện cv2.ml.KNearest
        knn = cv2.ml.KNearest_create()
        knn.setDefaultK(min(self.knn_k, len(self._labels)))
        knn.setIsClassifier(True)
        knn.train(X, cv2.ml.ROW_SAMPLE, y)
        self._knn = knn

        # 3. Huấn luyện cv2.ml.SVM (cần tối thiểu 2 lớp phân biệt)
        self._ovr_svms.clear()
        if len(unique_labels) >= 2:
            svm = cv2.ml.SVM_create()
            svm.setType(cv2.ml.SVM_C_SVC)
            svm.setKernel(cv2.ml.SVM_LINEAR)
            svm.setC(config.SVM_C)
            svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 2000, 1e-6))
            svm.train(X, cv2.ml.ROW_SAMPLE, y)
            self._svm = svm

            # Huấn luyện thêm các SVM nhị phân One-vs-Rest để trích điểm biên tin cậy
            for lbl in unique_labels:
                binary_y = np.where(y == lbl, 1, -1).astype(np.int32)
                bin_svm = cv2.ml.SVM_create()
                bin_svm.setType(cv2.ml.SVM_C_SVC)
                bin_svm.setKernel(cv2.ml.SVM_LINEAR)
                bin_svm.setC(config.SVM_C)
                bin_svm.setTermCriteria(
                    (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 1500, 1e-6)
                )
                bin_svm.train(X, cv2.ml.ROW_SAMPLE, binary_y)
                self._ovr_svms[lbl] = bin_svm
        else:
            self._svm = None

        self._is_trained = True
        return True

    # === [SECTION 4.6]: NHẬN DIỆN KHUÔN MẶT (CHI-SQUARED / SVM / KNN) ===
    def _build_unknown_result(self, method: str, distance: float = 999.0) -> RecognitionResult:
        return RecognitionResult(
            student_id="UNKNOWN",
            student_name="Chưa đăng ký",
            confidence=0.0,
            distance=distance,
            method=method,
            is_known=False,
            class_scores={},
        )

    def predict_chi_squared(
        self, feature: np.ndarray, apply_threshold: bool = True
    ) -> RecognitionResult:
        """So khớp khuôn mặt dựa trên khoảng cách Chi-squared tới từng mẫu/tâm lớp."""
        if not self._class_centroids:
            return self._build_unknown_result("chi_squared")

        # Tính khoảng cách nhỏ nhất tới mẫu của từng lớp (kết hợp tâm lớp để ổn định)
        class_dists: Dict[int, float] = {}
        for lbl, centroid in self._class_centroids.items():
            d_cent = self.chi_squared_distance(feature, centroid)
            sample_dists = [
                self.chi_squared_distance(feature, f)
                for f, y_lbl in zip(self._features, self._labels)
                if y_lbl == lbl
            ]
            d_min = min(sample_dists) if sample_dists else d_cent
            class_dists[lbl] = 0.5 * d_cent + 0.5 * d_min

        best_lbl = min(class_dists, key=lambda k: class_dists[k])
        best_dist = class_dists[best_lbl]

        # Chuyển khoảng cách thành điểm tương đồng chuẩn hóa (0..1)
        scores_raw = {
            self._label_to_student_id[lbl]: float(np.exp(-dist / max(self.chi_threshold * 0.5, 1.0)))
            for lbl, dist in class_dists.items()
        }
        best_sid = self._label_to_student_id[best_lbl]
        confidence = scores_raw[best_sid]

        if apply_threshold and best_dist > self.chi_threshold:
            res = self._build_unknown_result("chi_squared", distance=best_dist)
            res.class_scores = scores_raw
            return res

        return RecognitionResult(
            student_id=best_sid,
            student_name=self._student_names[best_sid],
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            distance=float(best_dist),
            method="chi_squared",
            is_known=True,
            class_scores=scores_raw,
        )

    def predict_svm(
        self, feature: np.ndarray, apply_threshold: bool = True
    ) -> RecognitionResult:
        """Nhận diện khuôn mặt bằng bộ phân lớp cv2.ml.SVM đã huấn luyện."""
        if self._svm is None:
            return self.predict_chi_squared(feature, apply_threshold=apply_threshold)

        sample = feature.reshape(1, -1).astype(np.float32)
        _, pred_mat = self._svm.predict(sample)
        pred_lbl = int(pred_mat[0, 0])

        # Tính điểm biên xác suất cho từng lớp bằng các SVM One-vs-Rest
        raw_margins: Dict[int, float] = {}
        for lbl, bin_svm in self._ovr_svms.items():
            _, raw_out = bin_svm.predict(sample, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
            # Trong OpenCV SVM nhị phân với nhãn {+1, -1}, dấu raw_out cần đối chiếu chiều dự đoán
            _, cls_out = bin_svm.predict(sample)
            margin_val = float(raw_out[0, 0])
            # Đảm bảo dương khi thuộc lớp lbl (+1) và âm khi thuộc (-1)
            if (int(cls_out[0, 0]) == 1 and margin_val < 0) or (
                int(cls_out[0, 0]) == -1 and margin_val > 0
            ):
                margin_val = -margin_val
            raw_margins[lbl] = margin_val

        # Chuyển biên SVM thành phân phối xác suất softmax để phục vụ ROC-AUC & độ tin cậy
        labels_sorted = sorted(raw_margins.keys())
        margins_arr = np.array([raw_margins[l] for l in labels_sorted], dtype=np.float64)
        exp_scores = np.exp(np.clip(margins_arr - np.max(margins_arr), -20.0, 20.0))
        probs = exp_scores / np.sum(exp_scores)
        class_scores = {
            self._label_to_student_id[lbl]: float(prob)
            for lbl, prob in zip(labels_sorted, probs)
        }

        best_sid = self._label_to_student_id[pred_lbl]
        centroid_dist = self.chi_squared_distance(feature, self._class_centroids[pred_lbl])
        confidence = class_scores.get(best_sid, 0.5)

        if apply_threshold and centroid_dist > self.chi_threshold * 1.25:
            res = self._build_unknown_result("svm", distance=centroid_dist)
            res.class_scores = class_scores
            return res

        return RecognitionResult(
            student_id=best_sid,
            student_name=self._student_names[best_sid],
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            distance=float(centroid_dist),
            method="svm",
            is_known=True,
            class_scores=class_scores,
        )

    def predict_knn(
        self, feature: np.ndarray, apply_threshold: bool = True
    ) -> RecognitionResult:
        """Nhận diện khuôn mặt bằng bộ phân lớp cv2.ml.KNearest."""
        if self._knn is None:
            return self._build_unknown_result("knn")

        sample = feature.reshape(1, -1).astype(np.float32)
        k_use = min(self.knn_k, len(self._labels))
        _, results, neighbor_responses, dists = self._knn.findNearest(sample, k=k_use)
        pred_lbl = int(results[0, 0])

        # Tính điểm tin cậy theo trọng số nghịch đảo khoảng cách của k láng giềng
        votes: Dict[int, float] = {lbl: 0.0 for lbl in self._label_to_student_id}
        for n_lbl, dist in zip(neighbor_responses[0], dists[0]):
            votes[int(n_lbl)] += 1.0 / (float(dist) + 1e-6)
        total_vote = sum(votes.values()) + 1e-12
        class_scores = {
            self._label_to_student_id[lbl]: float(score / total_vote)
            for lbl, score in votes.items()
        }

        best_sid = self._label_to_student_id[pred_lbl]
        centroid_dist = self.chi_squared_distance(feature, self._class_centroids[pred_lbl])
        confidence = class_scores.get(best_sid, 0.0)

        if apply_threshold and centroid_dist > self.chi_threshold * 1.25:
            res = self._build_unknown_result("knn", distance=centroid_dist)
            res.class_scores = class_scores
            return res

        return RecognitionResult(
            student_id=best_sid,
            student_name=self._student_names[best_sid],
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            distance=float(centroid_dist),
            method="knn",
            is_known=True,
            class_scores=class_scores,
        )

    def recognize(
        self,
        face_roi_gray: np.ndarray,
        method: str = "auto",
        apply_threshold: bool = True,
    ) -> RecognitionResult:
        """
        Nhận diện sinh viên từ ảnh vùng khuôn mặt.
        method: "auto" (ưu tiên SVM nếu >= 2 lớp, ngược lại Chi-squared), "svm", "knn", "chi_squared".
        """
        if not self._is_trained:
            return self._build_unknown_result(method)

        feature = self.extract_lbp_histogram(face_roi_gray)
        method_norm = method.lower().strip()

        if method_norm == "auto":
            if self._svm is not None:
                return self.predict_svm(feature, apply_threshold=apply_threshold)
            return self.predict_chi_squared(feature, apply_threshold=apply_threshold)
        if method_norm == "svm":
            return self.predict_svm(feature, apply_threshold=apply_threshold)
        if method_norm == "knn":
            return self.predict_knn(feature, apply_threshold=apply_threshold)
        if method_norm in ("chi_squared", "chi2"):
            return self.predict_chi_squared(feature, apply_threshold=apply_threshold)

        raise ValueError(f"Phương pháp nhận diện không được hỗ trợ: {method}")
    
    def save_database(self, db_path: Path) -> None:
        """Lưu danh sách sinh viên và vector đặc trưng LBP ra file nén .npz."""
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "student_names": self._student_names,
            "student_id_to_label": self._student_id_to_label,
        }
        features_arr = (
            np.vstack(self._features).astype(np.float32)
            if self._features
            else np.empty((0, self.feature_dim), dtype=np.float32)
        )
        labels_arr = np.array(self._labels, dtype=np.int32)
        np.savez_compressed(
            db_path,
            features=features_arr,
            labels=labels_arr,
            meta_json=np.array(json.dumps(meta, ensure_ascii=False)),
        )

    def load_database(self, db_path: Path) -> bool:
        """Nạp lại dữ liệu sinh viên từ file .npz và tự huấn luyện lại SVM/KNN."""
        db_path = Path(db_path)
        if not db_path.exists():
            return False
        with np.load(db_path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"].item()))
            features_arr = data["features"]
            labels_arr = data["labels"]

        self.clear()
        self._student_names = dict(meta.get("student_names", {}))
        self._student_id_to_label = {
            k: int(v) for k, v in meta.get("student_id_to_label", {}).items()
        }
        self._label_to_student_id = {v: k for k, v in self._student_id_to_label.items()}
        self._features = [row.astype(np.float32) for row in features_arr]
        self._labels = [int(v) for v in labels_arr]
        if self._features:
            self.train()
        return True
