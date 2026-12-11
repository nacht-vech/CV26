"""
Bộ kiểm thử và đánh giá định lượng tự động toàn diện cho hệ thống:
1. Kiểm thử tiền xử lý ảnh: PSNR khử nhiễu Gaussian 5x5, độ tương phản CLAHE, biên Sobel
2. Kiểm thử phân đoạn mắt Otsu (eye_open_score) và ước lượng 6 điểm mốc 2D
3. Đánh giá MAE & RMSE 3 góc Euler (Yaw, Pitch, Roll) của Pinhole + cv2.solvePnP
4. Đánh giá Accuracy, Precision, Recall, F1-score, ROC-AUC cho LBP 8x8 + SVM / KNN / Chi-squared
5. Đánh giá phân lớp 4 trạng thái tập trung (Rule-based & RBF-SVM) kèm Confusion Matrix 4x4
   và làm mượt cửa sổ trượt 5 khung hình
6. Đo hiệu năng tốc độ khung hình (FPS) của pipeline và kiểm tra xuất nhật ký CSV
7. Kiểm thử tích hợp 6 endpoint FastAPI bằng TestClient
"""

from pathlib import Path
import sys
import tempfile
import time
from typing import Dict, List, Tuple
import cv2
import numpy as np
from fastapi.testclient import TestClient

import config
from modules import (
    ConcentrationEvaluator,
    FaceDetector,
    FaceRecognizer,
    HeadPoseEstimator,
    ImagePreprocessor,
)
from pipeline import ClassroomConcentrationPipeline
from app import app


# Đảm bảo xuất tiếng Việt UTF-8 mượt mà trên terminal Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# === [SECTION 10.1]: HÀM TẠO DỮ LIỆU TỔNG HỢP VÀ CHỈ SỐ ĐÁNH GIÁ ===
def generate_synthetic_face_roi(
    subject_id: int,
    variant_seed: int,
    size: Tuple[int, int] = (128, 128),
) -> np.ndarray:
    """
    Tạo ảnh khuôn mặt mức xám 128x128 có đặc trưng hình thái riêng biệt theo từng sinh viên
    (khoảng cách mắt, dáng mày, sống mũi, khuôn miệng, họa tiết kết cấu da) kèm biến thiên
    ánh sáng, dịch chuyển nhẹ và nhiễu Gaussian để đánh giá khách quan LBP 8x8.
    """
    rng_sub = np.random.default_rng(1000 + subject_id * 37)
    rng_var = np.random.default_rng(5000 + subject_id * 101 + variant_seed * 17)

    h, w = size
    base_tone = int(rng_sub.integers(125, 175))
    img = np.full((h, w), base_tone, dtype=np.float32)

    # Tạo kết cấu da/gò má đặc thù cho mỗi sinh viên (LBP rất nhạy với micro-texture)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    freq_x = float(rng_sub.uniform(0.06, 0.22))
    freq_y = float(rng_sub.uniform(0.06, 0.22))
    phase = float(rng_sub.uniform(0, 2 * np.pi))
    texture = 18.0 * np.sin(xx * freq_x + phase) * np.cos(yy * freq_y - phase)
    img += texture

    # Vẽ khuôn mặt hình oval
    face_rx = int(rng_sub.integers(38, 48))
    face_ry = int(rng_sub.integers(48, 56))
    dx = int(rng_var.integers(-3, 4))
    dy = int(rng_var.integers(-3, 4))
    cx, cy = w // 2 + dx, h // 2 + dy

    canvas = np.clip(img, 0, 255).astype(np.uint8)
    cv2.ellipse(canvas, (cx, cy), (face_rx, face_ry), 0, 0, 360, int(base_tone + 15), -1)

    # Tóc / trán đặc thù theo từng sinh viên
    hair_y = cy - face_ry + int(rng_sub.integers(8, 22))
    hair_tone = int(rng_sub.integers(25, 65))
    cv2.rectangle(canvas, (0, 0), (w, max(8, hair_y)), hair_tone, -1)

    # Lông mày + Mắt
    eye_dx = int(rng_sub.integers(15, 23))
    eye_y = cy - int(rng_sub.integers(10, 18))
    eye_r = int(rng_sub.integers(5, 8))
    brow_thick = int(rng_sub.integers(2, 5))
    cv2.line(
        canvas,
        (cx - eye_dx - 8, eye_y - 10),
        (cx - eye_dx + 8, eye_y - 11 + int(rng_sub.integers(-2, 3))),
        hair_tone,
        brow_thick,
    )
    cv2.line(
        canvas,
        (cx + eye_dx - 8, eye_y - 11 + int(rng_sub.integers(-2, 3))),
        (cx + eye_dx + 8, eye_y - 10),
        hair_tone,
        brow_thick,
    )
    cv2.circle(canvas, (cx - eye_dx, eye_y), eye_r, 35, -1)
    cv2.circle(canvas, (cx + eye_dx, eye_y), eye_r, 35, -1)
    cv2.circle(canvas, (cx - eye_dx, eye_y), max(2, eye_r // 2), 15, -1)
    cv2.circle(canvas, (cx + eye_dx, eye_y), max(2, eye_r // 2), 15, -1)

    # Mũi
    nose_len = int(rng_sub.integers(14, 22))
    nose_w = int(rng_sub.integers(5, 10))
    pts_nose = np.array(
        [[cx, eye_y + 4], [cx - nose_w, eye_y + nose_len], [cx + nose_w, eye_y + nose_len]],
        dtype=np.int32,
    )
    cv2.polylines(canvas, [pts_nose], True, int(base_tone - 45), 2)

    # Miệng + Cằm / Râu đặc thù
    mouth_y = cy + int(rng_sub.integers(18, 28))
    mouth_w = int(rng_sub.integers(12, 22))
    mouth_curve = int(rng_sub.integers(3, 8))
    cv2.ellipse(canvas, (cx, mouth_y), (mouth_w, mouth_curve), 0, 0, 180, 60, 2)

    # Kính mắt cho một số sinh viên chẵn
    if subject_id % 2 == 0:
        cv2.rectangle(
            canvas,
            (cx - eye_dx - 11, eye_y - 8),
            (cx - eye_dx + 11, eye_y + 8),
            40,
            2,
        )
        cv2.rectangle(
            canvas,
            (cx + eye_dx - 11, eye_y - 8),
            (cx + eye_dx + 11, eye_y + 8),
            40,
            2,
        )
        cv2.line(canvas, (cx - eye_dx + 11, eye_y), (cx + eye_dx - 11, eye_y), 40, 2)

    # Biến thiên ánh sáng tuyến tính + nhiễu Gaussian mô phỏng điều kiện lớp học
    alpha = float(rng_var.uniform(0.85, 1.15))
    beta = float(rng_var.uniform(-16.0, 16.0))
    noise = rng_var.normal(0.0, 5.5, size=(h, w))
    out = np.clip(canvas.astype(np.float32) * alpha + beta + noise, 0, 255).astype(np.uint8)
    return out


def generate_synthetic_eye_patch(is_open: bool) -> np.ndarray:
    """Tạo vùng mắt giả lập (mắt mở có mống mắt tối tròn, mắt nhắm chỉ là khe mảnh nhạt)."""
    patch = np.full((48, 80), 190, dtype=np.uint8)
    if is_open:
        cv2.ellipse(patch, (40, 24), (26, 13), 0, 0, 360, 230, -1)
        cv2.circle(patch, (40, 24), 11, 35, -1)
        cv2.circle(patch, (40, 24), 5, 10, -1)
    else:
        cv2.line(patch, (14, 24), (66, 24), 145, 2)
    return patch


def compute_classification_metrics(
    y_true: List[int],
    y_pred: List[int],
    score_matrix: np.ndarray,
    num_classes: int,
) -> Dict[str, object]:
    """
    Tính toán đầy đủ Accuracy, Precision (macro), Recall (macro), F1-score (macro),
    ROC-AUC (macro One-vs-Rest theo quy tắc hình thang) và Confusion Matrix.
    """
    y_t = np.asarray(y_true, dtype=np.int32)
    y_p = np.asarray(y_pred, dtype=np.int32)

    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    for t, p in zip(y_t, y_p):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1

    accuracy = float(np.mean(y_t == y_p))
    precisions, recalls, f1s, aucs = [], [], [], []

    for c in range(num_classes):
        tp = float(cm[c, c])
        fp = float(np.sum(cm[:, c]) - tp)
        fn = float(np.sum(cm[c, :]) - tp)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

        # ROC-AUC One-vs-Rest cho lớp c
        if score_matrix is not None and score_matrix.shape[1] == num_classes:
            y_bin = (y_t == c).astype(np.int32)
            scores_c = score_matrix[:, c]
            n_pos = int(np.sum(y_bin == 1))
            n_neg = int(np.sum(y_bin == 0))
            if n_pos > 0 and n_neg > 0:
                order = np.argsort(-scores_c)
                y_sorted = y_bin[order]
                tps = np.cumsum(y_sorted == 1) / float(n_pos)
                fps = np.cumsum(y_sorted == 0) / float(n_neg)
                tps = np.concatenate([[0.0], tps, [1.0]])
                fps = np.concatenate([[0.0], fps, [1.0]])
                auc_c = float(np.trapezoid(tps, fps)) if hasattr(np, "trapezoid") else float(np.trapz(tps, fps))
                aucs.append(auc_c)

    return {
        "accuracy": accuracy,
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "f1": float(np.mean(f1s)),
        "roc_auc": float(np.mean(aucs)) if aucs else 0.0,
        "confusion_matrix": cm,
    }


# === [SECTION 10.2]: KIỂM THỬ TIỀN XỬ LÝ ẢNH (PSNR, CLAHE & SOBEL) ===
def test_preprocessor() -> Dict[str, float]:
    print("\n" + "=" * 72)
    print("[TEST 1] TIỀN XỬ LÝ ẢNH: GRAYSCALE, GAUSSIAN 5x5 (PSNR), CLAHE & SOBEL")
    print("=" * 72)

    prep = ImagePreprocessor()
    rng = np.random.default_rng(123)

    # Ảnh sạch có tương phản thấp (mô phỏng lớp học thiếu sáng)
    clean_gray = np.zeros((240, 320), dtype=np.uint8)
    cv2.rectangle(clean_gray, (0, 0), (320, 240), 95, -1)
    cv2.circle(clean_gray, (160, 120), 65, 130, -1)
    cv2.circle(clean_gray, (138, 105), 10, 75, -1)
    cv2.circle(clean_gray, (182, 105), 10, 75, -1)
    cv2.ellipse(clean_gray, (160, 145), (25, 10), 0, 0, 180, 78, 3)

    # Thêm nhiễu Gaussian để đo cải thiện PSNR của bộ lọc Gaussian Blur 5x5
    noisy_gray = np.clip(
        clean_gray.astype(np.float32) + rng.normal(0.0, 14.0, size=clean_gray.shape),
        0,
        255,
    ).astype(np.uint8)
    noisy_bgr = cv2.cvtColor(noisy_gray, cv2.COLOR_GRAY2BGR)

    res = prep.process(noisy_bgr)
    psnr_noisy = prep.compute_psnr(clean_gray, noisy_gray)
    psnr_denoised = prep.compute_psnr(clean_gray, res.blurred)
    psnr_gain = psnr_denoised - psnr_noisy
    contrast_gain = res.contrast_after - res.contrast_before

    assert res.gray.shape == (240, 320)
    assert res.blurred.shape == (240, 320)
    assert res.enhanced.shape == (240, 320)
    assert res.sobel_magnitude.shape == (240, 320) and np.max(res.sobel_magnitude) > 0
    assert psnr_denoised > psnr_noisy, "Gaussian Blur 5x5 phải cải thiện PSNR so với ảnh nhiễu!"
    assert res.contrast_after > res.contrast_before, "CLAHE phải tăng độ tương phản RMS!"

    print(f"  - PSNR ảnh nhiễu ban đầu       : {psnr_noisy:.2f} dB")
    print(f"  - PSNR sau Gaussian Blur 5x5   : {psnr_denoised:.2f} dB (Cải thiện +{psnr_gain:.2f} dB)")
    print(f"  - Tương phản RMS trước CLAHE   : {res.contrast_before:.2f}")
    print(f"  - Tương phản RMS sau CLAHE     : {res.contrast_after:.2f} (Tăng +{contrast_gain:.2f})")
    print(f"  - Biên Sobel cực đại           : {int(np.max(res.sobel_magnitude))}/255  [PASS]")

    return {
        "psnr_noisy": psnr_noisy,
        "psnr_denoised": psnr_denoised,
        "psnr_gain": psnr_gain,
        "contrast_before": res.contrast_before,
        "contrast_after": res.contrast_after,
    }


# === [SECTION 10.3]: KIỂM THỬ PHÂN ĐOẠN MẮT OTSU & 6 ĐIỂM MỐC 2D ===
def test_face_detector_otsu_and_landmarks() -> Dict[str, float]:
    print("\n" + "=" * 72)
    print("[TEST 2] PHÁT HIỆN KHUÔN MẶT, OTSU EYE_OPEN_SCORE & 6 ĐIỂM MỐC 2D")
    print("=" * 72)

    detector = FaceDetector()
    open_eye = generate_synthetic_eye_patch(is_open=True)
    closed_eye = generate_synthetic_eye_patch(is_open=False)

    score_open, mask_open = detector.segment_eye_otsu(open_eye)
    score_closed, mask_closed = detector.segment_eye_otsu(closed_eye)

    assert score_open > score_closed + 0.25, "Điểm mở mắt Otsu (mở) phải cao hơn mắt nhắm!"
    assert mask_open.size > 0 and mask_closed.size > 0

    lm_frontal = detector.estimate_6_landmarks((100, 80, 160, 160), [], "frontal")
    lm_left = detector.estimate_6_landmarks((100, 80, 160, 160), [], "profile_left")
    lm_right = detector.estimate_6_landmarks((100, 80, 160, 160), [], "profile_right")
    assert lm_frontal.shape == (6, 2)
    assert lm_left[0, 0] < lm_frontal[0, 0] < lm_right[0, 0]

    print(f"  - Otsu eye_open_score (Mắt mở) : {score_open:.3f}")
    print(f"  - Otsu eye_open_score (Mắt nhắm): {score_closed:.3f}")
    print(f"  - 6 điểm mốc 2D frontal/profile: Hợp lệ (shape={lm_frontal.shape})  [PASS]")

    return {"eye_open": score_open, "eye_closed": score_closed}


# === [SECTION 10.4]: KIỂM THỬ ƯỚC LƯỢNG TƯ THẾ ĐẦU SOLVEPNP (MAE & RMSE) ===
def test_head_pose_solvepnp() -> Dict[str, float]:
    print("\n" + "=" * 72)
    print("[TEST 3] ƯỚC LƯỢNG TƯ THẾ ĐẦU PINHOLE + CV2.SOLVEPNP (MAE & RMSE)")
    print("=" * 72)

    estimator = HeadPoseEstimator()
    rng = np.random.default_rng(2026)
    n_samples = 100

    # Đánh giá trên cả tập chuẩn không nhiễu và tập có nhiễu điểm mốc 2D (sigma = 1.5 px)
    gt_yaws = rng.uniform(-45.0, 45.0, size=n_samples)
    gt_pitches = rng.uniform(-35.0, 35.0, size=n_samples)
    gt_rolls = rng.uniform(-25.0, 25.0, size=n_samples)

    err_clean = []
    err_noisy = []

    for y_gt, p_gt, r_gt in zip(gt_yaws, gt_pitches, gt_rolls):
        pts_clean = estimator.project_synthetic_landmarks(
            y_gt, p_gt, r_gt, image_shape=(480, 640), noise_std=0.0
        )
        res_clean = estimator.estimate(pts_clean, (480, 640))
        assert res_clean.success
        err_clean.append([res_clean.yaw - y_gt, res_clean.pitch - p_gt, res_clean.roll - r_gt])

        pts_noisy = estimator.project_synthetic_landmarks(
            y_gt, p_gt, r_gt, image_shape=(480, 640), noise_std=1.5, rng=rng
        )
        res_noisy = estimator.estimate(pts_noisy, (480, 640))
        assert res_noisy.success
        err_noisy.append([res_noisy.yaw - y_gt, res_noisy.pitch - p_gt, res_noisy.roll - r_gt])

    arr_clean = np.asarray(err_clean, dtype=np.float64)
    arr_noisy = np.asarray(err_noisy, dtype=np.float64)

    mae_clean = np.mean(np.abs(arr_clean), axis=0)
    rmse_clean = np.sqrt(np.mean(arr_clean ** 2, axis=0))
    mae_noisy = np.mean(np.abs(arr_noisy), axis=0)
    rmse_noisy = np.sqrt(np.mean(arr_noisy ** 2, axis=0))

    assert float(np.mean(mae_clean)) < 0.05, f"Sai số solvePnP không nhiễu quá lớn: {mae_clean}"
    assert float(np.mean(mae_noisy)) < 5.0, f"Sai số solvePnP có nhiễu quá lớn: {mae_noisy}"

    print(
        f"  - Không nhiễu (100 mẫu) | MAE  (Yaw/Pitch/Roll): "
        f"{mae_clean[0]:.4f}° / {mae_clean[1]:.4f}° / {mae_clean[2]:.4f}°"
    )
    print(
        f"  - Không nhiễu (100 mẫu) | RMSE (Yaw/Pitch/Roll): "
        f"{rmse_clean[0]:.4f}° / {rmse_clean[1]:.4f}° / {rmse_clean[2]:.4f}°"
    )
    print(
        f"  - Nhiễu 1.5px (100 mẫu) | MAE  (Yaw/Pitch/Roll): "
        f"{mae_noisy[0]:.2f}° / {mae_noisy[1]:.2f}° / {mae_noisy[2]:.2f}°"
    )
    print(
        f"  - Nhiễu 1.5px (100 mẫu) | RMSE (Yaw/Pitch/Roll): "
        f"{rmse_noisy[0]:.2f}° / {rmse_noisy[1]:.2f}° / {rmse_noisy[2]:.2f}°  [PASS]"
    )

    return {
        "mae_clean_mean": float(np.mean(mae_clean)),
        "rmse_clean_mean": float(np.mean(rmse_clean)),
        "mae_noisy_yaw": float(mae_noisy[0]),
        "mae_noisy_pitch": float(mae_noisy[1]),
        "mae_noisy_roll": float(mae_noisy[2]),
        "rmse_noisy_mean": float(np.mean(rmse_noisy)),
    }


# === [SECTION 10.5]: KIỂM THỬ NHẬN DIỆN KHUÔN MẶT LBP 8x8 (SVM / KNN / CHI-SQUARED) ===
def test_face_recognition_lbp() -> Dict[str, Dict[str, float]]:
    print("\n" + "=" * 72)
    print("[TEST 4] NHẬN DIỆN KHUÔN MẶT LBP 8x8: SVM vs KNN vs CHI-SQUARED")
    print("=" * 72)

    num_students = 6
    train_per_student = 6
    test_per_student = 6
    student_ids = [f"SV{i + 1:03d}" for i in range(num_students)]

    recognizer = FaceRecognizer()
    for s_idx, sid in enumerate(student_ids):
        for v in range(train_per_student):
            roi = generate_synthetic_face_roi(s_idx, variant_seed=v)
            recognizer.add_student_sample(
                student_id=sid,
                student_name=f"Sinh viên {s_idx + 1}",
                face_roi_gray=roi,
                retrain=False,
            )
    assert recognizer.train(), "Huấn luyện LBP+SVM/KNN thất bại!"
    assert recognizer.feature_dim == config.LBP_FEATURE_DIM

    # Chuẩn bị tập kiểm thử độc lập
    test_images = []
    y_true = []
    for s_idx in range(num_students):
        for v in range(train_per_student, train_per_student + test_per_student):
            test_images.append(generate_synthetic_face_roi(s_idx, variant_seed=v))
            y_true.append(s_idx)

    summary_metrics: Dict[str, Dict[str, float]] = {}
    print(f"  Số chiều vector LBP 8x8: {recognizer.feature_dim} | Tập test: {len(y_true)} mẫu ({num_students} SV)")
    print(f"  {'Phương pháp':<16} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'ROC-AUC':>10}")
    print("  " + "-" * 68)

    for method in ("svm", "knn", "chi_squared"):
        y_pred = []
        scores_rows = []
        for roi in test_images:
            res = recognizer.recognize(roi, method=method, apply_threshold=False)
            pred_idx = student_ids.index(res.student_id)
            y_pred.append(pred_idx)
            scores_rows.append([res.class_scores.get(sid, 0.0) for sid in student_ids])

        score_mat = np.asarray(scores_rows, dtype=np.float64)
        m = compute_classification_metrics(y_true, y_pred, score_mat, num_students)
        summary_metrics[method] = {
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "roc_auc": m["roc_auc"],
        }
        print(
            f"  {method.upper():<16} "
            f"{m['accuracy'] * 100:>9.2f}% "
            f"{m['precision'] * 100:>9.2f}% "
            f"{m['recall'] * 100:>9.2f}% "
            f"{m['f1'] * 100:>9.2f}% "
            f"{m['roc_auc']:>10.4f}"
        )
        assert m["accuracy"] >= 0.85, f"Accuracy của {method} quá thấp: {m['accuracy']:.2f}"
        assert m["roc_auc"] >= 0.90, f"ROC-AUC của {method} quá thấp: {m['roc_auc']:.4f}"

    print("  [PASS]")
    return summary_metrics


# === [SECTION 10.6]: KIỂM THỬ PHÂN LỚP 4 TRẠNG THÁI & CONFUSION MATRIX 4x4 ===
def test_concentration_evaluator_and_confusion_matrix() -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("[TEST 5] PHÂN LỚP 4 TRẠNG THÁI TẬP TRUNG (RULE-BASED & RBF-SVM) + CM 4x4")
    print("=" * 72)

    evaluator = ConcentrationEvaluator(window_size=5, auto_train_svm=True)

    # 1. Kiểm thử làm mượt cửa sổ trượt 5 khung hình
    seq_scores = [90.0, 85.0, 80.0, 75.0, 70.0, 60.0]
    smoothed_last = 0.0
    win_cnt = 0
    for sc in seq_scores:
        smoothed_last, win_cnt = evaluator.smooth_score("SV_SMOOTH", sc)
    expected_avg = float(np.mean(seq_scores[-5:]))
    assert win_cnt == 5 and abs(smoothed_last - expected_avg) < 1e-6
    print(f"  - Cửa sổ trượt 5 khung hình: TB 5 khung cuối = {smoothed_last:.2f} (Chuẩn={expected_avg:.2f})  [PASS]")

    # 2. Tập kiểm thử cân bằng 4 lớp độc lập (seed khác tập huấn luyện)
    X_test, y_test = evaluator.generate_synthetic_dataset(samples_per_class=50, seed=999)
    y_pred_svm = evaluator.predict_rbf_svm_batch(X_test)

    # Đánh giá Rule-based trên cùng tập kiểm thử (khôi phục góc từ vector chuẩn hóa)
    y_pred_rule = []
    for row in X_test:
        yaw_v = float(row[0]) * 60.0
        pitch_v = float(row[1]) * 45.0
        roll_v = float(row[2]) * 45.0
        eye_v = float(row[3])
        score_v = float(row[4]) * 100.0
        cls_id, _ = evaluator.classify_rule_based(yaw_v, pitch_v, roll_v, eye_v, score_v)
        y_pred_rule.append(cls_id)

    m_rule = compute_classification_metrics(y_test.tolist(), y_pred_rule, None, 4)
    m_svm = compute_classification_metrics(y_test.tolist(), y_pred_svm.tolist(), None, 4)

    print(
        f"  - Rule-based | Accuracy: {m_rule['accuracy'] * 100:.2f}% | "
        f"Macro-F1: {m_rule['f1'] * 100:.2f}%"
    )
    print(
        f"  - RBF-SVM    | Accuracy: {m_svm['accuracy'] * 100:.2f}% | "
        f"Macro-F1: {m_svm['f1'] * 100:.2f}%"
    )

    print("\n  Confusion Matrix 4x4 (RBF-SVM) [Hàng: Thực tế | Cột: Dự đoán]:")
    short_names = ["0:GucDau", "1:MatTT", "2:TapTrg", "3:TTCao"]
    header = "  " + f"{'Thực\\Dự':<12}" + "".join(f"{n:>10}" for n in short_names)
    print(header)
    cm_svm = m_svm["confusion_matrix"]
    for i, name in enumerate(short_names):
        row_str = "  " + f"{name:<12}" + "".join(f"{int(cm_svm[i, j]):>10}" for j in range(4))
        print(row_str)

    assert m_rule["accuracy"] >= 0.85, "Độ chính xác Rule-based quá thấp!"
    assert m_svm["accuracy"] >= 0.90, "Độ chính xác RBF-SVM quá thấp!"
    print("  [PASS]")

    return {
        "rule_accuracy": m_rule["accuracy"],
        "rule_f1": m_rule["f1"],
        "svm_accuracy": m_svm["accuracy"],
        "svm_f1": m_svm["f1"],
        "cm_svm": cm_svm.tolist(),
    }


# === [SECTION 10.7]: ĐO HIỆU NĂNG TỐC ĐỘ KHUNG HÌNH (FPS) VÀ XUẤT CSV ===
def test_pipeline_fps_and_csv() -> Dict[str, float]:
    print("\n" + "=" * 72)
    print("[TEST 6] HIỆU NĂNG PIPELINE (FPS) & XUẤT NHẬT KÝ CSV")
    print("=" * 72)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_csv = Path(tmpdir) / "test_log.csv"
        pipe = ClassroomConcentrationPipeline(csv_log_path=tmp_csv)

        # Tạo khung hình 640x480 giả lập lớp học
        frame = np.full((480, 640, 3), 185, dtype=np.uint8)
        face_patch = cv2.cvtColor(generate_synthetic_face_roi(0, 0, (140, 140)), cv2.COLOR_GRAY2BGR)
        frame[150:290, 250:390] = face_patch

        # Đăng ký 1 sinh viên mẫu
        enroll_res = pipe.enroll_student("SV001", "Nguyễn Văn An", face_patch)
        assert enroll_res["total_enrolled_students"] == 1

        # Đo tốc độ trung bình trên 10 khung hình
        n_runs = 10
        t0 = time.perf_counter()
        last_out = None
        for _ in range(n_runs):
            last_out = pipe.analyze_image(frame, save_csv=False)
        elapsed = max(time.perf_counter() - t0, 1e-6)
        avg_fps = n_runs / elapsed
        avg_ms = (elapsed / n_runs) * 1000.0

        # Kiểm tra ghi CSV tường minh
        sample_rec = [
            {
                "timestamp": "2026-12-12T08:00:00",
                "frame_id": 1,
                "student_id": "SV001",
                "student_name": "Nguyễn Văn An",
                "orientation": "frontal",
                "recognition_method": "chi_squared",
                "recognition_confidence": 0.95,
                "yaw": 3.2,
                "pitch": -1.5,
                "roll": 0.8,
                "eye_open_score": 0.85,
                "raw_score": 91.2,
                "smoothed_score": 91.2,
                "window_count": 1,
                "rule_state": "Tập trung cao",
                "svm_state": "Tập trung cao",
                "final_state": "Tập trung cao",
            }
        ]
        written_path = pipe.export_to_csv(sample_rec, tmp_csv)
        assert written_path.exists() and written_path.stat().st_size > 0
        assert last_out is not None and last_out["annotated_image"].shape == frame.shape

        print(f"  - Độ phân giải kiểm thử : 640x480 ({n_runs} khung hình)")
        print(f"  - Thời gian xử lý TB    : {avg_ms:.2f} ms/khung hình")
        print(f"  - Tốc độ trung bình     : {avg_fps:.2f} FPS")
        print(f"  - Xuất nhật ký CSV      : Thành công ({written_path.stat().st_size} bytes)  [PASS]")

        return {"avg_ms": avg_ms, "avg_fps": avg_fps}


# === [SECTION 10.8]: KIỂM THỬ TÍCH HỢP 6 ENDPOINT FASTAPI BẰNG TESTCLIENT ===
def test_fastapi_endpoints() -> Dict[str, int]:
    print("\n" + "=" * 72)
    print("[TEST 7] KIỂM THỬ TÍCH HỢP 6 API FASTAPI BẰNG TESTCLIENT")
    print("=" * 72)

    client = TestClient(app)

    # Tạo ảnh JPEG hợp lệ trong bộ nhớ
    img1 = cv2.cvtColor(generate_synthetic_face_roi(1, 0, (160, 160)), cv2.COLOR_GRAY2BGR)
    img2 = cv2.cvtColor(generate_synthetic_face_roi(2, 0, (160, 160)), cv2.COLOR_GRAY2BGR)
    ok1, buf1 = cv2.imencode(".jpg", img1)
    ok2, buf2 = cv2.imencode(".jpg", img2)
    assert ok1 and ok2

    # 1. GET /
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Đánh giá" in r_home.text
    print(f"  1. GET  /            -> HTTP {r_home.status_code} (Dashboard tiếng Việt OK)")

    # 2. GET /api/health
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    j_health = r_health.json()
    assert j_health["status"] == "ok" and j_health["lbp_grid"] == "8x8"
    print(f"  2. GET  /api/health  -> HTTP {r_health.status_code} (status={j_health['status']}, LBP={j_health['lbp_grid']})")

    # 3. POST /api/enroll (đăng ký 2 sinh viên để kích hoạt cả SVM + KNN)
    r_enroll1 = client.post(
        "/api/enroll",
        data={"student_id": "SV202601", "student_name": "Trần Minh Quân"},
        files={"file": ("sv1.jpg", buf1.tobytes(), "image/jpeg")},
    )
    assert r_enroll1.status_code == 200
    r_enroll2 = client.post(
        "/api/enroll",
        data={"student_id": "SV202602", "student_name": "Lê Thu Hà"},
        files={"file": ("sv2.jpg", buf2.tobytes(), "image/jpeg")},
    )
    assert r_enroll2.status_code == 200
    j_enroll = r_enroll2.json()
    assert j_enroll["total_enrolled_students"] >= 2
    print(
        f"  3. POST /api/enroll  -> HTTP {r_enroll2.status_code} "
        f"(total_enrolled_students={j_enroll['total_enrolled_students']})"
    )

    # 4. POST /api/analyze
    r_analyze = client.post(
        "/api/analyze",
        data={"recognition_method": "auto", "classifier_mode": "hybrid", "save_csv": "false"},
        files={"file": ("classroom.jpg", buf1.tobytes(), "image/jpeg")},
    )
    assert r_analyze.status_code == 200
    j_analyze = r_analyze.json()
    assert j_analyze["annotated_image_base64"].startswith("data:image/jpeg;base64,")
    assert "classroom_summary" in j_analyze and "students" in j_analyze
    print(
        f"  4. POST /api/analyze -> HTTP {r_analyze.status_code} "
        f"(frame_id={j_analyze['frame_id']}, fps={j_analyze['fps']})"
    )

    # 5. GET /api/stats
    r_stats = client.get("/api/stats")
    assert r_stats.status_code == 200
    j_stats = r_stats.json()
    assert j_stats["enrolled_count"] >= 2 and j_stats["total_frames_analyzed"] >= 1
    print(
        f"  5. GET  /api/stats   -> HTTP {r_stats.status_code} "
        f"(enrolled={j_stats['enrolled_count']}, frames={j_stats['total_frames_analyzed']})"
    )

    # 6. POST /api/reset
    r_reset = client.post("/api/reset?clear_enrolled=true")
    assert r_reset.status_code == 200
    j_reset = r_reset.json()
    assert j_reset["status"] == "reset_ok" and j_reset["remaining_enrolled_count"] == 0
    print(
        f"  6. POST /api/reset   -> HTTP {r_reset.status_code} "
        f"(status={j_reset['status']}, remaining={j_reset['remaining_enrolled_count']})  [PASS]"
    )

    return {
        "home": r_home.status_code,
        "health": r_health.status_code,
        "enroll": r_enroll2.status_code,
        "analyze": r_analyze.status_code,
        "stats": r_stats.status_code,
        "reset": r_reset.status_code,
    }


# === [SECTION 10.9]: ĐIỂM CHẠY CHÍNH VÀ TỔNG HỢP BÁO CÁO ===
def main() -> None:
    print("=" * 72)
    print("  CHẠY KIỂM THỬ & ĐÁNH GIÁ TOÀN DIỆN HỆ THỐNG ĐÁNH GIÁ TẬP TRUNG SV")
    print("=" * 72)

    test_preprocessor()
    test_face_detector_otsu_and_landmarks()
    test_head_pose_solvepnp()
    test_face_recognition_lbp()
    test_concentration_evaluator_and_confusion_matrix()
    test_pipeline_fps_and_csv()
    test_fastapi_endpoints()

    print("\n" + "=" * 72)
    print("  KẾT LUẬN: TẤT CẢ 7 NHÓM KIỂM THỬ ĐỀU ĐẠT (ALL PASSED)!")
    print("=" * 72)


if __name__ == "__main__":
    main()
