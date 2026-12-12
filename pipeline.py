"""
Pipeline tổng hợp liên kết 5 module xử lý thị giác máy tính:
1. ImagePreprocessor (Grayscale, Gaussian 5x5, CLAHE, Sobel)
2. FaceDetector (Haar frontal+profile, Otsu eye_open_score, 6 điểm mốc 2D)
3. FaceRecognizer (LBP 8x8 + Chi-squared / SVM / KNN)
4. HeadPoseEstimator (Pinhole + solvePnP -> Yaw, Pitch, Roll & Gaze 2D)
5. ConcentrationEvaluator (Điểm 0-100%, làm mượt 5 khung hình, Rule-based + RBF-SVM)
Cùng chức năng vẽ trực quan Bounding Box đổi màu, mũi tên hướng nhìn, xuất nhật ký CSV
và chế độ tối ưu thời gian thực (Live Cam) với cache nhận diện theo IoU.
"""

import csv
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import threading
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

import config
from modules import (
    ConcentrationEvaluator,
    FaceDetector,
    FaceRecognizer,
    HeadPoseEstimator,
    ImagePreprocessor,
)


# === [SECTION 7.1]: KHỞI TẠO PIPELINE TỔNG HỢP 5 MODULE ===
class ClassroomConcentrationPipeline:
    """Điều phối toàn bộ quy trình phân tích mức độ tập trung sinh viên trong lớp học."""

    CSV_HEADERS = [
        "timestamp",
        "frame_id",
        "student_id",
        "student_name",
        "orientation",
        "recognition_method",
        "recognition_confidence",
        "yaw",
        "pitch",
        "roll",
        "eye_open_score",
        "raw_score",
        "smoothed_score",
        "window_count",
        "rule_state",
        "svm_state",
        "final_state",
    ]

    def __init__(
        self,
        csv_log_path: Optional[Path] = None,
        db_path: Optional[Path] = None,
    ) -> None:
        config.ensure_directories()
        self.csv_log_path = Path(csv_log_path) if csv_log_path is not None else config.CSV_LOG_PATH
        self.db_path = (
            Path(db_path) if db_path is not None else (config.MODELS_DIR / "enrolled_db.npz")
        )
        self._lock = threading.RLock()

        self.preprocessor = ImagePreprocessor()
        self.detector = FaceDetector()
        self.recognizer = FaceRecognizer()
        self.head_pose = HeadPoseEstimator()
        self.evaluator = ConcentrationEvaluator()

        # Tự nạp lại dữ liệu sinh viên đã đăng ký từ lần chạy trước (nếu có)
        if db_path is not None or csv_log_path is None:
            try:
                if hasattr(self.recognizer, "load_database"):
                    self.recognizer.load_database(self.db_path)
            except Exception:
                pass

        # Trạng thái thống kê phiên làm việc & bộ đệm tracking nhẹ cho Live Cam
        self.frame_counter: int = 0
        self.session_records: List[Dict[str, Any]] = []
        self.last_summary: Dict[str, Any] = asdict(
            self.evaluator.summarize_classroom([])
        )
        self.last_fps: float = 0.0
        self._live_tracks: List[Dict[str, Any]] = []
        self._next_guest_id: int = 1
        self._last_live_csv_time: float = 0.0

    @staticmethod
    def _to_ascii_label(text: str) -> str:
        """Chuyển chuỗi tiếng Việt có dấu sang không dấu để OpenCV putText hiển thị rõ nét."""
        replaced = text.replace("đ", "d").replace("Đ", "D")
        normalized = unicodedata.normalize("NFKD", replaced)
        return normalized.encode("ascii", "ignore").decode("ascii")

    # === [SECTION 7.2]: ĐĂNG KÝ SINH VIÊN VÀO HỆ THỐNG (ENROLLMENT) ===
    def enroll_student(
        self,
        student_id: str,
        student_name: str,
        image_bgr: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Tiền xử lý ảnh đăng ký, trích vùng khuôn mặt lớn nhất (hoặc dùng toàn ảnh nếu
        ảnh đã cắt sát khuôn mặt), trích đặc trưng LBP 8x8 và huấn luyện lại SVM/KNN.
        """
        with self._lock:
            prep = self.preprocessor.process(image_bgr, compute_sobel=False)
            detections = self.detector.detect(prep.enhanced, image_bgr=image_bgr)

            if detections:
                # Chọn khuôn mặt có diện tích lớn nhất làm mẫu đăng ký
                best_face = max(detections, key=lambda d: d.bbox[2] * d.bbox[3])
                face_roi = best_face.face_roi_gray
                bbox = best_face.bbox
                face_detected = True
            else:
                # Trường hợp ảnh thẻ/chân dung cắt sát khuôn mặt: dùng trực tiếp ảnh đã CLAHE
                face_roi = prep.enhanced
                h, w = prep.enhanced.shape[:2]
                bbox = (0, 0, w, h)
                face_detected = False

            sample_count = self.recognizer.add_student_sample(
                student_id=student_id,
                student_name=student_name,
                face_roi_gray=face_roi,
                retrain=True,
            )
            if hasattr(self.recognizer, "save_database"):
                self.recognizer.save_database(self.db_path)
            self._live_tracks.clear()

            return {
                "status": "enrolled",
                "student_id": student_id.strip(),
                "student_name": (student_name.strip() or student_id.strip()),
                "samples_for_student": sample_count,
                "total_enrolled_students": self.recognizer.enrolled_count,
                "total_samples": self.recognizer.total_samples,
                "face_detected_by_haar": face_detected,
                "bbox": list(bbox),
                "lbp_feature_dim": self.recognizer.feature_dim,
            }

    # === [SECTION 7.3]: VẼ TRỰC QUAN BOUNDING BOX ĐỔI MÀU VÀ MŨI TÊN HƯỚNG NHÌN ===
    def annotate_frame(
        self,
        image_bgr: np.ndarray,
        student_items: List[Dict[str, Any]],
        summary: Dict[str, Any],
        fps: float,
    ) -> np.ndarray:
        """
        Vẽ trực quan kết quả lên ảnh:
        - Bounding Box đổi màu theo 4 trạng thái tập trung
        - 6 điểm mốc khuôn mặt 2D
        - Mũi tên hướng nhìn (Gaze Vector) từ đỉnh mũi
        - Thanh thông tin tổng hợp lớp học
        """
        canvas = image_bgr.copy()
        img_h, img_w = canvas.shape[:2]

        for item in student_items:
            x, y, w, h = item["bbox"]
            color = tuple(int(c) for c in item["color_bgr"])

            # 1. Vẽ Bounding Box đổi màu theo trạng thái tập trung
            cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)

            # Vẽ góc nhấn để tăng thẩm mỹ trực quan
            corner = max(10, min(w, h) // 5)
            cv2.line(canvas, (x, y), (x + corner, y), color, 4)
            cv2.line(canvas, (x, y), (x, y + corner), color, 4)
            cv2.line(canvas, (x + w, y), (x + w - corner, y), color, 4)
            cv2.line(canvas, (x + w, y), (x + w, y + corner), color, 4)

            # 2. Vẽ 6 điểm mốc khuôn mặt 2D
            for px, py in item["landmarks_2d"]:
                cv2.circle(canvas, (int(round(px)), int(round(py))), 3, (255, 255, 0), -1)

            # 3. Vẽ mũi tên hướng nhìn từ đỉnh mũi
            nose_pt = (int(round(item["nose_point_2d"][0])), int(round(item["nose_point_2d"][1])))
            gaze_pt = (int(round(item["gaze_end_2d"][0])), int(round(item["gaze_end_2d"][1])))
            gaze_clamped = (
                max(0, min(img_w - 1, gaze_pt[0])),
                max(0, min(img_h - 1, gaze_pt[1])),
            )
            cv2.arrowedLine(canvas, nose_pt, gaze_clamped, (0, 255, 255), 3, tipLength=0.25)

            # 4. Vẽ nhãn tên sinh viên, điểm tập trung và trạng thái
            display_id = self._to_ascii_label(item["student_id"])
            state_ascii = item["final_state_ascii"]
            header_text = f"{display_id} | {item['smoothed_score']:.1f}% | {state_ascii}"
            angles_text = (
                f"Y:{item['yaw']:+.1f} P:{item['pitch']:+.1f} "
                f"R:{item['roll']:+.1f} E:{item['eye_open_score']:.2f}"
            )

            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(header_text, font, 0.50, 1)
            box_top = max(0, y - th - 12)
            cv2.rectangle(canvas, (x, box_top), (min(img_w - 1, x + tw + 10), y), color, -1)
            cv2.putText(
                canvas,
                header_text,
                (x + 5, max(th + 2, y - 5)),
                font,
                0.50,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            # Hiển thị 3 góc Euler + điểm mắt ở cạnh dưới Bounding Box
            footer_y = min(img_h - 6, y + h + 18)
            cv2.putText(
                canvas,
                angles_text,
                (x, footer_y),
                font,
                0.44,
                color,
                1,
                cv2.LINE_AA,
            )

        # 5. Vẽ thanh tổng quan lớp học ở góc trên-trái
        banner_text = (
            f"SV: {summary['total_students']} | "
            f"TB Tap trung: {summary['average_score']:.1f}% | "
            f"FPS: {fps:.1f}"
        )
        cv2.rectangle(canvas, (8, 8), (min(img_w - 8, 430), 38), (25, 25, 35), -1)
        cv2.putText(
            canvas,
            banner_text,
            (16, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        return canvas

    # === [SECTION 7.4]: XUẤT NHẬT KÝ PHÂN TÍCH RA TỆP CSV ===
    def export_to_csv(
        self,
        records: List[Dict[str, Any]],
        csv_path: Optional[Path] = None,
    ) -> Path:
        """Ghi nối tiếp các bản ghi phân tích sinh viên ra tệp CSV (mã hóa UTF-8 BOM cho Excel)."""
        target_path = Path(csv_path) if csv_path is not None else self.csv_log_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = target_path.exists() and target_path.stat().st_size > 0

        with target_path.open("a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=self.CSV_HEADERS)
            if not file_exists:
                writer.writeheader()
            for rec in records:
                row = {k: rec.get(k, "") for k in self.CSV_HEADERS}
                writer.writerow(row)

        return target_path

    # === [SECTION 7.5]: TRACKING NHẸ BẰNG IOU & PHÂN TÍCH KHUNG HÌNH ===
    def _match_or_create_track(
        self, bbox: Tuple[int, int, int, int], iou_threshold: float = 0.30
    ) -> Dict[str, Any]:
        """Khớp khuôn mặt với track gần nhất bằng IoU để giữ ổn định ID và cache nhận diện."""
        best_track = None
        best_iou = iou_threshold
        for tr in self._live_tracks:
            if tr.get("matched_frame") == self.frame_counter:
                continue
            iou = self.detector._compute_iou(bbox, tr["bbox"])
            if iou >= best_iou:
                best_iou = iou
                best_track = tr

        if best_track is None:
            best_track = {
                "track_id": self._next_guest_id,
                "bbox": bbox,
                "recog": None,
                "last_recog_frame": -999,
                "matched_frame": self.frame_counter,
            }
            self._next_guest_id += 1
            self._live_tracks.append(best_track)
        else:
            best_track["bbox"] = bbox
            best_track["matched_frame"] = self.frame_counter

        return best_track

    def analyze_live_frame(
        self,
        image_bgr: np.ndarray,
        recognition_method: str = "auto",
        classifier_mode: str = "hybrid",
        recog_interval: int = 10,
        log_interval_sec: float = 1.0,
    ) -> Dict[str, Any]:
        """Phân tích tối ưu cho khung hình Live Cam: tắt Sobel, cache nhận diện, ghi CSV định kỳ."""
        now = time.monotonic()
        should_save_csv = (now - self._last_live_csv_time) >= log_interval_sec
        result = self.analyze_image(
            image_bgr=image_bgr,
            recognition_method=recognition_method,
            classifier_mode=classifier_mode,
            save_csv=should_save_csv,
            compute_sobel=False,
            use_track_cache=True,
            recog_interval=recog_interval,
        )
        if should_save_csv and result["students"]:
            self._last_live_csv_time = now
        return result

    def analyze_image(
        self,
        image_bgr: np.ndarray,
        recognition_method: str = "auto",
        classifier_mode: str = "hybrid",
        save_csv: bool = True,
        compute_sobel: bool = True,
        use_track_cache: bool = False,
        recog_interval: int = 10,
    ) -> Dict[str, Any]:
        """Chạy đầy đủ pipeline 5 module trên một ảnh BGR và trả về kết quả chi tiết."""
        with self._lock:
            t_start = time.perf_counter()
            self.frame_counter += 1
            timestamp = datetime.now().isoformat(timespec="seconds")

            # Bước 1: Tiền xử lý ảnh
            prep = self.preprocessor.process(image_bgr, compute_sobel=compute_sobel)

            # Bước 2: Phát hiện khuôn mặt + phân đoạn mắt Otsu + ước lượng 6 điểm mốc 2D
            detections = self.detector.detect(prep.enhanced, image_bgr=image_bgr)

            student_items: List[Dict[str, Any]] = []
            evaluations = []
            display_names: List[str] = []
            csv_records: List[Dict[str, Any]] = []

            for idx, det in enumerate(detections, start=1):
                # Bước 3: Nhận diện khuôn mặt (có hỗ trợ cache theo IoU cho Live Cam)
                if use_track_cache:
                    tr = self._match_or_create_track(det.bbox)
                    need_recog = (
                        tr["recog"] is None
                        or (self.frame_counter - tr["last_recog_frame"]) >= recog_interval
                    )
                    if need_recog:
                        tr["recog"] = self.recognizer.recognize(
                            det.face_roi_gray, method=recognition_method
                        )
                        tr["last_recog_frame"] = self.frame_counter
                    recog = tr["recog"]
                    guest_label = f"GUEST_{tr['track_id']}"
                else:
                    recog = self.recognizer.recognize(det.face_roi_gray, method=recognition_method)
                    guest_label = f"GUEST_{idx}"

                # Bước 4: Ước lượng tư thế đầu 3D bằng Pinhole + solvePnP
                pose = self.head_pose.estimate(det.landmarks_2d, image_bgr.shape)

                # Khóa theo dõi cho cửa sổ trượt 5 khung hình
                assert recog is not None
                track_key = recog.student_id if recog.is_known else guest_label
                display_name = (
                    f"{recog.student_id} - {recog.student_name}"
                    if recog.is_known
                    else f"Khách #{idx}"
                )

                # Bước 5: Đánh giá điểm tập trung 0-100%, làm mượt 5 khung và phân lớp 4 trạng thái
                eval_res = self.evaluator.evaluate_student(
                    student_key=track_key,
                    yaw=pose.yaw,
                    pitch=pose.pitch,
                    roll=pose.roll,
                    eye_open_score=det.eye_open_score,
                    classifier_mode=classifier_mode,
                )
                evaluations.append(eval_res)
                display_names.append(display_name)

                item = {
                    "index": idx,
                    "student_id": recog.student_id if recog.is_known else guest_label,
                    "student_name": recog.student_name if recog.is_known else f"Chưa đăng ký #{idx}",
                    "is_known": recog.is_known,
                    "recognition_method": recog.method,
                    "recognition_confidence": round(recog.confidence, 4),
                    "recognition_distance": round(recog.distance, 4),
                    "orientation": det.orientation,
                    "bbox": list(det.bbox),
                    "landmarks_2d": [
                        [round(float(px), 2), round(float(py), 2)] for px, py in det.landmarks_2d
                    ],
                    "nose_point_2d": [round(pose.nose_point_2d[0], 2), round(pose.nose_point_2d[1], 2)],
                    "gaze_end_2d": [round(pose.gaze_end_2d[0], 2), round(pose.gaze_end_2d[1], 2)],
                    "gaze_vector_2d": [round(pose.gaze_vector_2d[0], 4), round(pose.gaze_vector_2d[1], 4)],
                    "reprojection_error": round(pose.reprojection_error, 3),
                    "yaw": round(pose.yaw, 2),
                    "pitch": round(pose.pitch, 2),
                    "roll": round(pose.roll, 2),
                    "eye_open_score": round(det.eye_open_score, 3),
                    "raw_score": eval_res.raw_score,
                    "smoothed_score": eval_res.smoothed_score,
                    "window_count": eval_res.window_count,
                    "rule_state": eval_res.rule_state_label,
                    "svm_state": eval_res.svm_state_label,
                    "final_state_id": eval_res.final_state_id,
                    "final_state": eval_res.final_state_label,
                    "final_state_ascii": eval_res.final_state_ascii,
                    "color_bgr": list(eval_res.color_bgr),
                }
                student_items.append(item)

                csv_rec = {
                    "timestamp": timestamp,
                    "frame_id": self.frame_counter,
                    "student_id": item["student_id"],
                    "student_name": item["student_name"],
                    "orientation": item["orientation"],
                    "recognition_method": item["recognition_method"],
                    "recognition_confidence": item["recognition_confidence"],
                    "yaw": item["yaw"],
                    "pitch": item["pitch"],
                    "roll": item["roll"],
                    "eye_open_score": item["eye_open_score"],
                    "raw_score": item["raw_score"],
                    "smoothed_score": item["smoothed_score"],
                    "window_count": item["window_count"],
                    "rule_state": item["rule_state"],
                    "svm_state": item["svm_state"],
                    "final_state": item["final_state"],
                }
                csv_records.append(csv_rec)

            if use_track_cache:
                self._live_tracks = [
                    tr
                    for tr in self._live_tracks
                    if (self.frame_counter - tr["matched_frame"]) <= 15
                ]

            summary_obj = self.evaluator.summarize_classroom(evaluations, display_names)
            summary_dict = asdict(summary_obj)

            elapsed_sec = max(time.perf_counter() - t_start, 1e-6)
            processing_ms = elapsed_sec * 1000.0
            fps = 1.0 / elapsed_sec

            annotated_image = self.annotate_frame(image_bgr, student_items, summary_dict, fps)

            csv_written_path = str(self.csv_log_path)
            if save_csv and csv_records:
                csv_written_path = str(self.export_to_csv(csv_records))

            self.session_records.extend(csv_records)
            self.last_summary = summary_dict
            self.last_fps = round(fps, 2)

            return {
                "frame_id": self.frame_counter,
                "timestamp": timestamp,
                "annotated_image": annotated_image,
                "students": student_items,
                "classroom_summary": summary_dict,
                "preprocessing_metrics": {
                    "psnr_denoise_db": round(prep.psnr_denoise, 2),
                    "contrast_before_rms": round(prep.contrast_before, 2),
                    "contrast_after_rms": round(prep.contrast_after, 2),
                },
                "processing_time_ms": round(processing_ms, 2),
                "fps": round(fps, 2),
                "csv_log_path": csv_written_path,
            }

    # === [SECTION 7.6]: THỐNG KÊ PHIÊN LÀM VIỆC VÀ ĐẶT LẠI HỆ THỐNG ===
    def get_stats(self) -> Dict[str, Any]:
        """Trả về thống kê tổng hợp từ đầu phiên làm việc."""
        with self._lock:
            state_distribution = {label: 0 for label in config.STATE_LABELS.values()}
            for rec in self.session_records:
                st = rec.get("final_state", "")
                if st in state_distribution:
                    state_distribution[st] += 1

            cumulative_avg = (
                round(
                    float(np.mean([float(r["smoothed_score"]) for r in self.session_records])),
                    2,
                )
                if self.session_records
                else 0.0
            )

            return {
                "enrolled_students": self.recognizer.list_enrolled_students(),
                "enrolled_count": self.recognizer.enrolled_count,
                "total_enrolled_samples": self.recognizer.total_samples,
                "total_frames_analyzed": self.frame_counter,
                "total_student_observations": len(self.session_records),
                "cumulative_average_score": cumulative_avg,
                "last_fps": self.last_fps,
                "last_classroom_summary": self.last_summary,
                "session_state_distribution": state_distribution,
                "recent_records": self.session_records[-20:],
                "csv_log_path": str(self.csv_log_path),
            }

    def reset_session(self, clear_enrolled: bool = False) -> Dict[str, Any]:
        """Đặt lại lịch sử phân tích, cửa sổ trượt 5 khung hình và tùy chọn xóa SV đã đăng ký."""
        with self._lock:
            self.frame_counter = 0
            self.session_records.clear()
            self.evaluator.reset_history()
            self.last_summary = asdict(self.evaluator.summarize_classroom([]))
            self.last_fps = 0.0
            self._live_tracks.clear()
            self._next_guest_id = 1
            self._last_live_csv_time = 0.0

            if clear_enrolled:
                self.recognizer.clear()
                if hasattr(self.recognizer, "save_database"):
                    self.recognizer.save_database(self.db_path)

            return {
                "status": "reset_ok",
                "cleared_enrolled_students": clear_enrolled,
                "remaining_enrolled_count": self.recognizer.enrolled_count,
                "total_frames_analyzed": self.frame_counter,
            }