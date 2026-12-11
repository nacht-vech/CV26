"""
Gói modules chứa 5 thành phần cốt lõi của hệ thống đánh giá mức độ tập trung sinh viên.
"""

# === [SECTION 2.0]: KHỞI TẠO VÀ XUẤT 5 MODULE CỐT LÕI ===
from modules.preprocessor import ImagePreprocessor, PreprocessResult
from modules.face_detector import FaceDetector, FaceDetection
from modules.face_recognizer import FaceRecognizer, RecognitionResult
from modules.head_pose import HeadPoseEstimator, HeadPoseResult
from modules.concentration_evaluator import (
    ConcentrationEvaluator,
    StudentEvaluation,
    ClassroomSummary,
)

__all__ = [
    "ImagePreprocessor",
    "PreprocessResult",
    "FaceDetector",
    "FaceDetection",
    "FaceRecognizer",
    "RecognitionResult",
    "HeadPoseEstimator",
    "HeadPoseResult",
    "ConcentrationEvaluator",
    "StudentEvaluation",
    "ClassroomSummary",
]
