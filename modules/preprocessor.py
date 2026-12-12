"""
Module tiền xử lý ảnh đầu vào:
- Chuyển ảnh xám (Grayscale)
- Lọc nhiễu Gaussian Blur 5x5
- Cân bằng lược đồ xám cục bộ thích nghi CLAHE
- Phát hiện biên cạnh Sobel (Gx, Gy, Magnitude)
- Tính chỉ số PSNR và độ tương phản RMS
"""

from dataclasses import dataclass
from typing import Tuple
import cv2
import numpy as np

import config


# === [SECTION 2.1]: ĐỊNH NGHĨA CẤU TRÚC KẾT QUẢ TIỀN XỬ LÝ ===
@dataclass
class PreprocessResult:
    """Chứa toàn bộ các ảnh trung gian và chỉ số chất lượng sau tiền xử lý."""

    original: np.ndarray
    gray: np.ndarray
    blurred: np.ndarray
    enhanced: np.ndarray
    sobel_x: np.ndarray
    sobel_y: np.ndarray
    sobel_magnitude: np.ndarray
    psnr_denoise: float
    contrast_before: float
    contrast_after: float


# === [SECTION 2.2]: KHỞI TẠO BỘ TIỀN XỬ LÝ ẢNH ===
class ImagePreprocessor:
    """Thực hiện chuỗi tiền xử lý ảnh chuẩn cho phát hiện và nhận diện khuôn mặt."""

    def __init__(
        self,
        gaussian_kernel: Tuple[int, int] = config.GAUSSIAN_KERNEL_SIZE,
        gaussian_sigma: float = config.GAUSSIAN_SIGMA_X,
        clahe_clip_limit: float = config.CLAHE_CLIP_LIMIT,
        clahe_tile_grid: Tuple[int, int] = config.CLAHE_TILE_GRID_SIZE,
        sobel_ksize: int = config.SOBEL_KSIZE,
    ) -> None:
        self.gaussian_kernel = gaussian_kernel
        self.gaussian_sigma = gaussian_sigma
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid = clahe_tile_grid
        self.sobel_ksize = sobel_ksize
        self._clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=self.clahe_tile_grid,
        )

    # === [SECTION 2.3]: CHUYỂN ẢNH XÁM (GRAYSCALE) ===
    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Chuyển ảnh BGR/BGRA sang ảnh mức xám 1 kênh uint8."""
        if image is None or image.size == 0:
            raise ValueError("Ảnh đầu vào rỗng hoặc không hợp lệ.")
        if image.ndim == 2:
            return image.astype(np.uint8)
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # === [SECTION 2.4]: LỌC NHIỄU GAUSSIAN BLUR 5x5 ===
    def apply_gaussian_blur(self, gray: np.ndarray) -> np.ndarray:
        """Làm mượt và khử nhiễu cao tần bằng bộ lọc Gaussian 5x5."""
        return cv2.GaussianBlur(gray, self.gaussian_kernel, self.gaussian_sigma)

    # === [SECTION 2.5]: CÂN BẰNG SÁNG CỤC BỘ CLAHE ===
    def apply_clahe(self, gray_blurred: np.ndarray) -> np.ndarray:
        """Tăng cường độ tương phản cục bộ bằng CLAHE giúp ổn định ánh sáng lớp học."""
        return self._clahe.apply(gray_blurred)

    # === [SECTION 2.6]: PHÁT HIỆN BIÊN SOBEL ===
    def compute_sobel(
        self, enhanced_gray: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Tính gradient Sobel theo trục X, trục Y và độ lớn biên cạnh chuẩn hóa uint8."""
        sobel_x_f = cv2.Sobel(enhanced_gray, cv2.CV_64F, 1, 0, ksize=self.sobel_ksize)
        sobel_y_f = cv2.Sobel(enhanced_gray, cv2.CV_64F, 0, 1, ksize=self.sobel_ksize)
        magnitude_f = cv2.magnitude(sobel_x_f, sobel_y_f)

        sobel_x = cv2.convertScaleAbs(sobel_x_f)
        sobel_y = cv2.convertScaleAbs(sobel_y_f)
        max_mag = float(np.max(magnitude_f))
        if max_mag > 1e-8:
            sobel_magnitude = np.clip((magnitude_f / max_mag) * 255.0, 0, 255).astype(np.uint8)
        else:
            sobel_magnitude = np.zeros_like(enhanced_gray, dtype=np.uint8)
        return sobel_x, sobel_y, sobel_magnitude

    # === [SECTION 2.7]: CHỈ SỐ ĐÁNH GIÁ CHẤT LƯỢNG (PSNR & ĐỘ TƯƠNG PHẢN RMS) ===
    @staticmethod
    def compute_psnr(reference: np.ndarray, target: np.ndarray) -> float:
        """Tính Peak Signal-to-Noise Ratio (dB) giữa ảnh tham chiếu và ảnh xử lý."""
        ref_f = reference.astype(np.float64)
        tgt_f = target.astype(np.float64)
        mse = float(np.mean((ref_f - tgt_f) ** 2))
        if mse <= 1e-12:
            return 100.0
        return float(10.0 * np.log10((255.0 ** 2) / mse))

    @staticmethod
    def compute_contrast_rms(gray: np.ndarray) -> float:
        """Tính độ tương phản RMS (độ lệch chuẩn cường độ sáng mức xám)."""
        return float(np.std(gray.astype(np.float64)))

    # === [SECTION 2.8]: QUY TRÌNH TIỀN XỬ LÝ TỔNG HỢP ===
    def process(self, image: np.ndarray, compute_sobel: bool = True) -> PreprocessResult:
        """Chạy chuỗi: Grayscale -> Gaussian Blur 5x5 -> CLAHE -> (tùy chọn) Sobel."""
        gray = self.to_grayscale(image)
        blurred = self.apply_gaussian_blur(gray)
        enhanced = self.apply_clahe(blurred)

        if compute_sobel:
            sobel_x, sobel_y, sobel_magnitude = self.compute_sobel(enhanced)
        else:
            empty = np.empty((0, 0), dtype=np.uint8)
            sobel_x, sobel_y, sobel_magnitude = empty, empty, empty

        psnr_denoise = self.compute_psnr(gray, blurred)
        contrast_before = self.compute_contrast_rms(gray)
        contrast_after = self.compute_contrast_rms(enhanced)

        return PreprocessResult(
            original=image,
            gray=gray,
            blurred=blurred,
            enhanced=enhanced,
            sobel_x=sobel_x,
            sobel_y=sobel_y,
            sobel_magnitude=sobel_magnitude,
            psnr_denoise=psnr_denoise,
            contrast_before=contrast_before,
            contrast_after=contrast_after,
        )