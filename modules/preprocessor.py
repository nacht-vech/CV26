from dataclasses import dataclass
from typing import Tuple
import cv2
import numpy as np

import config


@dataclass
class PreprocessResult:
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


class ImagePreprocessor:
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

    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            raise ValueError("Ảnh đầu vào rỗng hoặc không hợp lệ.")
        if image.ndim == 2:
            return image.astype(np.uint8)
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def apply_gaussian_blur(self, gray: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(gray, self.gaussian_kernel, self.gaussian_sigma)

    def apply_clahe(self, gray_blurred: np.ndarray) -> np.ndarray:
        return self._clahe.apply(gray_blurred)

    def compute_sobel(
        self, enhanced_gray: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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

    @staticmethod
    def compute_psnr(reference: np.ndarray, target: np.ndarray) -> float:
        ref_f = reference.astype(np.float64)
        tgt_f = target.astype(np.float64)
        mse = float(np.mean((ref_f - tgt_f) ** 2))
        if mse <= 1e-12:
            return 100.0
        return float(10.0 * np.log10((255.0 ** 2) / mse))

    @staticmethod
    def compute_contrast_rms(gray: np.ndarray) -> float:
        return float(np.std(gray.astype(np.float64)))

    def process(self, image: np.ndarray, compute_sobel: bool = True) -> PreprocessResult:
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