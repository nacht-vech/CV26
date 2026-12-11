"""
Module ước lượng tư thế đầu 3D (Head Pose Estimation):
- Xây dựng ma trận nội tại mô hình Pinhole Camera
- Giải bài toán Perspective-n-Point bằng cv2.solvePnP trên 6 điểm mốc 2D-3D
- Suy ra 3 góc Euler (Yaw, Pitch, Roll) và chiếu vector hướng nhìn 2D (Gaze Vector)
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np

import config


# === [SECTION 5.1]: ĐỊNH NGHĨA CẤU TRÚC KẾT QUẢ TƯ THẾ ĐẦU ===
@dataclass
class HeadPoseResult:
    """Kết quả ước lượng tư thế đầu và hướng nhìn cho một khuôn mặt."""

    yaw: float                               # Góc quay ngang trái/phải (độ)
    pitch: float                             # Góc gật lên/cúi xuống (độ; âm = cúi xuống)
    roll: float                              # Góc nghiêng đầu trái/phải (độ)
    rvec: np.ndarray                         # Vector xoay Rodrigues (3, 1)
    tvec: np.ndarray                         # Vector tịnh tiến camera (3, 1)
    nose_point_2d: Tuple[float, float]       # Tọa độ đỉnh mũi 2D (px)
    gaze_end_2d: Tuple[float, float]         # Tọa độ điểm cuối mũi tên hướng nhìn 2D (px)
    gaze_vector_2d: Tuple[float, float]      # Vector hướng nhìn 2D chuẩn hóa (dx, dy)
    reprojection_error: float                # Sai số tái chiếu trung bình trên 6 điểm mốc (px)
    success: bool


# === [SECTION 5.2]: XÂY DỰNG MÔ HÌNH PINHOLE CAMERA ===
class HeadPoseEstimator:
    """Ước lượng 3 góc Euler (Yaw, Pitch, Roll) và vector hướng nhìn 2D bằng Pinhole + solvePnP."""

    # Ma trận xoay trung tính chuyển hệ tọa độ mô hình đầu (Y lên, Z ra camera)
    # sang hệ tọa độ camera OpenCV (X phải, Y xuống, Z vào trong cảnh)
    R_NEUTRAL_MODEL_TO_CAM = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

    def __init__(
        self,
        model_points_3d: np.ndarray = config.MODEL_POINTS_3D,
        gaze_arrow_length_3d: float = config.GAZE_ARROW_LENGTH_3D,
    ) -> None:
        self.model_points_3d = np.asarray(model_points_3d, dtype=np.float64).reshape(6, 3)
        self.gaze_arrow_length_3d = float(gaze_arrow_length_3d)
        self.dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    @staticmethod
    def build_camera_matrix(
        image_width: int,
        image_height: int,
        focal_length: Optional[float] = None,
    ) -> np.ndarray:
        """
        Khởi tạo ma trận nội tại K của mô hình Pinhole Camera:
        K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]
        """
        f = float(focal_length) if focal_length is not None else float(max(image_width, image_height))
        cx = float(image_width) / 2.0
        cy = float(image_height) / 2.0
        return np.array(
            [
                [f, 0.0, cx],
                [0.0, f, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    # === [SECTION 5.3]: CHUYỂN ĐỔI MA TRẬN XOAY SANG 3 GÓC EULER (YAW, PITCH, ROLL) ===
    @classmethod
    def euler_to_rotation_matrix(
        cls, yaw_deg: float, pitch_deg: float, roll_deg: float
    ) -> np.ndarray:
        """
        Tạo ma trận xoay camera R_cam = R_0 * R_y(yaw) * R_x(-pitch) * R_z(roll).
        Quy ước dấu nhất quán:
        - Yaw > 0: quay mặt sang phải ảnh; Yaw < 0: quay sang trái ảnh
        - Pitch > 0: ngẩng đầu lên; Pitch < 0: cúi đầu xuống (gục đầu)
        - Roll > 0: nghiêng đầu theo chiều kim đồng hồ
        """
        psi = np.deg2rad(yaw_deg)
        alpha = np.deg2rad(-pitch_deg)
        phi = np.deg2rad(roll_deg)

        cy, sy = float(np.cos(psi)), float(np.sin(psi))
        ca, sa = float(np.cos(alpha)), float(np.sin(alpha))
        cr, sr = float(np.cos(phi)), float(np.sin(phi))

        r_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
        r_x = np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]], dtype=np.float64)
        r_z = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        r_head = r_y @ r_x @ r_z
        return cls.R_NEUTRAL_MODEL_TO_CAM @ r_head

    @classmethod
    def rotation_matrix_to_euler(cls, r_cam: np.ndarray) -> Tuple[float, float, float]:
        """Giải ngược ma trận xoay R_cam từ solvePnP về 3 góc (Yaw, Pitch, Roll) theo độ."""
        r_head = cls.R_NEUTRAL_MODEL_TO_CAM.T @ r_cam

        sin_pitch = float(np.clip(r_head[1, 2], -1.0, 1.0))
        pitch_rad = float(np.arcsin(sin_pitch))

        cos_pitch = float(np.cos(pitch_rad))
        if abs(cos_pitch) > 1e-6:
            yaw_rad = float(np.arctan2(r_head[0, 2], r_head[2, 2]))
            roll_rad = float(np.arctan2(r_head[1, 0], r_head[1, 1]))
        else:
            # Trường hợp suy biến gimbal lock (|pitch| ~ 90 độ)
            yaw_rad = float(np.arctan2(-r_head[2, 0], r_head[0, 0]))
            roll_rad = 0.0

        yaw_deg = float(np.rad2deg(yaw_rad))
        pitch_deg = float(np.rad2deg(pitch_rad))
        roll_deg = float(np.rad2deg(roll_rad))
        return yaw_deg, pitch_deg, roll_deg

    # === [SECTION 5.4]: ƯỚC LƯỢNG TƯ THẾ ĐẦU BẰNG CV2.SOLVEPNP ===
    def estimate(
        self,
        landmarks_2d: np.ndarray,
        image_shape: Tuple[int, ...],
        focal_length: Optional[float] = None,
    ) -> HeadPoseResult:
        """
        Giải bài toán PnP từ 6 điểm mốc khuôn mặt 2D -> 3 góc Euler & vector hướng nhìn 2D.
        """
        img_h, img_w = int(image_shape[0]), int(image_shape[1])
        pts_2d = np.asarray(landmarks_2d, dtype=np.float64).reshape(6, 2)
        camera_matrix = self.build_camera_matrix(img_w, img_h, focal_length=focal_length)

        # Khởi tạo nghiệm ban đầu hướng chính diện giúp SOLVEPNP_ITERATIVE hội tụ chính xác
        f = float(camera_matrix[0, 0])
        cx, cy = float(camera_matrix[0, 2]), float(camera_matrix[1, 2])
        eye_dist_px = float(np.linalg.norm(pts_2d[3] - pts_2d[2]))
        z_est = float(np.clip(f * 450.0 / max(eye_dist_px, 15.0), 400.0, 8000.0))
        x_est = (float(pts_2d[0, 0]) - cx) * z_est / f
        y_est = (float(pts_2d[0, 1]) - cy) * z_est / f

        rvec_init, _ = cv2.Rodrigues(self.R_NEUTRAL_MODEL_TO_CAM)
        tvec_init = np.array([[x_est], [y_est], [z_est]], dtype=np.float64)

        success, rvec, tvec = cv2.solvePnP(
            self.model_points_3d,
            pts_2d,
            camera_matrix,
            self.dist_coeffs,
            rvec=rvec_init.copy(),
            tvec=tvec_init.copy(),
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success or float(tvec[2, 0]) <= 1.0:
            nose_xy = (float(pts_2d[0, 0]), float(pts_2d[0, 1]))
            return HeadPoseResult(
                yaw=0.0,
                pitch=0.0,
                roll=0.0,
                rvec=rvec_init,
                tvec=tvec_init,
                nose_point_2d=nose_xy,
                gaze_end_2d=nose_xy,
                gaze_vector_2d=(0.0, 0.0),
                reprojection_error=999.0,
                success=False,
            )

        r_cam, _ = cv2.Rodrigues(rvec)
        yaw, pitch, roll = self.rotation_matrix_to_euler(r_cam)

        # Chiếu tia hướng nhìn từ đỉnh mũi (0, 0, 0) đến (0, 0, L) lên mặt phẳng ảnh 2D
        gaze_axis_3d = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, self.gaze_arrow_length_3d]],
            dtype=np.float64,
        )
        gaze_proj, _ = cv2.projectPoints(
            gaze_axis_3d, rvec, tvec, camera_matrix, self.dist_coeffs
        )
        nose_2d = (float(pts_2d[0, 0]), float(pts_2d[0, 1]))
        gaze_end_2d = (float(gaze_proj[1, 0, 0]), float(gaze_proj[1, 0, 1]))

        dx = gaze_end_2d[0] - nose_2d[0]
        dy = gaze_end_2d[1] - nose_2d[1]
        norm = float(np.hypot(dx, dy))
        gaze_vec_2d = (dx / norm, dy / norm) if norm > 1e-6 else (0.0, 0.0)

        # Tính sai số tái chiếu trung bình trên 6 điểm mốc
        reproj_pts, _ = cv2.projectPoints(
            self.model_points_3d, rvec, tvec, camera_matrix, self.dist_coeffs
        )
        reproj_2d = reproj_pts.reshape(6, 2)
        reproj_error = float(np.mean(np.linalg.norm(reproj_2d - pts_2d, axis=1)))

        return HeadPoseResult(
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            rvec=rvec,
            tvec=tvec,
            nose_point_2d=nose_2d,
            gaze_end_2d=gaze_end_2d,
            gaze_vector_2d=gaze_vec_2d,
            reprojection_error=reproj_error,
            success=True,
        )

    # === [SECTION 5.5]: HÀM CHIẾU NGƯỢC 3D -> 2D TỔNG HỢP PHỤC VỤ KIỂM THỬ MAE/RMSE ===
    def project_synthetic_landmarks(
        self,
        yaw_deg: float,
        pitch_deg: float,
        roll_deg: float,
        image_shape: Tuple[int, int] = (480, 640),
        tvec: Optional[np.ndarray] = None,
        noise_std: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Chiếu 6 điểm mốc 3D theo góc chuẩn (ground truth) để đánh giá sai số solvePnP."""
        img_h, img_w = image_shape[0], image_shape[1]
        camera_matrix = self.build_camera_matrix(img_w, img_h)
        r_cam = self.euler_to_rotation_matrix(yaw_deg, pitch_deg, roll_deg)
        rvec, _ = cv2.Rodrigues(r_cam)
        if tvec is None:
            tvec = np.array([[0.0], [0.0], [2000.0]], dtype=np.float64)

        pts_proj, _ = cv2.projectPoints(
            self.model_points_3d, rvec, tvec, camera_matrix, self.dist_coeffs
        )
        pts_2d = pts_proj.reshape(6, 2)
        if noise_std > 0.0:
            gen = rng if rng is not None else np.random.default_rng(42)
            pts_2d = pts_2d + gen.normal(0.0, noise_std, size=pts_2d.shape)
        return pts_2d
