"""Jointly refine intrinsics, distortion and each board pose with LM."""

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.optimize import least_squares

from calibration import Calibration
from distortion import model_name, validate_radial


@dataclass(frozen=True, slots=True)
class Refinement:
    model: Calibration
    rms_before_px: float
    rms_after_px: float
    view_rms_px: np.ndarray
    projected_points: np.ndarray
    function_evaluations: int
    message: str
    warm_start_model: Calibration | None = None
    warm_start_rms_px: float | None = None
    radial_validation: dict | None = None


def _pack(model: Calibration) -> np.ndarray:
    K = model.K
    intrinsics = [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]
    poses = np.column_stack((model.rvecs, model.tvecs))
    return np.concatenate((intrinsics, model.D.ravel(), poses.ravel()))


def _unpack(parameters: np.ndarray, distortion_count: int) -> Calibration:
    fx, fy, cx, cy = parameters[:4]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    shared_count = 4 + distortion_count
    poses = parameters[shared_count:].reshape(-1, 6)
    return Calibration(K, parameters[4:shared_count], poses[:, :3], poses[:, 3:])


def _rms(residuals: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(residuals.reshape(-1, 2) ** 2, axis=1))))


def _refine_once(
    board: np.ndarray, image_points: np.ndarray, initial: Calibration
) -> Refinement:
    """Minimize the sum of squared (du, dv) across all frames and points."""
    board = np.ascontiguousarray(board, dtype=np.float64)
    image_points = np.ascontiguousarray(image_points, dtype=np.float64)
    x0 = _pack(initial)
    distortion_count = initial.D.size
    model_name(distortion_count)
    shared_count = 4 + distortion_count
    rows_per_view = 2 * len(board)
    residual_count = image_points.size
    if residual_count < x0.size:
        raise ValueError("重投影观测不足，无法同时优化内参、畸变和每帧位姿。")

    def evaluate(parameters: np.ndarray, jacobian: bool) -> np.ndarray:
        model = _unpack(parameters, distortion_count)
        result = (
            np.zeros((residual_count, parameters.size))
            if jacobian else np.empty(residual_count)
        )
        for i, (rvec, tvec) in enumerate(zip(model.rvecs, model.tvecs, strict=True)):
            projected, derivatives = cv2.projectPoints(board, rvec, tvec, model.K, model.D)
            rows = slice(i * rows_per_view, (i + 1) * rows_per_view)
            if jacobian:
                # OpenCV: six pose columns, four intrinsics, then all D columns.
                result[rows, :shared_count] = derivatives[:, 6:10 + distortion_count]
                start = shared_count + 6 * i
                result[rows, start:start + 6] = derivatives[:, :6]
            else:
                result[rows] = (projected.reshape(-1, 2) - image_points[i]).ravel()
        return result

    before = _rms(evaluate(x0, False))
    solution = least_squares(
        lambda x: evaluate(x, False), x0,
        jac=lambda x: evaluate(x, True), method="lm", x_scale="jac",
        max_nfev=1000 if distortion_count == 8 else 200,
    )
    if not solution.success or not np.isfinite(solution.x).all():
        raise ValueError(f"非线性优化未收敛：{solution.message}")
    model = _unpack(solution.x, distortion_count)
    if model.K[0, 0] <= 0 or model.K[1, 1] <= 0:
        raise ValueError("非线性优化产生了非正焦距，请检查输入帧。")
    for rvec, tvec in zip(model.rvecs, model.tvecs, strict=True):
        rotation, _ = cv2.Rodrigues(rvec)
        if np.any(board @ rotation[2] + tvec[2] <= 0):
            raise ValueError("非线性优化将棋盘投到了相机后方，请检查输入帧。")

    residuals = solution.fun.reshape(image_points.shape)
    after = _rms(residuals)
    if not np.isfinite(after) or after > before + 1e-8:
        raise ValueError("非线性优化未能降低重投影误差。")
    view_rms = np.sqrt(np.mean(np.sum(residuals ** 2, axis=2), axis=1))
    return Refinement(
        model, before, after, view_rms, image_points + residuals,
        solution.nfev, solution.message,
    )


def refine(
    board: np.ndarray, image_points: np.ndarray, initial: Calibration,
    image_size: tuple[int, int] | None = None,
) -> Refinement:
    """Solve Brown5 first, then jointly optimize all eight rational coefficients."""
    model_name(initial.D.size)
    if initial.D.size == 5:
        return _refine_once(board, image_points, initial)
    baseline = _refine_once(board, image_points, replace(initial, D=initial.D[:5].copy()))
    start = replace(baseline.model, D=np.r_[baseline.model.D, np.zeros(3)])
    final = _refine_once(board, image_points, start)
    validation = validate_radial(final.model, board, image_size) if image_size else None
    return replace(
        final, rms_before_px=baseline.rms_before_px,
        function_evaluations=baseline.function_evaluations + final.function_evaluations,
        warm_start_model=baseline.model, warm_start_rms_px=baseline.rms_after_px,
        radial_validation=validation,
    )
