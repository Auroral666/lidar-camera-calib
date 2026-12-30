"""Compute initial camera intrinsics and board poses from planar homographies."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class Calibration:
    K: np.ndarray
    D: np.ndarray
    rvecs: np.ndarray
    tvecs: np.ndarray


def board_points(pattern: tuple[int, int], square_mm: float) -> np.ndarray:
    cols, rows = pattern
    y, x = np.indices((rows, cols))
    points = np.zeros((rows * cols, 3))
    points[:, :2] = np.column_stack((x.ravel(), y.ravel())) * square_mm
    return points


def _normalize(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    mean_distance = np.linalg.norm(points - center, axis=1).mean()
    if mean_distance <= np.finfo(float).eps:
        raise ValueError("角点坐标退化，无法计算单应矩阵。")
    scale = np.sqrt(2) / mean_distance
    transform = np.eye(3)
    transform[0, 0] = transform[1, 1] = scale
    transform[:2, 2] = -scale * center
    return (points - center) * scale, transform


def _homography(plane: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Normalized direct linear transform, from board plane to image plane."""
    xy, source = _normalize(plane)
    uv, target = _normalize(pixels)
    n = len(xy)
    xy1 = np.column_stack((xy, np.ones(n)))
    system = np.zeros((2 * n, 9))
    system[0::2, :3] = xy1
    system[1::2, 3:6] = xy1
    system[0::2, 6:] = -uv[:, :1] * xy1
    system[1::2, 6:] = -uv[:, 1:] * xy1
    _, singular_values, vt = np.linalg.svd(system, full_matrices=False)
    if singular_values[-2] <= singular_values[0] * 1e-12:
        raise ValueError("角点分布退化，无法计算单应矩阵。")
    return np.linalg.solve(target, vt[-1].reshape(3, 3) @ source)


def _constraint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Coefficients of a.T @ B @ b, with B[0, 1] = 0 for zero skew.
    return np.array([
        a[0] * b[0], a[1] * b[1], a[0] * b[2] + a[2] * b[0],
        a[1] * b[2] + a[2] * b[1], a[2] * b[2],
    ])


def _initial_intrinsics(
    board: np.ndarray, image_points: np.ndarray, image_size: tuple[int, int]
) -> np.ndarray:
    # Use one common image transform for all frames to condition the linear solve.
    center = np.asarray(image_size) / 2
    scale = max(image_size)
    constraints = []
    for points in image_points:
        H = _homography(board[:, :2], (points - center) / scale)
        h1, h2 = (H[:, :2] / np.linalg.norm(H[:, :2])).T
        for row in (_constraint(h1, h2), _constraint(h1, h1) - _constraint(h2, h2)):
            norm = np.linalg.norm(row)
            if norm > 1e-12:
                constraints.append(row / norm)

    if len(constraints) < 5:
        raise ValueError("单应约束不足，请增加上下、左右不同倾角的棋盘帧。")
    _, singular_values, vt = np.linalg.svd(constraints, full_matrices=False)
    if singular_values[-2] <= singular_values[0] * 1e-8:
        raise ValueError("单应约束退化，请增加上下、左右不同倾角的棋盘帧。")

    b11, b22, b13, b23, b33 = vt[-1]
    B = np.array([[b11, 0, b13], [0, b22, b23], [b13, b23, b33]])
    if B[0, 0] < 0:
        B = -B  # The homogeneous solution has an arbitrary sign.
    try:
        K_normalized = np.linalg.inv(np.linalg.cholesky(B).T)
    except np.linalg.LinAlgError as exc:
        raise ValueError("无法从单应矩阵恢复有效内参；请检查角点并增加倾斜姿态。") from exc
    image_transform_inv = np.array([
        [scale, 0, center[0]], [0, scale, center[1]], [0, 0, 1],
    ])
    K = image_transform_inv @ K_normalized
    return K / K[2, 2]


def initialize(
    board: np.ndarray, image_points: np.ndarray, image_size: tuple[int, int],
    distortion_count: int = 8,
) -> Calibration:
    if distortion_count not in (5, 8):
        raise ValueError("畸变系数数量必须为 5 或 8。")
    if len(image_points) < 3:
        raise ValueError("张正友初值至少需要三张姿态不同的棋盘图像。")
    K = _initial_intrinsics(board, image_points, image_size)
    D = np.zeros(distortion_count)
    rotations, translations = [], []
    for corners in image_points:
        ok, rvec, tvec = cv2.solvePnP(board, corners, K, D)
        if not ok:
            raise ValueError("无法用初始内参求解棋盘位姿，请检查角点对应关系。")
        rotations.append(rvec.ravel())
        translations.append(tvec.ravel())
    return Calibration(K, D, np.asarray(rotations), np.asarray(translations))
