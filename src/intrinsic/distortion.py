"""Distortion model definitions and radial-domain validation."""

import cv2
import numpy as np
from numpy.polynomial import polynomial as poly


DISTORTION_ORDER = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")
MODEL_COUNTS = {"brown5": 5, "rational8": 8}
MODEL_LABELS = {"brown5": "5 项畸变模型", "rational8": "8 项有理畸变模型"}


def model_name(count: int) -> str:
    for name, size in MODEL_COUNTS.items():
        if size == count:
            return name
    raise ValueError("畸变系数仅支持 5 项或 8 项。")


def _minimum(coefficients: np.ndarray, maximum: float) -> float:
    """Evaluate endpoints and all real stationary points on [0, maximum]."""
    roots = poly.polyroots(poly.polyder(coefficients))
    points = [0.0, maximum]
    points.extend(float(z.real) for z in roots
                  if abs(z.imag) <= 1e-9 and 0 < z.real < maximum)
    return float(np.min(poly.polyval(points, coefficients)))


def validate_radial(model, board, image_size: tuple[int, int]) -> dict:
    """Reject radial poles/folds on rays reaching the image border and board.

    The radial part is checked continuously using polynomial extrema. Border
    round trips also check inverse convergence with tangential distortion.
    This is a model-domain check, not a held-out accuracy measurement.
    """
    coefficients = np.pad(model.D.ravel(), (0, 8 - model.D.size))
    k1, k2, _, _, k3, k4, k5, k6 = coefficients
    numerator = np.array([1.0, k1, k2, k3])
    denominator = np.array([1.0, k4, k5, k6])
    width, height = image_size
    x = np.linspace(0, width - 1, 65)
    y = np.linspace(0, height - 1, 65)
    boundary = np.concatenate((
        np.column_stack((x, np.zeros_like(x))),
        np.column_stack((x, np.full_like(x, height - 1))),
        np.column_stack((np.zeros_like(y), y)),
        np.column_stack((np.full_like(y, width - 1), y)),
    )).astype(np.float64)
    rays = cv2.undistortPointsIter(
        boundary.reshape(-1, 1, 2), model.K, model.D, None, None,
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-10),
    ).reshape(-1, 2)
    if not np.isfinite(rays).all():
        raise ValueError("畸变模型在图像边缘无法得到有限的逆映射。")
    radii_squared = [np.sum(rays ** 2, axis=1)]
    for rvec, tvec in zip(model.rvecs, model.tvecs, strict=True):
        rotation, _ = cv2.Rodrigues(rvec)
        camera = board @ rotation.T + tvec
        radii_squared.append(np.sum((camera[:, :2] / camera[:, 2:]) ** 2, axis=1))
    maximum = max(float(np.max(values)) for values in radii_squared)
    min_denominator = _minimum(denominator, maximum)
    if not np.isfinite(min_denominator) or min_denominator <= 1e-8:
        raise ValueError("有理畸变模型在有效视场内分母接近零或存在极点。")
    # d[r*N(r²)/Q(r²)]/dr = [NQ + 2r²(N'Q - NQ')]/Q².
    slope_numerator = poly.polyadd(
        poly.polymul(numerator, denominator),
        np.r_[0.0, 2 * poly.polysub(
            poly.polymul(poly.polyder(numerator), denominator),
            poly.polymul(numerator, poly.polyder(denominator)),
        )],
    )
    minimum_slope_numerator = _minimum(slope_numerator, maximum)
    if not np.isfinite(minimum_slope_numerator) or minimum_slope_numerator <= 1e-8:
        raise ValueError("畸变模型在有效视场内发生径向折返，不能作为有效标定结果。")
    domain = np.linspace(0.0, maximum, 4097)
    min_slope = float(np.min(poly.polyval(domain, slope_numerator)
                            / poly.polyval(domain, denominator) ** 2))
    points = np.column_stack((rays, np.ones(len(rays))))
    projected, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), model.K, model.D)
    error = float(np.max(np.linalg.norm(projected.reshape(-1, 2) - boundary, axis=1)))
    if not np.isfinite(error) or error > 0.05:
        raise ValueError(f"畸变模型在图像边缘的逆映射未收敛（往返误差 {error:.3f} px）。")
    return {
        "passed": True,
        "radius_max": float(np.sqrt(maximum)),
        "min_denominator": min_denominator,
        "min_radial_derivative_sampled": min_slope,
        "max_border_roundtrip_px": error,
        "method": "polynomial extrema for radial validity; 260 border samples for inverse round trip",
    }
