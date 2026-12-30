"""Road-scene edge alignment inspired by OpenCalib lidar2camera/auto_calib.

This implementation fits EM4 depth contours and road reflectance features to
image gradients and bright markings. No semantic network or labeled pose needed.
"""
import warnings

from bag_reader import read_pair

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

# EM4 forward/left/up to optical right/down/forward, coincident origins.
AXES = np.array([[0., -1, 0], [0, 0, -1], [1, 0, 0]])
TRANSLATION_SCALE = 0.25  # metres per solver unit, for conditioning


def aggregate(stream, pairs, size):
    """Median fusion requires a stationary rig and a fixed scanning grid."""
    scans, images = zip(*(read_pair(stream, pair, size) for pair in pairs))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        scan = np.nanmedian(scans, axis=0)
    image = np.median(images, axis=0).astype(np.uint8)
    return scan, image


def features(scan):
    xyz = scan[:, :, :3]
    x, y, z = xyz.transpose(2, 0, 1)
    visible = (x > 5) & (x < 85) & (np.abs(y) < 1.08 * x)
    # Keep foreground sides of depth jumps or silhouettes against missing returns.
    depth = np.nan_to_num(x, nan=200.)
    far = cv2.dilate(depth, np.ones((3, 3), np.uint8))
    contour = visible & (far > depth * 1.13 + 0.6)
    contour &= cv2.boxFilter(contour.astype("f"), -1, (5, 7), normalize=False) >= 4

    # Recover local road slope, then select clustered bright ground returns.
    road = visible & (x < 28) & (np.abs(y) < 5.5) & (z < -1.5)
    for _ in range(3):
        if road.sum() < 500:
            raise ValueError("Insufficient ground returns")
        design = np.column_stack([x[road], y[road], np.ones(road.sum())])
        plane = np.linalg.lstsq(design, z[road], rcond=None)[0]
        height = z - plane[0] * x - plane[1] * y - plane[2]
        road = visible & (x < 33) & (np.abs(y) < 6) & (np.abs(height) < 0.07)
    marking = road & (scan[:, :, 3] >= 10)
    marking &= cv2.boxFilter(marking.astype("f"), -1, (3, 5), normalize=False) >= 4
    edges = xyz[contour & (height > 0.25)].astype(float)
    if len(edges) < 500:
        raise ValueError("Insufficient foreground contours")
    return edges, xyz[marking].astype(float)


def transform(params):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec(np.deg2rad(params[:3])).as_matrix() @ AXES
    pose[:3, 3] = params[3:] * TRANSLATION_SCALE
    return pose


def sample(field, uv):
    """Bilinear image values and exact piecewise derivatives. Border is zero."""
    x, y = uv.T
    i = np.floor(x).astype(int).clip(0, field.shape[1] - 2)
    j = np.floor(y).astype(int).clip(0, field.shape[0] - 2)
    a, b = x - i, y - j
    q, r = field[j, i], field[j, i + 1]
    s, t = field[j + 1, i], field[j + 1, i + 1]
    top = q + a * (r - q)
    bottom = s + a * (t - s)
    return top + b * (bottom - top), (1 - b) * (r - q) + b * (t - s), bottom - top


def response_maps(gray):
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.1)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    gradient = np.clip((cv2.magnitude(gx, gy) - 22) / 110, 0, 1)
    contrast = smooth.astype("f") - cv2.GaussianBlur(smooth, (0, 0), 15)
    return gradient, np.clip((contrast - 12) / 60, 0, 1)


def objective(params, terms, K, D):
    # Optimize three rotation-vector corrections and three translations.
    cost = 0.
    derivative = np.zeros(6)
    for points, field, weight in terms:
        pixels, jac = cv2.projectPoints(points, np.radians(params[:3]),
                                         params[3:] * TRANSLATION_SCALE, K, D)
        uv = (pixels.reshape(-1, 2) - 0.5) / 2  # half-resolution sample centers
        values, du, dv = sample(field, uv)
        scale = -weight / len(points)
        cost += values.sum() * scale
        slopes = np.column_stack([du, dv]).ravel()
        derivative += np.einsum("i,ij->j", slopes, jac[:, :6]) * scale / 2
    derivative[:3] *= np.pi / 180
    derivative[3:] *= TRANSLATION_SCALE
    return cost, derivative


def solve(gray, clouds, K, D):
    params = np.zeros(6)
    responses = response_maps(gray)
    bounds = [(-2.5, 2.5)] * 3 + [(-2., 2.)] * 3
    for sigma in (18, 9, 4, 2, 1):
        terms = []
        for cloud, raw, weight in zip(clouds, responses, (1., 0.2)):
            if len(cloud) < 50:
                continue
            field = cv2.GaussianBlur(raw, (0, 0), sigma)
            field[:2, :] = field[-2:, :] = field[:, :2] = field[:, -2:] = 0
            terms.append((cloud @ AXES.T, field, weight))
        result = minimize(objective, params, args=(terms, K, D), jac=True,
                          method="L-BFGS-B", bounds=bounds,
                          options={"ftol": 1e-10, "maxiter": 80, "maxls": 40})
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError(f"Optimization at {sigma}px failed: {result.message}")
        params = result.x
    if any(abs(x) >= hi - 1e-6 for x, (_, hi) in zip(params, bounds)):
        raise RuntimeError("Pose reached the allowed search boundary")
    return transform(params)
