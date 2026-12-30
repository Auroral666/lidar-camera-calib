"""Per-recording EM4 calibration. No reference extrinsic or pose from another scene."""
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "common" / "em4_camera"))
from alignment import AXES, features, objective, response_maps, transform
from run import difference, project

LIMITS = np.array([2.5] * 3 + [2.] * 3)
# Angles are in degrees, translations in units of 0.25 m. Optical depth is weakly
# constrained by distant features. Regularize toward coincident sensor origins.
PENALTY = np.array([.25, .25, .25, 1., 1., 3.])


def refine(clouds, responses, K, D, starts, weights, *, fine):
    scales, suppression, alpha, budget = (
        ((2, 1), .60, .0008, 18000) if fine else ((7, 3), .85, .0015, 6000))
    bounds = list(zip(-LIMITS, LIMITS))
    states = [(p, []) for p in starts]
    for sigma in scales:
        terms = []
        for cloud, raw in zip(clouds, responses):
            if len(cloud) < 50:
                continue
            smooth = cv2.GaussianBlur(raw, (0, 0), sigma)
            background = cv2.GaussianBlur(raw, (0, 0), min(16, sigma * 2.5))
            field = smooth - suppression * background
            field[:2, :] = field[-2:, :] = field[:, :2] = field[:, -2:] = 0
            sample = cloud[::max(1, len(cloud) // budget)]
            terms.append((sample @ AXES.T, field))
        for i, (params, trace) in enumerate(states):
            if params is None:
                continue
            weighted = [(pts, field, w) for (pts, field), w in
                        zip(terms, (1., weights[i])) if w > 0]

            def loss(x):
                cost, grad = objective(x, weighted, K, D)
                reg = alpha * PENALTY * x
                return cost + reg @ x, grad + 2 * reg

            opt = minimize(loss, params, method="L-BFGS-B", jac=True, bounds=bounds,
                           options={"maxiter": 60, "maxls": 40, "ftol": 1e-9})
            ok = bool(opt.success and np.isfinite(opt.x).all() and np.isfinite(opt.fun))
            trace.append(dict(sigma=sigma, score=-float(opt.fun) if ok else None,
                              parameters=opt.x.tolist() if ok else None,
                              status=str(opt.message)))
            states[i] = (opt.x if ok else None, trace)
    return states


def road_support(points, response, p, K, D):
    if p is None or len(points) < 50:
        return 0.
    uv = (project(points, transform(p), K, D) - .5) / 2
    valid = ((uv >= 0) & (uv < np.array(response.shape[::-1]))).all(axis=1)
    x, y = uv[valid].astype(int).T
    return float(response[y, x].sum() / len(points))


def solve_group(scan, gray, K, D):
    clouds = features(scan)
    maps = response_maps(gray)
    coarse = refine(clouds, maps, K, D, [np.zeros(6), np.zeros(6)], [0., .22], fine=False)
    support = [road_support(clouds[1], maps[1], p, K, D) for p, _ in coarse]
    road_weight = min(.22, 1.4 * max(support))
    fine = refine(clouds, maps, K, D, [p for p, _ in coarse], [road_weight] * 2, fine=True)
    info = dict(contours=len(clouds[0]), road_points=len(clouds[1]), support=support,
                road_weight=road_weight, paths=[a[1] + b[1] for a, b in zip(coarse, fine)])
    usable = [i for i, (p, _) in enumerate(fine)
              if p is not None and np.all(np.abs(p) < LIMITS - 1e-6)]
    if not usable:
        return None, info
    best = max(usable, key=lambda i: fine[i][1][-1]["score"])
    info["selected"] = best
    return transform(fine[best][0]), info


def consensus(poses):
    """Require a strict majority within 0.25 degrees and 8 cm of a common medoid."""
    valid = [i for i, p in enumerate(poses) if p is not None]
    neighbors = {}
    for i in valid:
        distances = {j: difference(poses[i], poses[j]) for j in valid}
        neighbors[i] = [j for j, d in distances.items()
                        if d["angle_deg"] <= .25 and d["translation_cm"] <= 8.]
    keep = max(neighbors.values(), key=len, default=[])
    if len(keep) <= len(poses) // 2:
        return None, []
    stack = np.stack([poses[i] for i in keep])
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_matrix(stack[:, :3, :3]).mean().as_matrix()
    pose[:3, 3] = stack[:, :3, 3].mean(axis=0)
    return pose, keep
