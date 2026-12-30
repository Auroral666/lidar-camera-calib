"""Multi-scale point-to-plane ICP for overlapping, nearly aligned road lidars."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def voxel(points, width):
    # Pack each signed 3-D cell into one integer in the cropped working volume.
    ix, iy, iz = np.floor(points.T / width).astype(np.int64)
    keys = (ix * 8192 + iy) * 8192 + iz
    _, cells, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return np.column_stack([np.bincount(cells, weights=v) / counts for v in points.T])


def crop(points):
    x, y, z = points.T
    inside = (x > 3) & (x < 55) & (np.abs(y) < 30) & (z > -6) & (z < 7)
    return points[inside]


def surfaces(target, step):
    """Estimate normals, discarding sparse and non-planar neighborhoods."""
    sample = voxel(target, step)
    if len(sample) < 500:
        raise ValueError("Too few EM4 target points")
    distances, ids = cKDTree(sample).query(sample, k=12, workers=4)
    neighbors = sample[ids]
    neighbors -= neighbors.mean(axis=1, keepdims=True)
    eigen, axes = np.linalg.eigh(neighbors.transpose(0, 2, 1) @ neighbors)
    ok = (distances[:, -1] < step * 5) & (eigen[:, 0] < 0.12 * eigen[:, 1])
    if ok.sum() < 300:
        raise ValueError("Insufficient planar EM4 neighborhoods")
    return cKDTree(sample[ok]), axes[ok, :, 0]


def move(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def register(source, target):
    pose = np.eye(4)
    steps = []
    if min(len(source), len(target)) < 500:
        raise ValueError("Insufficient finite points in overlap region")
    for step, radius, scale in [(0.28, 1.4, 0.24), (0.14, 0.6, 0.10), (0.07, 0.25, 0.04)]:
        pts = voxel(source, step)
        tree, normals = surfaces(target, step)
        converged = False
        for iteration in range(60):
            warped = move(pts, pose)
            dist, ids = tree.query(warped, distance_upper_bound=radius, workers=4)
            ok = dist < radius
            if ok.sum() < max(300, 0.15 * len(pts)):
                raise ValueError("Insufficient overlap")
            p = warped[ok]
            n = normals[ids[ok]]
            residual = np.einsum("ij,ij->i", p - tree.data[ids[ok]], n)
            # Cauchy weights downweight clutter and unmatched surfaces.
            weights = 1 / (1 + (residual / scale) ** 2)
            J = np.column_stack([np.cross(p, n), n])
            weighted = J.T * weights
            normal = weighted @ J
            if not np.isfinite(normal).all() or np.linalg.cond(normal) > 1e8:
                raise ValueError("Degenerate geometry for a six-axis fit")
            delta = np.linalg.solve(normal, -weighted @ residual)
            update = np.eye(4)
            update[:3, :3] = Rotation.from_rotvec(delta[:3]).as_matrix()
            update[:3, 3] = delta[3:]
            pose = update @ pose
            if np.linalg.norm(delta[:3]) < 1e-5 and np.linalg.norm(delta[3:]) < 0.0002:
                converged = True
                break
        steps.append({"voxel_m": step, "iterations": iteration + 1, "converged": converged,
                      "matches": int(ok.sum()), "condition": float(np.linalg.cond(normal))})
    if not converged:
        raise ValueError("Fine registration failed to converge")
    if np.linalg.norm(pose[:3, 3]) > 1 or Rotation.from_matrix(pose[:3, :3]).magnitude() > np.deg2rad(10):
        raise ValueError("Estimate outside this rig's near-aligned operating range")
    return pose, steps

def mean_pose(poses):
    """Equal weights within a recording, then equal weights across recordings."""
    matrices = np.stack(poses)
    result = np.eye(4)
    result[:3, :3] = Rotation.from_matrix(matrices[:, :3, :3]).mean().as_matrix()
    result[:3, 3] = matrices[:, :3, 3].mean(axis=0)
    return result


def difference(pose, reference):
    relative = Rotation.from_matrix(pose[:3, :3]) * Rotation.from_matrix(reference[:3, :3]).inv()
    delta = pose[:3, 3] - reference[:3, 3]
    return {"rotation_deg": float(np.degrees(relative.magnitude())),
            "translation_cm": float(np.linalg.norm(delta) * 100),
            "delta_xyz_m": delta.tolist()}


def evaluate(source, target, poses):
    """Use every cropped LARK2 return, with no distance-based rejection."""
    tree = cKDTree(target)
    return {name: tree.query(move(source, pose), workers=4)[0] for name, pose in poses.items()}


def summarize(arrays):
    distances = np.concatenate(arrays)
    return {"points": len(distances), "median_nn_cm": float(np.median(distances) * 100),
            "p90_nn_cm": float(np.percentile(distances, 90) * 100),
            "within_10cm_pct": float(100 * np.mean(distances <= 0.10))}
