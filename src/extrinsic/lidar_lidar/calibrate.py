"""Independent LARK2 -> EM4 registration on stationary recordings."""
import os
import sys
import json
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from lidar2lidar import __main__ as data
from lidar2lidar.registration import (move, register, mean_pose, difference, surfaces, voxel)

KEY = "T_em4_from_lark2"
RESULTS = HERE.parents[2] / "outputs" / "外参标定结果" / "双激光雷达"


def split(path):
    frames = data.index_bag(path, None, secondary=data.LARK2)
    size = int(np.prod(data.SCAN_SHAPE)) * data.POINT_STEP[data.LIDAR]
    pairs = [p for p in data.match(frames, 50, secondary=data.LARK2) if p[0].size == size]
    if len(pairs) < 5:
        raise ValueError("Need five complete matched scans")
    sample = [pairs[i] for i in np.linspace(0, len(pairs) - 1, 5).round().astype(int)]
    if any(len({p[k] for p in sample}) != 5 for k in (0, 1)):
        raise ValueError("Frame leakage")
    return sample[::2], sample[1::2]


def plane_diagnostics(source, target, pose):
    # Estimate horizontal versus vertical constraints at the original fine scale.
    tree, normals = surfaces(target, .07)
    pts = move(voxel(source, .07), pose)
    d, ids = tree.query(pts, distance_upper_bound=.25, workers=3)
    valid = d < .25
    p, j = pts[valid], ids[valid]
    n = normals[j]
    residual = np.einsum("ij,ij->i", p - tree.data[j], n)
    weights = 1 / (1 + (residual / .04)**2)
    axes = np.argmax(np.abs(n), axis=1)
    share = np.bincount(axes, weights=weights, minlength=3) / weights.sum()
    J = np.c_[np.cross(p, n), n]
    H = (J.T * weights) @ J
    # Eliminate infinitesimal rotations before measuring translation anisotropy.
    S = H[3:, 3:] - H[3:, :3] @ np.linalg.solve(H[:3, :3], H[:3, 3:])
    ev, directions = np.linalg.eigh(S)
    return dict(normal_weight_xyz=share.tolist(), weak_direction=directions[:, 0].tolist(),
                condition=float(ev[-1] / ev[0]), matches=int(valid.sum()))


def refine(source, tree, seed, *, rotation_only=False, use_range=True):
    """Robust weighted absolute orientation on the original (unvoxelized) returns."""
    pose = seed.copy()
    r2 = np.einsum("ij,ij->i", source, source)
    base = np.ones(len(source)) if rotation_only or not use_range else 1 / (1 + r2 / 16.**2)
    cutoff, scale = (.22, .10) if rotation_only else (.50, .25)
    for it in range(65):
        warped = move(source, pose)
        dist, ids = tree.query(warped, distance_upper_bound=cutoff, workers=3)
        ok = dist < cutoff
        if ok.sum() < max(500, .20 * len(source)):
            raise ValueError("Not enough overlapping returns")
        x, y = source[ok].astype(float), tree.data[ids[ok]]
        w = base[ok] / (1 + (dist[ok] / scale)**2)
        w = w / w.sum()
        if rotation_only:
            cov = ((y - seed[:3, 3]) * w[:, None]).T @ x
        else:
            mx, my = w @ x, w @ y
            cov = ((y - my) * w[:, None]).T @ (x - mx)
        u, sv, vt = np.linalg.svd(cov)
        if not np.isfinite(sv).all() or sv[1] < 1e-5 * sv[0]:
            raise ValueError("Ill-conditioned rigid fit")
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
        updated = np.eye(4)
        updated[:3, :3] = u @ vt
        updated[:3, 3] = seed[:3, 3] if rotation_only else my - updated[:3, :3] @ mx
        dt = np.linalg.norm(updated[:3, 3] - pose[:3, 3])
        da = Rotation.from_matrix(updated[:3, :3] @ pose[:3, :3].T).magnitude()
        pose = updated
        if dt < .00015 and da < 1e-5:
            break
    else:
        raise ValueError("Raw-point refinement did not converge")
    if np.linalg.norm(pose[:3, 3]) > 1 or Rotation.from_matrix(pose[:3,:3]).magnitude() > np.deg2rad(10):
        raise ValueError("Outside near-aligned mounting range")
    return pose, dict(iterations=it+1, matches=int(ok.sum()), final_step_m=float(dt),
                      final_step_rad=float(da))


def run(path):
    train, held = split(path)
    trials = []
    with path.open("rb") as stream:
        for pair in train:
            trial = data.describe(pair)
            trials.append(trial)
            source, target = data.clouds(stream, pair)
            try:
                start, _ = register(source, target)
                trial["original"] = start.tolist()
                if len(trials) == 1:
                    trial["geometry"] = plane_diagnostics(source, target, start)
                tree = cKDTree(target)
                raw, trial["raw_step"] = refine(source, tree, start)
                trial["raw"] = raw.tolist()
                final, trial["angular_step"] = refine(source, tree, raw, rotation_only=True)
                trial["refined"] = final.tolist()
            except (ValueError, np.linalg.LinAlgError) as exc:
                trial["failure"] = str(exc)
                print(path.name, "rejected trial", str(exc), flush=True)
    row = dict(bag=path.name, trials=trials, holdout_frames=[data.describe(p) for p in held],
               translation_unit="m", direction=KEY)
    for field in ("original", "raw", "refined"):
        matrices = [np.array(t[field]) for t in trials if field in t]
        if len(matrices) < 2:
            continue
        mean = mean_pose(matrices)
        row[field] = mean.tolist()
        row[field+"_deviations"] = [difference(p, mean) for p in matrices]
    if "raw" in row:
        # Default to the more stable rotation. Preserve angular-only polishing separately.
        row[KEY] = row["raw"]
        row["selected_method"] = "raw"
        print(path.name, len(row["raw_deviations"]), "xyz cm",
              np.round(100*np.array(row[KEY])[:3,3], 3), flush=True)
    else:
        print(path.name, "insufficient converged trials", flush=True)
    (RESULTS / (path.stem+".json")).write_text(json.dumps(row, indent=2, allow_nan=False),
                                                encoding="utf-8")
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", nargs="+", type=Path)
    args = parser.parse_args()
    paths = args.bag or sorted(data.DEFAULT_DATA.glob("*.bag"))
    if not paths or len({p.name for p in paths}) != len(paths):
        parser.error("Need distinct recording names")
    RESULTS.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(run, paths))
    if any(KEY not in row for row in rows):
        raise SystemExit("At least one recording failed. Inspect the per-recording JSON files.")
    sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
    from combined_export import publish
    publish(rows=rows, key=KEY)
