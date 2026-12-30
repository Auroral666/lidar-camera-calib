"""Standalone EM4 -> camera optical calibration on a stationary road recording."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from alignment import aggregate, features, solve, transform
from bag_reader import CAMERA, LIDAR, SCAN_SHAPE, index_bag, match, read_pair

HERE = Path(__file__).resolve().parent
DEFAULT_BAG = HERE.parents[2] / "data" / "bags" / "2026-11-06-10-57-37.bag"


def describe(pair):
    scan, image = pair
    return {"lidar_frame": scan.number, "image_frame": image.number,
            "lidar_seq": scan.sequence, "image_seq": image.sequence,
            "abs_dt_ms": abs(scan.stamp_ns - image.stamp_ns) / 1e6}


def difference(estimate, other):
    # Supplier rotation is slightly non-orthogonal. Project onto SO(3) for
    # angular distance only. Pixel projection uses the original matrix.
    relative = Rotation.from_matrix(estimate[:3, :3]) * Rotation.from_matrix(other[:3, :3]).inv()
    delta = estimate[:3, 3] - other[:3, 3]
    return {"angle_deg": float(np.degrees(relative.magnitude())),
            "translation_cm": float(np.linalg.norm(delta) * 100),
            "delta_xyz_m": delta.tolist()}


def fit(stream, train, size, K, D):
    solutions = []
    groups = []
    for offset in range(3):
        group = train[offset::3]
        scan, color = aggregate(stream, group, size)
        clouds = features(scan)
        pose = solve(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), clouds, K, D)
        solutions.append(pose)
        groups.append({"pairs": list(map(describe, group)), "edge_count": len(clouds[0]),
                       "reflective_count": len(clouds[1]), "pose": pose.tolist()})
    mean = np.eye(4)
    mean[:3, :3] = Rotation.from_matrix(np.array(solutions)[:, :3, :3]).mean().as_matrix()
    mean[:3, 3] = np.mean(np.array(solutions)[:, :3, 3], axis=0)
    for group, pose in zip(groups, solutions):
        group["difference_to_mean"] = difference(pose, mean)
    return mean, groups


def project(points, pose, K, D):
    camera = points @ pose[:3, :3].T + pose[:3, 3]
    return cv2.projectPoints(camera, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)


def evaluate(stream, held, size, K, D, poses):
    # Common field of view so all poses are evaluated on identical returns.
    distances = {key: [] for key in poses}
    shifts = []
    preview = None
    for pair in held:
        scan, image = read_pair(stream, pair, size)
        points, _ = features(scan)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.1), 40, 90, L2gradient=True)
        distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
        uv = {name: project(points, pose, K, D) for name, pose in poses.items()}
        inside = np.ones(len(points), dtype=bool)
        for pixels in uv.values():
            inside &= ((pixels >= 1) & (pixels < np.array(size) - 2)).all(axis=1)
        if inside.sum() < 500:
            raise ValueError("Too few held-out contours in the shared field of view")
        shifts.append(np.linalg.norm(uv["estimate"][inside] - uv["reference"][inside], axis=1))
        panels = []
        for name, pixels in uv.items():
            xy = np.rint((pixels[inside] - 0.5) / 2).astype(int)
            distances[name].append(2 * distance[xy[:, 1], xy[:, 0]])
            if preview is None:
                panel = image.copy()
                panel[xy[:, 1], xy[:, 0]] = (50, 245, 30)
                panel = cv2.resize(panel, (1330, 642), interpolation=cv2.INTER_AREA)
                cv2.rectangle(panel, (0, 0), (320, 39), (20, 20, 20), -1)
                cv2.putText(panel, name.upper() + "  EM4 edges", (10, 27),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(panel)
        if preview is None:
            preview = np.vstack(panels)
    metrics = {}
    for name, arrays in distances.items():
        values = np.concatenate(arrays)
        metrics[name] = {"median_nearest_edge_px": float(np.median(values)),
                         "within_6px_percent": float(100 * np.mean(values <= 6)),
                         "per_frame_median_px": [float(np.median(a)) for a in arrays]}
    shift = np.concatenate(shifts)
    return {"pairs": list(map(describe, held)), "edge_proximity_full_size_px": metrics,
            "projected_edge_points": len(shift),
            "estimate_vs_reference_pixel_shift": {"median": float(np.median(shift)),
                                                   "p90": float(np.percentile(shift, 90))}}, preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, default=DEFAULT_BAG)
    parser.add_argument("--baseline", type=Path, default=HERE.parents[2] / "data" / "experiment_baseline(1).json")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    cv2.setNumThreads(4)
    camera = json.loads(args.baseline.read_text(encoding="utf-8-sig"))["camera"]
    size = camera["image_size_roi"]
    K = np.array(camera["K_ROI"], dtype=float)
    D = np.array(camera["D"], dtype=float)
    if camera["D_order"] != ["k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"]:
        raise ValueError("Expected OpenCV rational8 coefficient order")
    frames = index_bag(args.bag, size)
    pairs = match(frames)
    full = [pair for pair in pairs if pair[0].size == 16 * np.prod(SCAN_SHAPE)]
    if len(full) < 20:
        raise ValueError("Need at least 20 complete synchronized scans of the stationary rig")
    with args.bag.open("rb") as stream:
        estimate, groups = fit(stream, full[:-5], size, K, D)
        # Only now look up the reference extrinsic, never passed to fit().
        baseline = json.loads(args.baseline.read_text(encoding="utf-8-sig"))
        reference = np.array(baseline["all_pairwise_transforms"]["T_camera_optical_from_em4"]["matrix"])
        poses = {"initial": transform(np.zeros(6)), "estimate": estimate, "reference": reference}
        metrics, preview = evaluate(stream, full[-5:], size, K, D, poses)
    report = {
        "bag": args.bag.name, "baseline_id": baseline["baseline_id"],
        "reference_direction_status": baseline["direction_status"],
        "source_frame": "em4", "target_frame": "camera_optical", "translation_unit": "m",
        "topics": {topic: len(frames[topic]) for topic in (LIDAR, CAMERA)},
        "pair_limit_ms": 10, "matched": len(pairs), "full_scans": len(full),
        "discarded_incomplete": [describe(pair) for pair in pairs if pair not in full],
        "frame_numbering": "one-based within each topic",
        "K_ROI": K.tolist(), "D": D.tolist(), "image_size": size,
        "initial": poses["initial"].tolist(), "T_camera_optical_from_em4": estimate.tolist(),
        "reference": reference.tolist(), "difference": difference(estimate, reference),
        "independent_fits": groups, "same_scene_validation": metrics,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    encoded, jpg = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not encoded:
        raise IOError("Failed to encode overlay")
    result = json.dumps(report, indent=2, allow_nan=False)
    for name, payload in [("overlay.jpg", jpg.tobytes()), ("result.json", result.encode())]:
        target = args.output / name
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_bytes(payload)
        tmp.replace(target)
    print("T_camera_optical_from_em4 (m):")
    print(estimate)
    print(report["difference"])
    print(metrics["edge_proximity_full_size_px"])
    print(metrics["estimate_vs_reference_pixel_shift"])
    print(args.output)


if __name__ == "__main__":
    main()
