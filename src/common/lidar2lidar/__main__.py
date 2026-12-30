"""Run from the project directory with python -m lidar2lidar."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from em4_camera.bag_reader import (
    LARK2, LIDAR, POINT_STEP, SCAN_SHAPE, index_bag, match, read_exact,
)
from .registration import crop, difference, evaluate, mean_pose, register, summarize
from .visualize import overlay

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parents[2] / "data" / "bags"
DEFAULT_REFERENCE = HERE.parents[2] / "data" / "experiment_baseline(1).json"


def clouds(stream, pair):
    def unpack(frame, topic):
        stream.seek(frame.offset)
        values = np.frombuffer(read_exact(stream, frame.size), dtype="<f4")
        points = values.reshape(-1, POINT_STEP[topic] // 4)[:, :3]
        return crop(points)

    em4, lark = pair
    return unpack(lark, LARK2), unpack(em4, LIDAR)


def describe(pair):
    em4, lark = pair
    return {"em4_frame": em4.number, "lark2_frame": lark.number,
            "em4_sequence": em4.sequence, "lark2_sequence": lark.sequence,
            "dt_ms_lark2_minus_em4": (lark.stamp_ns - em4.stamp_ns) / 1e6}


def fit_scene(path, limit_ms):
    frames = index_bag(path, None, secondary=LARK2)
    pairs = match(frames, limit_ms, secondary=LARK2)
    expected = int(np.prod(SCAN_SHAPE)) * POINT_STEP[LIDAR]
    complete = [pair for pair in pairs if pair[0].size == expected]
    if len(complete) < 5:
        raise ValueError(f"{path.name}: need 5 matched complete EM4 frames, got {len(complete)}")
    # Deterministic, non-overlapping training (0,2,4) and evaluation (1,3).
    selected = [complete[i] for i in np.linspace(0, len(complete) - 1, 5).round().astype(int)]
    estimates = []
    trials = []
    with path.open("rb") as stream:
        for pair in selected[::2]:
            trial = describe(pair)
            try:
                transform, stages = register(*clouds(stream, pair))
            except (ValueError, np.linalg.LinAlgError) as err:
                trial["failure"] = str(err)
            else:
                trial["stages"] = stages
                trial["T_em4_from_lark2"] = transform.tolist()
                estimates.append(transform)
            trials.append(trial)
    if len(estimates) < 2:
        raise ValueError(f"{path.name}: too few converged trials: {trials}")
    estimate = mean_pose(estimates)
    scene = {"bag": path.name, "matched": len(pairs), "complete": len(complete),
             "trials": trials, "T_em4_from_lark2": estimate.tolist(),
             "repeatability": [difference(pose, estimate) for pose in estimates],
             "holdout_frames": [describe(pair) for pair in selected[1::2]]}
    return scene, estimate, selected[1::2]


def load_reference(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    entry = data["all_pairwise_transforms"]["T_em4_from_lark2"]
    if entry["source_frame"] != "lark2" or entry["target_frame"] != "em4":
        raise ValueError("Reference frame direction must be lark2 -> em4")
    matrix = np.array(entry["matrix"], dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Invalid reference pose")
    return matrix


def validate(paths, fits, poses):
    totals = defaultdict(list)
    preview = None
    for path, (scene, estimate, held) in zip(paths, fits, strict=True):
        if "reference" in poses:
            scene["vs_reference"] = difference(estimate, poses["reference"])
        scene["vs_combined"] = difference(estimate, poses["combined"])
        values = defaultdict(list)
        with path.open("rb") as stream:
            for pair in held:
                source, target = clouds(stream, pair)
                distances = evaluate(source, target, {**poses, "scene": estimate})
                for key, array in distances.items():
                    values[key].append(array)
                    totals[key].append(array)
                if preview is None:
                    preview = overlay(source, target, poses, path.name)
        scene["validation"] = {key: summarize(parts) for key, parts in values.items()}
    return {key: summarize(parts) for key, parts in totals.items()}, preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, nargs="+", help="One or more stationary ROS1 bags")
    parser.add_argument("--max-dt-ms", type=float, default=50)
    parser.add_argument("--baseline", type=Path,
                        default=DEFAULT_REFERENCE if DEFAULT_REFERENCE.exists() else None)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    paths = args.bag or sorted(DEFAULT_DATA.glob("*.bag"))
    if not paths or len({path.resolve() for path in paths}) != len(paths):
        parser.error("Provide one or more distinct ROS bags")
    if not 0 < args.max_dt_ms <= 100:
        parser.error("Time limit must be in (0, 100] ms")
    fits = []
    for path in paths:
        result = fit_scene(path, args.max_dt_ms)
        fits.append(result)
        print(path.name, "converged:", len(result[0]["repeatability"]), "/ 3", flush=True)
    combined = mean_pose([fit[1] for fit in fits])
    poses = {"initial": np.eye(4), "combined": combined}
    report = {"source_frame": "lark2", "source_topic": LARK2, "target_frame": "em4",
              "target_topic": LIDAR, "translation_unit": "m", "max_dt_ms": args.max_dt_ms,
              "frame_numbering": "one-based per topic", "initial": np.eye(4).tolist(),
              "T_em4_from_lark2": combined.tolist(), "scenes": [fit[0] for fit in fits]}
    if args.baseline:
        poses["reference"] = load_reference(args.baseline)
        report["reference"] = poses["reference"].tolist()
        report["vs_reference"] = difference(combined, poses["reference"])
        print(report["vs_reference"])
    metrics, preview = validate(paths, fits, poses)
    report["held_out_nearest_neighbor"] = metrics
    report["preview"] = {"bag": paths[0].name, **describe(fits[0][2][0])}
    print("T_em4_from_lark2 (metres):\n", combined)
    print(metrics)
    args.output.mkdir(parents=True, exist_ok=True)
    success, png = cv2.imencode(".png", preview)
    if not success:
        raise IOError("Failed to encode registration overlay")
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        stage = Path(temp)
        (stage / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        (stage / "overlay.png").write_bytes(png.tobytes())
        for name in ("overlay.png", "result.json"):
            (stage / name).replace(args.output / name)


if __name__ == "__main__":
    main()
