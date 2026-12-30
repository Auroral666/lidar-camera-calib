"""Independent static-scene calibration and held-out validation for EM4."""
import argparse
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import cv2
import numpy as np

from solver import ROOT, consensus, difference, solve_group, transform
from alignment import aggregate
from bag_reader import SCAN_SHAPE, index_bag, match
from run import describe, evaluate

KEY = "T_camera_optical_from_em4"


def select(bag, size):
    frames = index_bag(bag, size)
    full_size = int(np.prod(SCAN_SHAPE)) * 16
    pairs = [p for p in match(frames, 20) if p[0].size == full_size]
    limit = 20
    if len(pairs) < 6:
        # Diagnostic fallback only, for short stationary recordings.
        limit = 35
        pairs = [p for p in match(frames, limit) if p[0].size == full_size]
    if len(pairs) < 3:
        raise ValueError("Need at least 3 full, unique pairs within 35 ms")
    if len(pairs) >= 17:
        train = pairs[:15]
        groups = [train[i::3] for i in range(3)]
    else:
        n = 2 if len(pairs) < 8 else 3
        train = pairs[:n * min(5, (len(pairs) - 1) // n)]
        groups = [train[i::n] for i in range(n)]
    held = pairs[len(train):]
    for i in (0, 1):
        if len({p[i] for p in train + held}) != len(pairs):
            raise ValueError("Pair overlap")
    return groups, held, limit


def fit(bag, size, K, D):
    groups, held, limit = select(bag, size)
    poses, trials = [], []
    with bag.open("rb") as stream:
        for group in groups:
            scan, color = aggregate(stream, group, size)
            gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
            try:
                pose, info = solve_group(scan, gray, K, D)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                pose, info = None, dict(failure=str(exc))
            poses.append(pose)
            trials.append(dict(pairs=list(map(describe, group)), diagnostic=info,
                               pose=pose.tolist() if pose is not None else None))
    estimate, kept = consensus(poses)
    row = dict(bag=bag.name, pair_limit_ms=limit, trials=trials, kept_zero_based=kept,
               status="rejected", held_out=list(map(describe, held)))
    if estimate is not None:
        row[KEY] = estimate.tolist()
        row["status"] = "candidate" if sum(map(len, groups)) >= 15 else "short_recording"
        row["within_bag"] = [difference(p, estimate) if p is not None else None for p in poses]
    return row, held


def load_self_calibrated_camera(intrinsic_path: Path | None) -> dict:
    """加载自己标定的相机内参（不读取外部基准文件）。"""
    import sys
    project_root = ROOT.parents[2]
    sys.path.insert(0, str(ROOT.parents[1] / "pipeline"))
    import combined_export as export

    if intrinsic_path is not None:
        raw = json.loads(intrinsic_path.read_text(encoding="utf-8-sig"))
        return raw["camera"] if "camera" in raw else export.camera_params(raw)

    combined = project_root / "outputs" / "内外参联合标定结果" / "calibration_result.json"
    if combined.exists():
        raw = json.loads(combined.read_text(encoding="utf-8-sig"))
        if "camera" in raw:
            return raw["camera"]

    intr_root = project_root / "outputs" / "内参标定结果"
    latest_file = intr_root / "latest_result.txt"
    if latest_file.exists():
        latest_dir = latest_file.read_text(encoding="utf-8-sig").strip()
        cal_json = intr_root / latest_dir / "calibration.json"
        if cal_json.exists():
            return export.camera_params(json.loads(cal_json.read_text(encoding="utf-8-sig")))

    raise FileNotFoundError(
        "未找到自己标定的相机内参文件。请先运行 scripts\\开始内参标定.cmd，"
        "或通过 --intrinsic 指定你自己的 calibration.json。"
    )


def process(bag, size, K, D, out):
    row, held = fit(bag, size, K, D)
    if KEY in row:
        estimate = np.array(row[KEY])
        poses = dict(initial=transform(np.zeros(6)), estimate=estimate)
        with bag.open("rb") as stream:
            metrics, preview = evaluate(stream, held, size, K, D, poses)
        row["evaluation"] = metrics
        ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 93])
        if not ok:
            raise IOError("Could not encode overlay")
        (out / (bag.stem + ".jpg")).write_bytes(encoded.tobytes())
        values = metrics["edge_proximity_full_size_px"]
        if values["estimate"]["within_6px_percent"] <= values["initial"]["within_6px_percent"]:
            row["status"] = "review_no_edge_gain"
        print(bag.name, row["status"], row["kept_zero_based"],
              [round(v["within_6px_percent"], 3) for v in values.values()], flush=True)
    else:
        print(bag.name, "no consensus", flush=True)
    (out / (bag.stem + ".json")).write_text(json.dumps(row, indent=2, allow_nan=False),
                                            encoding="utf-8")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, nargs="+")
    parser.add_argument("--intrinsic", type=Path, default=None,
                        help="自己标定的相机内参 JSON 路径（默认自动使用最新自标定内参）")
    parser.add_argument("--output", type=Path, default=ROOT.parents[2] / "outputs" / "外参标定结果" / "相机与激光雷达")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    bags = args.bag or sorted((ROOT.parents[2] / "data" / "bags").glob("*.bag"))
    if not bags or len({b.stem for b in bags}) != len(bags):
        parser.error("Provide one or more bags with unique names")
    camera = load_self_calibrated_camera(args.intrinsic)
    size, K, D = camera["image_size_roi"], np.array(camera["K_ROI"]), np.array(camera["D"])
    if camera["D_order"] != ["k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"]:
        raise ValueError("Expected rational8 distortion")
    args.output.mkdir(parents=True, exist_ok=True)

    def worker(path):
        return process(path, size, K, D, args.output)

    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(worker, bags))
    summary = dict(transform=KEY, translation_unit="m",
                   records=[{k: v for k, v in r.items() if k not in ("trials", "held_out")}
                            for r in rows])
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False),
                                             encoding="utf-8")
    import sys
    sys.path.insert(0, str(ROOT.parents[1] / "pipeline"))
    from combined_export import publish
    publish(rows=rows, key=KEY, used=camera)


if __name__ == "__main__":
    main()
