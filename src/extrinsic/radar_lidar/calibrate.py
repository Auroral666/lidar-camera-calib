"""Targetless 4D mmWave Radar (Altos V4) -> Primary LiDAR (EM4) extrinsic calibration."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from radar_lidar.registration import (
    denoise_and_aggregate,
    read_radar_and_em4,
    register_radar_to_em4,
)

KEY = "T_em4_from_altos_v4"
DEFAULT_BAGS_DIR = PROJECT_ROOT / "data" / "bags"
RESULTS = PROJECT_ROOT / "outputs" / "外参标定结果" / "毫米波与激光雷达"


# ========== 1. 单站点去噪、聚合与配准 ==========
def run(bag_path: Path) -> dict:
    row: dict = {
        "bag": bag_path.name,
        "direction": KEY,
        "translation_unit": "m",
    }
    try:
        radar_frames, em4_cloud = read_radar_and_em4(bag_path)
        agg_xyz, agg_w, filter_stats = denoise_and_aggregate(radar_frames)
        row["filter_stats"] = filter_stats

        # 若聚合后持续结构点过少，标记为 review 避免弱约束单包拉偏全局融合
        pose, reg_metrics = register_radar_to_em4(agg_xyz, agg_w, em4_cloud)
        row["registration"] = reg_metrics
        row[KEY] = pose.tolist()
        if filter_stats["aggregated_voxels"] < 200:
            row["status"] = "review_sparse_radar_structure"
        elif reg_metrics["median_nn_after_cm"] >= reg_metrics["median_nn_before_cm"]:
            row["status"] = "review_no_alignment_gain"
        else:
            row["status"] = "candidate"

        t_cm = np.round(pose[:3, 3] * 100.0, 2)
        print(
            f"{bag_path.name} {row['status']} voxels={filter_stats['aggregated_voxels']} "
            f"nn_cm={reg_metrics['median_nn_before_cm']}->{reg_metrics['median_nn_after_cm']} "
            f"xyz_cm={t_cm}",
            flush=True,
        )
    except (OSError, ValueError, np.linalg.LinAlgError) as exc:
        row["status"] = "review_failed"
        row["failure"] = str(exc)
        print(f"{bag_path.name} review_failed: {exc}", flush=True)

    return row


# ========== 2. 批量运行与一致性融合导出 ==========
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", nargs="+", type=Path, help="指定一个或多个 ROS1 .bag 文件")
    parser.add_argument("--output", type=Path, default=RESULTS, help="结果输出目录")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()

    bags = args.bag or sorted(DEFAULT_BAGS_DIR.glob("*.bag"))
    if not bags or len({b.name for b in bags}) != len(bags):
        parser.error("请提供至少一个名称不重复的 .bag 文件")

    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(run, bags))

    sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
    import combined_export as export

    matrix, kept = export.fuse(rows, KEY)
    candidate = {
        "direction": KEY,
        "translation_unit": "m",
        "kept_locations": kept,
        KEY: matrix.tolist(),
        "records": rows,
    }
    (out_dir / "candidate.json").write_text(
        json.dumps(candidate, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    export.publish(rows=rows, key=KEY)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
