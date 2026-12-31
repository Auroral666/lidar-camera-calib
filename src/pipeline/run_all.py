"""Run all three calibration stages using the same camera model."""
import os
import sys
import json
import importlib.util
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import cv2
import numpy as np
import combined_export as export

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXT = PROJECT_ROOT / "src" / "extrinsic"
INTR = PROJECT_ROOT / "src" / "intrinsic"
sys.path.insert(0, str(INTR))
import cli


def solver(folder, name):
    path = EXT / folder / "calibrate.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    check = sys.argv[1:] == ["--check"]
    if check:
        sys.argv.pop()
    cfg = cli._load_config(cli._parse_args())
    bags = sorted((PROJECT_ROOT / "data" / "bags").glob("*.bag"))
    cam = solver("lidar_camera", "camera_solver")
    lidar = solver("lidar_lidar", "lidar_solver")
    radar = solver("radar_lidar", "radar_solver")
    print("棋盘格目录", cfg["images_dir"])
    print("外参数据", PROJECT_ROOT / "data" / "bags", len(bags), "个 bag")
    if check:
        if not bags:
            raise ValueError("缺少 bag 文件")
        print("启动检查通过，未运行标定。")
        return
    cv2.setNumThreads(2)
    out = PROJECT_ROOT / "outputs" / "内外参联合标定结果" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("本次输出", out)
    print("[1/4] 相机内参")
    cfg["output_dir"] = out / "intrinsic"
    cli._run(cfg, publish_result=False)
    intrinsic = cfg["output_dir"] / "calibration.json"
    version = export.publish(intrinsic=intrinsic, fresh=True)
    summary = export.read(export.TARGET)
    if summary["baseline_id"] != version:
        raise ValueError("汇总文件已被其他任务更新，停止本次标定。")
    camera = summary["camera"]
    print("内参已写入并从汇总文件读回，外参求解成功后将追加到同一文件。")
    if not bags:
        raise ValueError("已保存内参，data/bags 下没有 bag 文件")
    save(out / "camera.json", camera)
    size = camera["image_size_roi"]
    K, D = np.array(camera["K_ROI"]), np.array(camera["D"])
    print("[2/4] EM4 → 相机，使用本次内参", size)
    (out / "camera").mkdir()
    lidar.RESULTS = out / "lidar"
    lidar.RESULTS.mkdir()
    (out / "radar").mkdir()

    def camera_fit(bag):
        row, _ = cam.fit(bag, size, K, D)
        save(out / "camera" / (bag.stem + ".json"), row)
        print(bag.name, row["status"])
        return row

    def radar_fit(bag):
        row = radar.run(bag)
        save(out / "radar" / (bag.stem + ".json"), row)
        return row

    locked = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for key, fit in [(cam.KEY, camera_fit), (lidar.KEY, lidar.run), (radar.KEY, radar_fit)]:
            if key == lidar.KEY:
                print("[3/4] LARK2 → EM4")
            elif key == radar.KEY:
                print("[4/4] ALTOS_V4 → EM4")
            rows = list(pool.map(fit, bags))
            matrix, kept = export.fuse(rows, key)
            locked[key] = dict(matrix=matrix.tolist(), kept=kept)
            print(key, "参与融合的位置", kept)
    path = out / "locked.json"
    save(path, locked)
    export.publish(locked=path, expected_id=version)
    (out / "calibration_result.json").write_bytes(export.TARGET.read_bytes())
    print("内外参标定完成，请核查投影与配准效果。")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, cv2.error, np.linalg.LinAlgError) as exc:
        print("标定中止", exc, file=sys.stderr)
        sys.exit(1)
