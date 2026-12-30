"""Calibrate camera intrinsics from either an image folder or a video file."""

import argparse
from collections import Counter
from datetime import datetime
import csv
import json
import math
from pathlib import Path
import re
import sys

import cv2
import numpy as np

from calibration import Calibration, board_points, initialize
from chessboard import View, detect_view, select_views
from preview import _write_preview
from optimization import Refinement, refine
from images import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    Frame,
    iter_video_frames,
    read_image,
    read_video_frames,
)
from distortion import DISTORTION_ORDER, MODEL_COUNTS, MODEL_LABELS, model_name


MIN_VIEWS = 8
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "intrinsic_config.json"
_read_image = read_image


# ========== 1. 参数解析与输入源自动识别 ==========
def _parse_args():
    parser = argparse.ArgumentParser(
        description="从棋盘格图片目录或视频文件自动标定相机内参与畸变。"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="配置文件路径")
    parser.add_argument("--images", type=Path, help="覆盖输入路径（支持图片文件夹或视频文件）")
    parser.add_argument("--video", type=Path, help="覆盖输入视频文件路径（与 --images 等效）")
    parser.add_argument("--interval", type=float, help="视频抽帧时间间隔（秒，默认 0.5）")
    parser.add_argument("--cols", type=int, help="覆盖横向内角点数")
    parser.add_argument("--rows", type=int, help="覆盖纵向内角点数")
    parser.add_argument("--square-mm", type=float, help="覆盖实测方格边长（毫米）")
    parser.add_argument("--output", type=Path, help="覆盖输出目录")
    parser.add_argument(
        "--distortion-model",
        choices=MODEL_COUNTS,
        help="畸变模型：rational8（默认，8 项）或 brown5（5 项对比）",
    )
    parser.add_argument(
        "--no-publish",
        action="store_true",
        help="仅输出本次内参结果，不覆盖全局 latest_result.txt 与联合标定汇总文件",
    )
    return parser.parse_args()


def _number(config: dict, key: str, minimum: float, *, integer=False):
    value = config[key]
    expected = int if integer else (int, float)
    if isinstance(value, bool) or not isinstance(value, expected):
        raise ValueError(f"{key} 必须是{'整数' if integer else '数字'}。")
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{key} 必须至少为 {minimum}。")
    return value


def _natural_sort_key(path: Path):
    parts = re.split(r"(\d+)", path.stem)
    return [
        (1, int(part)) if part.isdigit() else (0, part.lower()) for part in parts
    ] + [(0, path.name.lower())]


def _frame_index_for(path: Path, fallback_index: int, used_indices: set[int]) -> int:
    if path.stem.isdigit():
        idx = int(path.stem)
        if idx not in used_indices:
            return idx
    idx = fallback_index
    while idx in used_indices:
        idx += 1
    return idx


def _resolve_input_source(target: Path) -> tuple[str, Path]:
    """根据路径下的实际文件自动决定直接读图 ('images') 还是先视频抽帧 ('video')。"""
    if not target.exists():
        raise ValueError(f"找不到输入路径：{target}")

    if target.is_file():
        ext = target.suffix.lower()
        if ext in VIDEO_EXTENSIONS:
            return "video", target
        if ext in IMAGE_EXTENSIONS:
            raise ValueError(f"输入路径是单张图片，请提供包含多张棋盘格图片的目录或视频文件：{target}")
        raise ValueError(
            f"不支持的输入文件格式 '{target.suffix}'（支持视频：{sorted(VIDEO_EXTENSIONS)}，或图片文件夹）。"
        )

    if target.is_dir():
        has_images = any(
            p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in target.iterdir()
        )
        if has_images:
            return "images", target

        videos = sorted(
            (p for p in target.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS),
            key=_natural_sort_key,
        )
        if len(videos) == 1:
            return "video", videos[0]
        if len(videos) > 1:
            names = ", ".join(v.name for v in videos[:5])
            raise ValueError(
                f"目录 {target} 中未找到图片，但存在多个视频文件（{names}），请在路径中直接指定具体的视频文件名。"
            )
        raise ValueError(f"目录中既没有找到图片文件，也没有找到视频文件：{target}")

    raise ValueError(f"无效的输入路径：{target}")


def iter_image_frames(images_dir: Path):
    image_files = sorted(
        (p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=_natural_sort_key,
    )
    if not image_files:
        raise ValueError(f"在目录中未找到图片文件：{images_dir}")

    used_indices: set[int] = set()
    for order_idx, image_path in enumerate(image_files):
        frame_index = _frame_index_for(image_path, order_idx + 1, used_indices)
        used_indices.add(frame_index)
        image = _read_image(image_path)
        yield image_path, Frame(frame_index, None, image)


def _load_config(args):
    config_path = args.config.expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("配置文件必须包含一个 JSON 对象。")

    # 兼容配置文件中使用 video_path 或 images_dir
    if not config.get("images_dir") and config.get("video_path"):
        config["images_dir"] = config["video_path"]

    config.setdefault("distortion_model", "rational8")
    config.setdefault("sample_interval_s", 0.5)
    if getattr(args, "distortion_model", None) is not None:
        config["distortion_model"] = args.distortion_model
    if not isinstance(config["distortion_model"], str) or config["distortion_model"] not in MODEL_COUNTS:
        raise ValueError("distortion_model 必须为 rational8 或 brown5。")

    if getattr(args, "images", None) is not None and getattr(args, "video", None) is not None:
        raise ValueError("请勿同时指定 --images 和 --video，任选其一即可。")
    input_override = getattr(args, "video", None) or getattr(args, "images", None)

    for key, override in {
        "images_dir": input_override,
        "sample_interval_s": getattr(args, "interval", None),
        "board_cols": args.cols,
        "board_rows": args.rows,
        "square_size_mm": args.square_mm,
        "output_dir": args.output,
    }.items():
        if isinstance(override, Path):
            override = str(override.expanduser().resolve())
        if override is not None:
            config[key] = override

    missing = [
        key for key in ("images_dir", "board_cols", "board_rows", "square_size_mm", "output_dir")
        if config.get(key) is None or (isinstance(config[key], str) and not config[key].strip())
    ]
    if missing:
        raise ValueError(f"请先在 {config_path} 填写：{', '.join(missing)}")

    for key in ("images_dir", "output_dir"):
        if not isinstance(config[key], str):
            raise ValueError(f"{key} 必须是路径字符串。")
        config[key] = (config_path.parent / Path(config[key]).expanduser()).resolve()

    source_type, resolved_source = _resolve_input_source(config["images_dir"])
    config["source_type"] = source_type
    config["images_dir"] = resolved_source

    output = config["output_dir"]
    if output.exists() and not output.is_dir():
        raise ValueError(f"输出路径不是目录：{output}")
    if output.exists() and any(output.iterdir()):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        config["output_dir"] = output.with_name(output.name + "_" + stamp)

    config.setdefault("max_edge_width_px", None)
    config.setdefault("min_view_distance", 0.012)
    config.setdefault("max_views", 30)
    _number(config, "board_cols", 3, integer=True)
    _number(config, "board_rows", 3, integer=True)
    _number(config, "square_size_mm", 1e-6)
    _number(config, "sample_interval_s", 1e-3)
    if config["max_edge_width_px"] is not None:
        _number(config, "max_edge_width_px", 1e-6)
    if _number(config, "min_view_distance", 0) >= 1:
        raise ValueError("min_view_distance 是图像对角线的比例，必须小于 1。")
    _number(config, "max_views", MIN_VIEWS, integer=True)
    return config


# ========== 2. 标定结果与预览图导出 ==========
def write_calibration_results(
    output: Path,
    source_type: str,
    source_path: Path,
    frame_labels: dict[int, str],
    selected_images: dict[int, np.ndarray],
    pattern: tuple[int, int],
    square_mm: float,
    image_size: tuple[int, int],
    views: list[View],
    selected: list[View],
    initial: Calibration,
    refined: Refinement,
    sample_interval_s: float | None = None,
) -> None:
    model = refined.model
    preview_dir = output / "previews"
    preview_dir.mkdir(parents=True)
    by_frame = {view.frame_index: i for i, view in enumerate(selected)}

    for frame_index, i in by_frame.items():
        _write_preview(
            preview_dir / f"frame_{frame_index:06d}.png",
            selected_images[frame_index],
            selected[i].corners.reshape(-1, 2),
            refined.projected_points[i],
            refined.view_rms_px[i],
        )

    source_meta = (
        {"source_type": "video", "source_video": str(source_path), "sample_interval_s": sample_interval_s}
        if source_type == "video"
        else {"source_type": "images", "source_images": str(source_path)}
    )

    report = {
        **source_meta,
        "image_size": {"width": image_size[0], "height": image_size[1]},
        "checkerboard": {
            "inner_cols": pattern[0],
            "inner_rows": pattern[1],
            "square_mm": square_mm,
        },
        "K": model.K.tolist(),
        "D": model.D.tolist(),
        "distortion_model": model_name(model.D.size),
        "distortion_order": list(DISTORTION_ORDER[:model.D.size]),
        "initial_K": initial.K.tolist(),
        "initial_D": initial.D.tolist(),
        "optimization": {
            "method": "Levenberg-Marquardt",
            "rms_before_px": refined.rms_before_px,
            "rms_after_px": refined.rms_after_px,
            "function_evaluations": refined.function_evaluations,
            "message": refined.message,
            "warm_start_brown5": None if refined.warm_start_model is None else {
                "K": refined.warm_start_model.K.tolist(),
                "D": refined.warm_start_model.D.tolist(),
                "distortion_order": list(DISTORTION_ORDER[:5]),
                "rms_px": refined.warm_start_rms_px,
            },
        },
        "radial_validation": refined.radial_validation,
        "frames": [
            {
                "frame_index": view.frame_index,
                "image_file": frame_labels[view.frame_index],
                "time_s": view.time_s,
                "rvec_board_to_camera": model.rvecs[i].tolist(),
                "tvec_board_to_camera_mm": model.tvecs[i].tolist(),
                "rms_px": float(refined.view_rms_px[i]),
                "preview": f"previews/frame_{view.frame_index:06d}.png",
            }
            for i, view in enumerate(selected)
        ],
    }
    (output / "calibration.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    np.savez_compressed(
        output / "observations.npz",
        board_points_mm=board_points(pattern, square_mm),
        image_points_px=np.asarray([view.corners.reshape(-1, 2) for view in selected]),
        frame_indices=np.asarray([view.frame_index for view in selected]),
        image_size=np.asarray(image_size),
    )
    with (output / "frames.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_index", "image_file", "time_s", "status", "edge_width_px", "rms_px"])
        for view in views:
            i = by_frame.get(view.frame_index)
            writer.writerow([
                view.frame_index,
                frame_labels[view.frame_index],
                "" if view.time_s is None else f"{view.time_s:.4f}",
                view.status,
                view.edge_width_px,
                "" if i is None else f"{refined.view_rms_px[i]:.6f}",
            ])


# ========== 3. 标定主流程 ==========
def _run(config: dict, *, publish_result=True) -> None:
    source_path: Path = config["images_dir"]
    source_type: str = config.get("source_type") or _resolve_input_source(source_path)[0]
    output: Path = config["output_dir"]
    pattern = (config["board_cols"], config["board_rows"])
    square_mm = config["square_size_mm"]
    interval_s = float(config.get("sample_interval_s", 0.5))

    views: list[View] = []
    frame_paths: dict[int, Path] = {}
    frame_labels: dict[int, str] = {}
    image_size = None

    if source_type == "video":
        print(f"========== 1. 视频自动抽帧与筛选棋盘格（间隔 {interval_s}s） ==========", flush=True)
        print(f"输入视频：{source_path}", flush=True)
        for sample_no, frame in enumerate(iter_video_frames(source_path, interval_s), 1):
            if image_size is None:
                image_size = frame.image_size
            elif frame.image_size != image_size:
                raise ValueError("视频中出现多种帧分辨率，无法使用同一套内参。")
            label = f"video_frame_{frame.index:06d}@{frame.time_s:.2f}s"
            frame_labels[frame.index] = label
            view = detect_view(frame, pattern, config["max_edge_width_px"])
            views.append(view)
            print(
                f"  [{sample_no:02d}] frame={frame.index:<5d} t={frame.time_s:>6.2f}s -> "
                f"status={view.status}, edge_width_px={None if view.edge_width_px is None else round(view.edge_width_px, 3)}",
                flush=True,
            )
    else:
        print("========== 1. 读取帧图片与筛选棋盘格 ==========", flush=True)
        print(f"输入图片目录：{source_path}", flush=True)
        for image_path, frame in iter_image_frames(source_path):
            if image_size is None:
                image_size = frame.image_size
            elif frame.image_size != image_size:
                raise ValueError("图片目录中出现多种图像尺寸，无法使用同一套内参。")
            frame_paths[frame.index] = image_path
            frame_labels[frame.index] = image_path.name
            view = detect_view(frame, pattern, config["max_edge_width_px"])
            views.append(view)
            print(
                f"  [{frame.index:02d}] {image_path.name:<8s} -> status={view.status}, "
                f"edge_width_px={None if view.edge_width_px is None else round(view.edge_width_px, 3)}",
                flush=True,
            )

    if image_size is None:
        raise ValueError("没有读取到任何候选帧。")

    selected = select_views(
        views, pattern, image_size, config["min_view_distance"], config["max_views"]
    )
    counts = Counter(view.status for view in views)
    print(f"候选帧：{len(views)}；筛选结果：{dict(counts)}。", flush=True)
    if len(selected) < MIN_VIEWS:
        raise ValueError(
            f"至少需要 {MIN_VIEWS} 张合格且姿态不同的帧，目前只有 {len(selected)} 张。"
            "请核对内角点行列数，或增加清晰、有不同倾角的棋盘帧。"
        )

    print("========== 2. 求解张正友初值 ==========", flush=True)
    board = board_points(pattern, square_mm)
    observations = np.asarray([view.corners for view in selected], dtype=np.float64)
    observations = observations.reshape(len(selected), len(board), 2)
    model = config.get("distortion_model", "rational8")
    initial = initialize(board, observations, image_size, MODEL_COUNTS[model])

    print(f"========== 3. {MODEL_LABELS[model]}非线性优化 ==========", flush=True)
    refined = refine(board, observations, initial, image_size)
    if refined.warm_start_rms_px is not None:
        print(f"5 项预优化 RMS：{refined.warm_start_rms_px:.6f} px；"
              f"8 项最终 RMS：{refined.rms_after_px:.6f} px", flush=True)
    if refined.radial_validation:
        print("径向分母、映射单调性与图像边缘往返检查通过。", flush=True)
    print(f"重投影 RMS：{refined.rms_before_px:.4f} → {refined.rms_after_px:.4f} px", flush=True)

    print("========== 4. 导出结果 ==========", flush=True)
    selected_ids = {view.frame_index for view in selected}
    if source_type == "video":
        selected_images = read_video_frames(source_path, selected_ids)
    else:
        selected_images = {idx: _read_image(frame_paths[idx]) for idx in selected_ids}

    write_calibration_results(
        output,
        source_type,
        source_path,
        frame_labels,
        selected_images,
        pattern,
        square_mm,
        image_size,
        views,
        selected,
        initial,
        refined,
        sample_interval_s=interval_s if source_type == "video" else None,
    )
    print(f"结果：{output / 'calibration.json'}", flush=True)
    summary = _intrinsics_summary(initial.K, refined.model.K, refined.model.D, image_size, refined)
    print(summary, flush=True)
    (output / "内参结果.txt").write_text(summary + "\n", encoding="utf-8-sig")
    if not publish_result:
        return
    intr_outputs_root = Path(__file__).resolve().parents[2] / "outputs" / "内参标定结果"
    intr_outputs_root.mkdir(parents=True, exist_ok=True)
    latest_ref = output.name if output.parent == intr_outputs_root else str(output)
    (intr_outputs_root / "latest_result.txt").write_text(latest_ref, encoding="utf-8")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
    from combined_export import publish
    publish(intrinsic=output / "calibration.json")


def _intrinsics_summary(initial_k, final_k, distortion, image_size, refined):
    horizontal_fov, vertical_fov, *_ = cv2.calibrationMatrixValues(final_k, image_size, 0.0, 0.0)
    formatter = {"float_kind": "{:14.6f}".format}
    return "\n".join([
        "========== 5. 内参与畸变结果 ==========",
        f"图像分辨率：{image_size[0]} × {image_size[1]} px",
        "优化前内参 K0（张正友初值）：", np.array2string(initial_k, formatter=formatter),
        "最终内参 K（单位：像素）：", np.array2string(final_k, formatter=formatter),
        f"fx = {final_k[0, 0]:.6f} px    fy = {final_k[1, 1]:.6f} px",
        f"cx = {final_k[0, 2]:.6f} px    cy = {final_k[1, 2]:.6f} px",
        f"畸变模型：{MODEL_LABELS[model_name(distortion.size)]}",
        "畸变系数 D（" + ", ".join(DISTORTION_ORDER[:distortion.size]) + "）：",
        np.array2string(distortion, formatter=formatter),
        *([] if refined.warm_start_rms_px is None else [
            f"5 项预优化 RMS：{refined.warm_start_rms_px:.6f} px；8 项最终 RMS：{refined.rms_after_px:.6f} px",
        ]),
        *([] if refined.radial_validation is None else [
            "径向有效性检查：通过（分母、径向单调性、图像边缘往返映射）",
        ]),
        f"优化前 RMS：{refined.rms_before_px:.6f} px；优化后 RMS：{refined.rms_after_px:.6f} px",
        f"针孔模型视场角：水平 {horizontal_fov:.2f}°；垂直 {vertical_fov:.2f}°",
    ])


def main() -> int:
    args = _parse_args()
    try:
        _run(_load_config(args), publish_result=not args.no_publish)
    except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as exc:
        print(f"标定失败：{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
