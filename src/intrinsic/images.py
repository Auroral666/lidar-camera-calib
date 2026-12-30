"""Image/video frame model, Unicode-safe image loading, and in-memory video sampling."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv", ".webm"}


# ========== 1. 帧数据结构与图片读取 ==========
@dataclass(frozen=True, slots=True)
class Frame:
    index: int
    time_s: float | None
    image: np.ndarray

    @property
    def image_size(self) -> tuple[int, int]:
        height, width = self.image.shape[:2]
        return width, height


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图像文件：{path}")
    return image


# ========== 2. 视频按间隔内存抽帧与指定帧回读 ==========
def _open_video(video_path: Path) -> tuple[cv2.VideoCapture, float]:
    if not video_path.is_file():
        raise ValueError(f"找不到视频文件：{video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"无法打开视频文件：{video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError(f"无法获取有效的视频帧率（FPS={fps}）：{video_path}")
    return cap, fps


def iter_video_frames(video_path: Path, sample_interval_s: float = 0.5) -> Iterator[Frame]:
    """按给定时间间隔（秒）从视频流式抽帧，不在磁盘生成临时图片。"""
    if not math.isfinite(sample_interval_s) or sample_interval_s <= 0:
        raise ValueError("sample_interval_s 必须是大于 0 的秒数。")

    cap, fps = _open_video(video_path)
    try:
        raw_index = 0
        next_sample_s = 0.0
        yielded = 0
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            time_s = raw_index / fps
            if time_s + (0.5 / fps) >= next_sample_s:
                yielded += 1
                yield Frame(raw_index + 1, round(time_s, 4), bgr)
                while next_sample_s <= time_s + (0.5 / fps):
                    next_sample_s += sample_interval_s
            raw_index += 1
        if yielded == 0:
            raise ValueError(f"视频未解码出任何有效帧：{video_path}")
    finally:
        cap.release()


def read_video_frames(video_path: Path, frame_indices: set[int]) -> dict[int, np.ndarray]:
    """按 1-based 原始帧序号精准回读被选中的少量标定帧，用于生成重投影预览图。"""
    if not frame_indices:
        return {}
    max_needed = max(frame_indices)
    loaded: dict[int, np.ndarray] = {}
    cap, _ = _open_video(video_path)
    try:
        raw_index = 0
        while raw_index < max_needed and len(loaded) < len(frame_indices):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            one_based = raw_index + 1
            if one_based in frame_indices:
                loaded[one_based] = bgr
            raw_index += 1
    finally:
        cap.release()

    missing = sorted(frame_indices - set(loaded))
    if missing:
        raise ValueError(f"回读视频预览帧失败，缺少帧号：{missing}")
    return loaded
