"""Detect and select checkerboard views without changing image coordinates."""

from dataclasses import dataclass

import cv2
import numpy as np

from images import Frame


@dataclass(slots=True)
class View:
    frame_index: int
    time_s: float | None
    status: str
    corners: np.ndarray | None = None
    edge_width_px: float | None = None


def _detect_half_size(gray: np.ndarray, pattern: tuple[int, int]) -> np.ndarray | None:
    height, width = gray.shape
    half_width, half_height = width // 2, height // 2
    if min(half_width, half_height) == 0:
        return None

    half = cv2.resize(gray, (half_width, half_height), interpolation=cv2.INTER_AREA)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(half, pattern, flags)
    if not found or corners is None or not np.isfinite(corners).all():
        return None

    # Map pixel centers back to the original image, including odd frame dimensions.
    scale = np.array([width / half_width, height / half_height], dtype=np.float32)
    corners = (corners + 0.5) * scale - 0.5
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    return cv2.cornerSubPix(gray, corners, (8, 8), (-1, -1), criteria)


def detect_view(
    frame: Frame, pattern: tuple[int, int], max_edge_width_px: float | None
) -> View:
    gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(
        gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if not found or corners is None or not np.isfinite(corners).all():
        corners = _detect_half_size(gray, pattern)
        if corners is None or not np.isfinite(corners).all():
            return View(frame.index, frame.time_s, "no_corners")

    # An edge spread across more pixels indicates more blur.
    widths = [
        cv2.estimateChessboardSharpness(gray, pattern, corners, vertical=vertical)[0][0]
        for vertical in (False, True)
    ]
    if any(not np.isfinite(width) or width <= 0 for width in widths):
        return View(frame.index, frame.time_s, "unmeasurable_sharpness", corners)
    edge_width = float(max(widths))
    status = (
        "blurry" if max_edge_width_px is not None and edge_width > max_edge_width_px
        else "eligible"
    )
    return View(frame.index, frame.time_s, status, corners, edge_width)


def select_views(
    views: list[View],
    pattern: tuple[int, int],
    image_size: tuple[int, int],
    min_distance: float,
    max_views: int,
) -> list[View]:
    """Keep sharp, diverse poses using normalized image-space corner distances."""
    candidates = [view for view in views if view.status == "eligible"]
    if not candidates:
        return []

    cols, rows = pattern
    diagonal = np.hypot(*image_size)
    grids = np.asarray([view.corners for view in candidates], dtype=np.float64)
    grids = grids.reshape(-1, rows, cols, 2) / diagonal
    flat = grids.reshape(len(candidates), -1, 2)
    nearest = np.full(len(candidates), np.inf)
    available = np.ones(len(candidates), dtype=bool)
    widths = np.array([view.edge_width_px for view in candidates])
    selected = []

    while np.any(available) and len(selected) < max_views:
        if not selected:
            index = int(np.argmin(widths))
        else:
            remaining = np.flatnonzero(available & (nearest > min_distance))
            if not remaining.size:
                break
            index = int(remaining[np.argmax(nearest[remaining])])

        selected.append(candidates[index])
        candidates[index].status = "selected"
        available[index] = False
        # The detector may order the same board from the opposite corner.
        rotations = (0, 1, 2, 3) if rows == cols else (0, 2)
        for rotation in rotations:
            reference = np.rot90(grids[index], rotation).reshape(-1, 2)
            distance = np.sqrt(np.mean(np.sum((flat - reference) ** 2, axis=2), axis=1))
            nearest = np.minimum(nearest, distance)

    for index in np.flatnonzero(available):
        candidates[index].status = (
            "near_duplicate" if nearest[index] <= min_distance else "view_limit"
        )
    return sorted(selected, key=lambda view: view.frame_index)
