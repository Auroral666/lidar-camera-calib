"""Corner overlay rendering reused from the video calibration project."""
from pathlib import Path
import cv2
import numpy as np

def _write_preview(path: Path, image: np.ndarray, corners, projected, error: float) -> None:
    radius = max(3, round(max(image.shape[:2]) / 480))
    for measured, predicted in zip(corners, projected, strict=True):
        measured_xy = tuple(np.rint(measured).astype(int))
        predicted_xy = tuple(np.rint(predicted).astype(int))
        cv2.circle(image, measured_xy, radius, (30, 230, 30), -1, cv2.LINE_AA)
        cv2.circle(image, predicted_xy, radius + 2, (255, 60, 255), 1, cv2.LINE_AA)

    scale = min(1.0, 1600 / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    label = f"Detected: green | Projected: magenta | RMS: {error:.3f} px"
    cv2.putText(image, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
    cv2.putText(image, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"无法编码叠加图：{path}")
    path.write_bytes(encoded.tobytes())

