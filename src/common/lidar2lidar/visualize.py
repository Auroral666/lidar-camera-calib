"""Orthographic overlays of real point returns with consistent axes across poses."""
import cv2
import numpy as np

from .registration import move

INK = (239, 239, 231)
MUTED = (177, 164, 149)
EM4 = (242, 188, 37)
LARK = (52, 148, 255)


def label(image, text, x, y, size=0.56, color=INK):
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def layer(cloud, top):
    x, y, z = cloud.T
    if top:
        # Overhead view: +X upward, +Y left. Remove pavement to show vertical structures.
        u, v = (12 - y) * 20, (30 - x) * 20
        keep = z > -1.4
        height = 500
    else:
        # Side section of the road, +X right, +Z up, same scale in both axes.
        u, v = (x - 5) * 40, (1 - z) * 40
        keep = np.abs(y) < 3.5
        height = 180
    mask = keep & (u >= 0) & (u < 480) & (v >= 0) & (v < height)
    density = np.zeros((height, 480), np.uint8)
    density[v[mask].astype(int), u[mask].astype(int)] = 1
    return cv2.dilate(density, np.ones((2, 2), np.uint8)).astype(bool)


def overlay(source, target, poses, bag):
    canvas = np.full((915, 500 * len(poses) + 20, 3), (29, 23, 17), np.uint8)
    label(canvas, "LARK2  to  EM4    /    Held-out scan", 20, 35, 0.78)
    label(canvas, bag, 20, 63, 0.53, MUTED)
    for i, (name, color) in enumerate([("EM4", EM4), ("LARK2", LARK), ("Overlap", INK)]):
        x = 620 + i * 123
        cv2.circle(canvas, (x, 40), 6, color, -1, cv2.LINE_AA)
        label(canvas, name, x + 14, 46)
    for col, (title, pose) in enumerate(poses.items()):
        left = 20 + col * 500
        label(canvas, title.upper(), left, 105, 0.66)
        aligned = move(source, pose)
        for top, start in [(True, 125), (False, 695)]:
            fixed = layer(target, top)
            moving = layer(aligned, top)
            patch = canvas[start:start + len(fixed), left:left + 480]
            patch[:] = (42, 34, 27)
            spacing = 100 if top else 40
            patch[:, ::spacing] = patch[::spacing, :] = (59, 50, 41)
            patch[fixed] = EM4
            patch[moving] = LARK
            patch[fixed & moving] = INK
        label(canvas, "Top view   /   5 m grid   /   forward up", left, 653, 0.51, MUTED)
        label(canvas, "Road profile   /   1 m grid   /   forward right", left, 899, 0.51, MUTED)
    return canvas
