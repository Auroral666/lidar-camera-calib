"""Denoising, multi-frame persistence aggregation, and Cauchy IRLS registration for 4D radar -> EM4 LiDAR."""

from pathlib import Path
import struct
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from lidar2lidar.registration import difference, mean_pose, move, surfaces, voxel

RADAR_TOPIC = "/v4/radarV4"
LIDAR_TOPIC = "/rslidar_points"
RADAR_STEP = 32
LIDAR_STEP = 16


# ========== 1. ROS1 Bag 毫米波与主激光点云读取 ==========
def _uint(stream) -> int:
    data = stream.read(4)
    if len(data) != 4:
        raise ValueError("Truncated ROS bag uint32")
    return struct.unpack("<I", data)[0]


def _string(stream) -> str:
    size = _uint(stream)
    if size > 65536:
        raise ValueError("Invalid ROS string length")
    return stream.read(size).decode("utf-8", "replace")


def _record(stream):
    size = _uint(stream)
    if not 0 < size <= 1024 * 1024:
        raise ValueError("Invalid ROS record header size")
    header = stream.read(size)
    fields, pos = {}, 0
    while pos < size:
        length = struct.unpack_from("<I", header, pos)[0]
        pos += 4
        key, val = header[pos : pos + length].split(b"=", 1)
        fields[key] = val
        pos += length
    return fields, _uint(stream)


def read_radar_and_em4(bag_path: Path) -> tuple[list[np.ndarray], np.ndarray]:
    """从静止录制的 ROS1 bag 中读取全部 /v4/radarV4 帧并聚合参考 /rslidar_points 点云。"""
    with bag_path.open("rb") as stream:
        if stream.readline(32) != b"#ROSBAG V2.0\n":
            raise ValueError(f"Expected ROS1 bag v2.0: {bag_path}")
        header, _ = _record(stream)
        stream.seek(int.from_bytes(header[b"index_pos"], "little"))

        connections = {}
        for _ in range(int.from_bytes(header[b"conn_count"], "little")):
            conn, sz = _record(stream)
            stream.seek(sz, 1)
            connections[int.from_bytes(conn[b"conn"], "little")] = conn[b"topic"].decode()

        chunk_positions = []
        for _ in range(int.from_bytes(header[b"chunk_count"], "little")):
            chunk, sz = _record(stream)
            stream.seek(sz, 1)
            chunk_positions.append(int.from_bytes(chunk[b"chunk_pos"], "little"))

        radar_frames: list[np.ndarray] = []
        em4_payloads: list[tuple[int, int]] = []

        for pos in chunk_positions:
            stream.seek(pos)
            chunk, csz = _record(stream)
            if chunk[b"compression"] != b"none":
                raise ValueError("Only uncompressed ROS1 bags are supported")
            end = stream.tell() + csz
            while stream.tell() < end:
                msg, msz = _record(stream)
                nxt = stream.tell() + msz
                if msg.get(b"op") == b"\x02":
                    topic = connections.get(int.from_bytes(msg[b"conn"], "little"))
                    if topic in (RADAR_TOPIC, LIDAR_TOPIC):
                        stream.read(12)  # seq, sec, nsec
                        _string(stream)  # frame_id
                        _uint(stream)    # height
                        _uint(stream)    # width
                        for _ in range(_uint(stream)):
                            _string(stream)
                            stream.read(9)
                        endian, pstep, _ = struct.unpack("<BII", stream.read(9))
                        dsz = _uint(stream)
                        if endian != 0:
                            raise ValueError("Big-endian PointCloud2 is not supported")
                        if topic == RADAR_TOPIC:
                            if pstep != RADAR_STEP:
                                raise ValueError(f"Unexpected radar point_step={pstep}")
                            arr = np.frombuffer(stream.read(dsz), dtype="<f4").reshape(-1, pstep // 4).copy()
                            radar_frames.append(arr)
                        else:
                            if pstep != LIDAR_STEP:
                                raise ValueError(f"Unexpected lidar point_step={pstep}")
                            em4_payloads.append((stream.tell(), dsz))
                stream.seek(nxt)

        if len(radar_frames) < 5 or len(em4_payloads) < 3:
            raise ValueError(f"Insufficient radar ({len(radar_frames)}) or EM4 ({len(em4_payloads)}) frames in {bag_path.name}")

        sample_ids = np.linspace(0, len(em4_payloads) - 1, min(5, len(em4_payloads))).round().astype(int)
        em4_clouds = []
        for idx in sample_ids:
            off, dsz = em4_payloads[idx]
            stream.seek(off)
            xyz = np.frombuffer(stream.read(dsz), dtype="<f4").reshape(-1, 4)[:, :3]
            xyz = xyz[np.isfinite(xyz).all(axis=1)]
            in_roi = (
                (xyz[:, 0] > 3.5) & (xyz[:, 0] < 65.0)
                & (np.abs(xyz[:, 1]) < 35.0)
                & (xyz[:, 2] > -3.5) & (xyz[:, 2] < 6.0)
            )
            em4_clouds.append(xyz[in_roi])

        em4_merged = voxel(np.vstack(em4_clouds), 0.08)
    return radar_frames, em4_merged


# ========== 2. 毫米波点云去噪与多帧持续性聚合 ==========
def denoise_and_aggregate(
    radar_frames: list[np.ndarray],
    *,
    doppler_thresh_mps: float = 0.15,
    rcs_percentile: float = 50.0,
    voxel_size_m: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """剔除动态点与弱散射鬼影，并在三维体素内做多帧持续性强度加权聚合。

    /v4/radarV4 每点 8 个 float32:
      col 0..2: x, y, z (m)
      col 4   : 径向多普勒速度 (m/s)
      col 5   : 反射强度 / RCS (dB)
    """
    n_frames = len(radar_frames)
    raw = np.vstack(radar_frames)
    finite = np.isfinite(raw[:, :6]).all(axis=1)
    raw = raw[finite]

    # 估计静止背景零速基准并剔除移动目标
    doppler_zero = float(np.median(raw[:, 4]))
    static_mask = (
        (np.abs(raw[:, 4] - doppler_zero) <= doppler_thresh_mps)
        & (raw[:, 0] > 4.0) & (raw[:, 0] < 60.0)
        & (np.abs(raw[:, 1]) < 30.0)
        & (raw[:, 2] > -2.6) & (raw[:, 2] < 4.5)
    )
    pts = raw[static_mask]
    if len(pts) < 100:
        raise ValueError("Too few static radar returns in overlap region")

    # 过滤低强度多径与旁瓣散射噪点
    rcs_floor = max(-3.5, float(np.percentile(pts[:, 5], rcs_percentile)))
    strong = pts[pts[:, 5] >= rcs_floor]

    # 多帧空间持续性体素聚合：仅保留在多帧中稳定命中的体素，剔除瞬态闪烁杂波
    ijk = np.floor(strong[:, :3] / voxel_size_m).astype(np.int64)
    keys = (ijk[:, 0] * 16384 + ijk[:, 1]) * 16384 + ijk[:, 2]
    _, inv, hit_counts = np.unique(keys, return_inverse=True, return_counts=True)

    min_hits = max(2, int(round(0.08 * n_frames)))
    persistent = hit_counts >= min_hits
    if persistent.sum() < 40:
        raise ValueError(f"Insufficient persistent radar structures ({int(persistent.sum())} voxels)")

    pt_weights = np.exp(np.clip((strong[:, 5] - rcs_floor) * 0.15, 0.0, 3.0))
    cell_weight_sum = np.bincount(inv, weights=pt_weights)
    agg_xyz = np.column_stack([
        np.bincount(inv, weights=strong[:, dim] * pt_weights) / cell_weight_sum
        for dim in range(3)
    ])[persistent]

    agg_weights = cell_weight_sum[persistent].astype(np.float64)
    agg_weights /= agg_weights.mean()

    stats = {
        "radar_frames": n_frames,
        "raw_points": int(len(raw)),
        "static_roi_points": int(len(pts)),
        "strong_points": int(len(strong)),
        "aggregated_voxels": int(len(agg_xyz)),
        "rcs_threshold_db": round(rcs_floor, 3),
    }
    return agg_xyz, agg_weights, stats


# ========== 3. 无先验粗-精鲁棒配准求解器 ==========
def register_radar_to_em4(
    radar_xyz: np.ndarray,
    radar_weights: np.ndarray,
    em4_cloud: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """从单位阵 I4 无先验出发，通过粗偏航搜索 + 多尺度 Cauchy 混合 IRLS 配准估计 T_em4_from_altos_v4。"""
    tree_pt = cKDTree(em4_cloud)
    surf_tree, surf_normals = surfaces(em4_cloud, 0.12)

    # 1) 对称无先验偏航角粗搜索 [-6°, +6°]，避免远距横向偏移陷入局部极小
    best_yaw_deg = 0.0
    best_score = np.inf
    for yaw_deg in np.linspace(-6.0, 6.0, 49):
        rot = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
        d_coarse, _ = tree_pt.query(radar_xyz @ rot.T, distance_upper_bound=1.5)
        score = float(np.mean(radar_weights * np.log1p((np.minimum(d_coarse, 1.5) / 0.20) ** 2)))
        if score < best_score:
            best_score = score
            best_yaw_deg = float(yaw_deg)

    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = Rotation.from_euler("z", best_yaw_deg, degrees=True).as_matrix()

    # 2) 多尺度 Cauchy 混合（Point-to-Plane 为主 + 近距刚度正则）IRLS 精配准
    ranges = np.linalg.norm(radar_xyz, axis=1)
    base_weights = radar_weights / (1.0 + (ranges / 25.0) ** 2)

    converged = False
    total_iters = 0
    for radius, tau, pt_alpha in [(1.0, 0.30, 0.35), (0.50, 0.16, 0.25), (0.28, 0.09, 0.20)]:
        converged = False
        for it in range(35):
            total_iters += 1
            warped = move(radar_xyz, pose)
            d_pl, id_pl = surf_tree.query(warped, distance_upper_bound=radius)
            d_pt, id_pt = tree_pt.query(warped, distance_upper_bound=radius)

            # 对俯仰波束较宽的弱轴施加轻微阻尼以防单站点稀疏几何发散
            H = np.diag([0.05, 0.05, 0.01, 0.02, 0.02, 0.05])
            g = np.zeros(6, dtype=np.float64)

            ok_pl = d_pl < radius
            if ok_pl.sum() >= 15:
                p = warped[ok_pl]
                q = surf_tree.data[id_pl[ok_pl]]
                n = surf_normals[id_pl[ok_pl]]
                res = np.einsum("ij,ij->i", p - q, n)
                w = base_weights[ok_pl] / (1.0 + (res / tau) ** 2)
                J = np.column_stack([np.cross(p, n), n])
                H += (J.T * w) @ J
                g += J.T @ (w * res)

            ok_pt = d_pt < radius
            if ok_pt.sum() >= 15:
                p = warped[ok_pt]
                q = tree_pt.data[id_pt[ok_pt]]
                diff_vec = p - q
                dist2 = np.sum(diff_vec ** 2, axis=1)
                w = pt_alpha * base_weights[ok_pt] / (1.0 + dist2 / (tau ** 2))
                for axis in range(3):
                    e = np.zeros((len(p), 3), dtype=np.float64)
                    e[:, axis] = 1.0
                    Jk = np.column_stack([np.cross(p, e), e])
                    H += (Jk.T * w) @ Jk
                    g += Jk.T @ (w * diff_vec[:, axis])

            delta = np.linalg.solve(H, -g)
            upd = np.eye(4, dtype=np.float64)
            upd[:3, :3] = Rotation.from_rotvec(delta[:3]).as_matrix()
            upd[:3, 3] = delta[3:]
            pose = upd @ pose
            if np.linalg.norm(delta[:3]) < 1e-5 and np.linalg.norm(delta[3:]) < 1e-4:
                converged = True
                break

    if np.linalg.norm(pose[:3, 3]) > 1.0 or Rotation.from_matrix(pose[:3, :3]).magnitude() > np.deg2rad(10.0):
        raise ValueError("Radar-to-LiDAR estimate outside physical mounting range")

    d_before, _ = tree_pt.query(radar_xyz)
    d_after, _ = tree_pt.query(move(radar_xyz, pose))
    metrics = {
        "coarse_yaw_deg": round(best_yaw_deg, 3),
        "iterations": total_iters,
        "converged": converged,
        "median_nn_before_cm": round(float(np.median(d_before) * 100.0), 2),
        "median_nn_after_cm": round(float(np.median(d_after) * 100.0), 2),
        "within_20cm_before_pct": round(float(np.mean(d_before <= 0.20) * 100.0), 2),
        "within_20cm_after_pct": round(float(np.mean(d_after <= 0.20) * 100.0), 2),
    }
    return pose, metrics


__all__ = [
    "RADAR_TOPIC",
    "LIDAR_TOPIC",
    "read_radar_and_em4",
    "denoise_and_aggregate",
    "register_radar_to_em4",
    "difference",
    "mean_pose",
    "move",
]
