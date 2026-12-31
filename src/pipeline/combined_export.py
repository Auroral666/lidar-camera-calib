"""Publish the latest successful component calibrations in the project JSON format."""
from datetime import datetime
import json
import os
from pathlib import Path
from itertools import permutations
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "outputs" / "内外参联合标定结果" / "calibration_result.json"
CAM = "T_camera_optical_from_em4"
LID = "T_em4_from_lark2"
RAD = "T_em4_from_altos_v4"
FRAME_BY_KEY = {
    CAM: "camera_optical",
    LID: "lark2",
    RAD: "altos_v4",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def camera_params(report):
    size = [report["image_size"][k] for k in ("width", "height")]
    roi, full, offset = size, size, [0, 0]
    K = np.array(report["K"], float)
    if size == [5320, 4600]:
        roi, offset = [5320, 2568], [0, 1016]
        K[1, 2] -= 1016
    elif size == [5320, 2568]:
        full, offset = [5320, 4600], [0, 1016]
    original = K.copy()
    original[:2, 2] += offset
    D = np.array(report["D"]).ravel().tolist()
    if len(D) not in (5, 8):
        raise ValueError("Unsupported distortion model")
    return dict(image_size_roi=roi, full_sensor_image_size=full, roi_offset_xy=offset,
                roi_operation="centered vertical crop, no scaling" if roi != full else "none",
                K_ROI=K.tolist(), K_full_derived_from_ROI=original.tolist(),
                K_full_note="Project crop convention; check sensor mode before use.",
                distortion_model="OpenCV rational radial+tangential, 8 coefficients" if len(D)==8
                else "OpenCV Brown, 5 coefficients",
                D_order=["k1","k2","p1","p2","k3","k4","k5","k6"][:len(D)], D=D)


def mean(items):
    T = np.eye(4)
    T[:3,:3] = Rotation.from_matrix(np.stack([p[:3,:3] for p in items])).mean().as_matrix()
    T[:3,3] = np.mean([p[:3,3] for p in items], axis=0)
    return T


def fuse(rows, key):
    groups = {}
    for row in rows:
        name = row["bag"]
        if name in ("2026-11-06-09-59-07.bag", "2026-11-06-10-01-49.bag"):
            name = "stop_2_3"
        groups.setdefault(name, [])
        if key in row and not row.get("status", "").startswith("review"):
            groups[name].append(np.array(row[key]))
    poses = {n:mean(v) for n,v in groups.items() if v}
    angle_tol, shift_tol = (0.80, 0.28) if key == RAD else (0.25, 0.08)
    choices = []
    for p in poses.values():
        near, cost = [], 0.
        for n,q in poses.items():
            angle = np.degrees(Rotation.from_matrix(p[:3,:3] @ q[:3,:3].T).magnitude()) / angle_tol
            shift = np.linalg.norm(p[:3,3]-q[:3,3]) / shift_tol
            if max(angle,shift) <= 1:
                near.append(n)
                cost += angle**2 + shift**2
        choices.append((-len(near),cost,near))
    keep = min(choices,key=lambda v:v[:2])[2] if choices else []
    min_required = len(poses) if key == RAD else len(groups)
    if 2*len(keep) <= min_required:
        raise ValueError("No majority for " + key + ". Previous export retained.")
    return mean([poses[n] for n in keep]), keep


def publish(intrinsic=None, rows=None, key=None, used=None, locked=None, *, fresh=False, expected_id=None):
    import msvcrt
    # Serialize simultaneous exports from different calibration programs.
    lock_dir = ROOT / "outputs" / "内外参联合标定结果"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / ".publish.lock").open("a+b") as handle:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        try:
            tag = _publish(intrinsic, rows, key, used, locked, fresh, expected_id)
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    print("内外参汇总", TARGET, flush=True)


    return tag


def _publish(intrinsic, rows, key, used, locked, fresh, expected_id):
    now = datetime.now().astimezone()
    tag = now.strftime("calibration_%Y%m%d_%H%M%S_%f")
    prev = read(TARGET) if not fresh and TARGET.exists() else {}
    if expected_id is not None and prev.get("baseline_id") != expected_id:
        raise ValueError("标定期间汇总文件已被其他任务更新，停止合并。")
    meta = prev.get("provenance", {})
    camera = prev.get("camera")
    if intrinsic is not None or camera is None:
        if intrinsic is None:
            base = ROOT / "outputs" / "内参标定结果"
            intrinsic = base / (base/"latest_result.txt").read_text(encoding="utf-8-sig").strip() / "calibration.json"
        camera = camera_params(read(intrinsic))
        meta["intrinsic"] = dict(source=os.path.relpath(intrinsic, ROOT),
                                 modified=datetime.fromtimestamp(intrinsic.stat().st_mtime).astimezone().isoformat())
    poses = {n:np.array(v) for n,v in prev.get("independent_transforms_to_em4",{}).items()}
    poses["em4"] = np.eye(4)
    if locked:
        data = read(locked)
        for k, n in [(CAM, "camera_optical"), (LID, "lark2"), (RAD, "altos_v4")]:
            if k not in data:
                continue
            m = np.array(data[k]["matrix"])
            poses[n] = np.linalg.inv(m) if k==CAM else m
            meta[k] = dict(source=os.path.relpath(locked, ROOT), kept=data[k]["kept"],
                           modified=datetime.fromtimestamp(locked.stat().st_mtime).astimezone().isoformat())
        if CAM in data and locked.with_name("camera.json").exists():
            meta[CAM]["intrinsics_used"] = read(locked.with_name("camera.json"))
    if rows is not None:
        m, keep = fuse(rows,key)
        poses[FRAME_BY_KEY[key]] = np.linalg.inv(m) if key==CAM else m
        meta[key] = dict(bags=[r["bag"] for r in rows], kept=keep, modified=now.isoformat())
        if key==CAM:
            meta[key]["intrinsics_used"] = {k:used[k] for k in ("image_size_roi","K_ROI","D","D_order")}
    if CAM in meta:
        a = meta[CAM]["intrinsics_used"]
        meta["camera_intrinsics_match_extrinsic_fit"] = all(a[k]==camera[k] for k in ("K_ROI","D","D_order","image_size_roi"))
        if not meta["camera_intrinsics_match_extrinsic_fit"]:
            print("注意：汇总内参与相机外参求解所用内参不同，请重新验证配准。")
    pairs = {}
    for source,target in permutations(poses,2):
        m = np.linalg.inv(poses[target]) @ poses[source]
        pairs[f"T_{target}_from_{source}"] = dict(source_frame=source,target_frame=target,
                                                  matrix=m.tolist(),origin="derived_via_em4")
    meta["missing_frames"] = sorted({"camera_optical","lark2","altos_v4","ins_original"}-set(poses))
    if expected_id is not None and meta[CAM]["intrinsics_used"] != camera:
        raise ValueError("汇总内参被修改，停止合并。")
    status = "intrinsics_only" if len(poses)==1 else "partial"
    if CAM in meta and LID in meta and RAD in meta:
        status = "complete" if meta["camera_intrinsics_match_extrinsic_fit"] else "intrinsics_mismatch"
    doc = dict(calibration_status=status, baseline_id=tag, prepared_date=now.date().isoformat(),
               external_direction_confirmed_by_supplier=False, direction_status="Local calibration; directions defined by solvers",
               convention=dict(point_vectors="column vectors",translation_unit="metre",
                               formula="p_target = T_target_from_source @ [x_source,y_source,z_source,1]^T",
                               camera_optical_axes="X right, Y down, Z forward",other_frame_axes="native sensor frames"),
               camera=camera, independent_transforms_to_em4={n:p.tolist() for n,p in poses.items()},
               all_pairwise_transforms=pairs, provenance=meta)
    payload = json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    temp = TARGET.with_suffix(".json.tmp")
    temp.write_text(payload,encoding="utf8")
    temp.replace(TARGET)
    return tag


if __name__ == "__main__":
    publish()
