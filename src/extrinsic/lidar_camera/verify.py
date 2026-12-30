"""Verify the seven-recording experiment and export the comparison table."""
import csv
import itertools
import json

from calibrate import ROOT, KEY, difference, np, cv2
from solver import consensus, transform


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    out = ROOT.parents[2] / "outputs" / "外参标定结果" / "相机与激光雷达"
    base = load(ROOT.parents[2] / "data" / "experiment_baseline(1).json")
    ref = np.array(base["all_pairwise_transforms"][KEY]["matrix"])
    rows = load(out / "summary.json")["records"]
    assert len(rows) == 7
    tables, poses = [], {}
    for idx, item in enumerate(rows, 1):
        row = load(out / (item["bag"][:-4] + ".json"))
        assert row["bag"] == item["bag"]
        train = [p for t in row["trials"] for p in t["pairs"]]
        held = row["held_out"]
        for k in ("lidar_frame", "image_frame"):
            assert len(set(p[k] for p in train+held)) == len(train)+len(held)
        assert max(p["abs_dt_ms"] for p in train+held) <= row["pair_limit_ms"]
        if KEY not in row:
            raise AssertionError(f"Rejected bag {idx}")
        pose = np.array(row[KEY])
        assert np.allclose(item[KEY], pose)
        assert np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3))
        assert abs(np.linalg.det(pose[:3,:3])-1) < 1e-7
        trials = [np.array(t["pose"]) if t["pose"] is not None else None for t in row["trials"]]
        recomputed, keep = consensus(trials)
        assert keep == row["kept_zero_based"] and np.allclose(recomputed, pose)
        check = difference(pose, ref)
        assert abs(check["translation_cm"] - row["vs_reference"]["translation_cm"]) < 1e-7
        assert abs(check["angle_deg"] - row["vs_reference"]["angle_deg"]) < 1e-7
        poses[idx] = pose
        evaluation = row["evaluation"]
        assert held == evaluation["pairs"]
        scores = evaluation["edge_proximity_full_size_px"]
        hits = [scores[k]["within_6px_percent"] for k in ("initial", "estimate", "reference")]
        shift = evaluation["estimate_vs_reference_pixel_shift"]["median"]
        data = [check["angle_deg"],check["translation_cm"],shift,*hits]
        values = [round(x, 5) for x in data]
        tables.append([idx, row["bag"], row["status"], row["pair_limit_ms"],
                       len(train), len(held), *values])
        print(idx, len(train), len(held), values, "spread",
              max(round(row["within_bag"][j]["translation_cm"],3) for j in keep))
        jpg = out / (item["bag"][:-4]+".jpg")
        assert cv2.imdecode(np.frombuffer(jpg.read_bytes(), np.uint8), 1).shape[:2] == (1926,1330)
    with (out / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index","bag","status","max_dt_ms","train","held","angle_deg",
                    "translation_cm","median_shift_px","initial_hit_pct","fit_hit_pct","ref_hit_pct"])
        w.writerows(tables)
    # Count recordings 2 and 3 as one position in cross-position statistics.
    same = difference(poses[2], poses[3])
    print("repeat", same)
    merge, kept = consensus([poses[2],poses[3]])
    assert kept == [0, 1]
    locations = {2:merge, **{i:poses[i] for i in (4,5,6,7)}}
    comparisons = [dict(pair=[i,j], **difference(locations[i],locations[j]))
                   for i,j in itertools.combinations(locations,2)]
    print("between positions (median, max)",
          [(k, np.median([c[k] for c in comparisons]),max(c[k] for c in comparisons))
           for k in ("angle_deg","translation_cm")])
    (out / "repeatability.json").write_text(json.dumps(dict(
        same_position_2_3=same, standard_positions_2_4_5_6_7=comparisons),
        indent=2, allow_nan=False), encoding="utf-8")
    # No majority or no accepted solutions must not produce an estimate.
    zero = transform(np.zeros(6))
    outlier = zero.copy()
    outlier[0, 3] += .2
    assert consensus([zero,outlier])[0] is None
    assert consensus([None,None,zero])[0] is None
    assert consensus([zero,zero,outlier])[1] == [0,1]


if __name__ == "__main__":
    main()
