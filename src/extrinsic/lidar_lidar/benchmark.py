"""Self-contained benchmark for the seven stationary recordings (no baseline file required)."""
from calibrate import (data, split, mean_pose, difference, np, json, RESULTS, KEY)
from lidar2lidar.registration import evaluate, summarize
from itertools import combinations
import csv

METHODS = ("original", "raw", "refined")
# GNSS checks on these recordings showed that recordings 2 and 3 share a stop.
GROUPS = ((1,), (2, 3), (4,), (5,), (6,), (7,))


def by_location(poses):
    return [mean_pose([poses[i] for i in group]) for group in GROUPS]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def stability(poses):
    loc = by_location(poses)
    pairs = [dict(locations=[GROUPS[i], GROUPS[j]], **difference(loc[i], loc[j]))
             for i, j in combinations(range(len(loc)), 2)]
    stats = {}
    for field in ("rotation_deg", "translation_cm"):
        values = [p[field] for p in pairs]
        stats[field] = dict(median=float(np.median(values)), max=float(max(values)))
    mean = mean_pose(loc)
    return dict(repeat_2_3=difference(poses[2], poses[3]), pairwise=pairs, stats=stats,
                xyz_std_cm=(np.std(np.stack(loc)[:, :3, 3], axis=0) * 100).tolist(),
                mean=mean.tolist())


def benchmark():
    bags = sorted(data.DEFAULT_DATA.glob("*.bag"))
    assert len(bags) == 7, f"Expected 7 bags in {data.DEFAULT_DATA}, found {len(bags)}"
    rows, poses = {}, {m: {} for m in METHODS}
    for i, path in enumerate(bags, 1):
        row = read(RESULTS / (path.stem + ".json"))
        assert row["bag"] == path.name
        for method in METHODS:
            p = np.array(row[method])
            assert np.allclose(p[:3, :3].T @ p[:3, :3], np.eye(3))
            assert abs(np.linalg.det(p[:3, :3]) - 1) < 1e-7
            assert np.allclose(p[3], [0, 0, 0, 1])
            poses[method][i] = p
        rows[i] = row

    report = {m: stability(v) for m, v in poses.items()}
    matrix, csv_rows = {}, []
    for idx, row in rows.items():
        path = data.DEFAULT_DATA / row["bag"]
        _, held = split(path)
        candidates = {}
        for method in METHODS:
            candidates[method] = poses[method][idx]
            locations = by_location(poses[method])
            train = [p for g, p in zip(GROUPS, locations) if idx not in g]
            candidates[method + "_loo"] = mean_pose(train)
            candidates[method + "_mean"] = np.array(report[method]["mean"])
        parts = {k: [] for k in candidates}
        with path.open("rb") as stream:
            for pair in held:
                dist = evaluate(*data.clouds(stream, pair), candidates)
                for name, values in dist.items():
                    parts[name].append(values)
        metrics = {k: summarize(v) for k, v in parts.items()}
        geometry = row["trials"][0]["geometry"]
        matrix[idx] = dict(bag=path.name, geometry=geometry, validation=metrics,
                           n_trials=len(row["refined_deviations"]))
        print(idx, "hit%", np.round([metrics[k]["within_10cm_pct"] for k in candidates], 2), flush=True)
        for name, p in candidates.items():
            m = metrics[name]
            csv_rows.append([idx, path.name, name, *np.round(100 * p[:3, 3], 5),
                             m["median_nn_cm"], m["p90_nn_cm"], m["within_10cm_pct"]])

    means = {}
    for name in candidates:
        means[name] = {}
        for col in ("median_nn_cm", "p90_nn_cm", "within_10cm_pct"):
            vals = [np.mean([matrix[i]["validation"][name][col] for i in g]) for g in GROUPS]
            means[name][col] = float(np.mean(vals))
        print(name, np.round(list(means[name].values()), 4))

    for m, r in report.items():
        print(m, r["stats"], "repeat", r["repeat_2_3"], "std", r["xyz_std_cm"])

    with (RESULTS / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(["index", "bag", "method", "tx_cm", "ty_cm", "tz_cm",
                      "median_nn_cm", "p90_nn_cm", "within_10cm_pct"])
        out.writerows(csv_rows)

    selected = dict(direction=KEY, translation_unit="m", locations=GROUPS, selected_method="raw")
    selected[KEY] = report["raw"]["mean"]
    (RESULTS / "candidate.json").write_text(json.dumps(selected, indent=2, allow_nan=False), encoding="utf8")

    result = dict(direction=KEY, translation_unit="m", locations=GROUPS, selected_method="raw",
                  methods=report, records=matrix, equal_location_metrics=means)
    (RESULTS / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    benchmark()
