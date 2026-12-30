"""Compare identical pose seeds with and without range weighting on the 21 fits."""
from calibrate import (data, split, refine, mean_pose, np, json, RESULTS, KEY, cKDTree,
                       ThreadPoolExecutor, difference)
from benchmark import read, stability


def run(scene):
    path = data.DEFAULT_DATA / scene["bag"]
    train, _ = split(path)
    trials = []
    with path.open("rb") as stream:
        for pair, trial in zip(train, scene["trials"], strict=True):
            assert all(trial[k] == v for k, v in data.describe(pair).items())
            source, target = data.clouds(stream, pair)
            seed = np.array(trial[KEY])
            pose, info = refine(source, cKDTree(target), seed, use_range=False)
            trials.append(dict(pose=pose.tolist(), diagnostic=info))
    m = mean_pose([np.array(r["pose"]) for r in trials])
    print(path.name, (m[:3, 3]*100).round(3), flush=True)
    return dict(bag=path.name, trials=trials, mean=m.tolist())


if __name__ == "__main__":
    original = read(data.HERE / "results" / "result.json")
    with ThreadPoolExecutor(2) as pool:
        records = list(pool.map(run, original["scenes"]))
    stats = stability({i:np.array(r["mean"]) for i,r in enumerate(records,1)},
                      data.load_reference(data.DEFAULT_REFERENCE))
    print(stats["stats"], stats["mean_vs_reference"], stats["repeat_2_3"])
    result = dict(unweighted=stats, records=records)
    (RESULTS/"ablation.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
