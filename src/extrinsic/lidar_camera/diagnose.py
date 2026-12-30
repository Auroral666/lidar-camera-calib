"""Trace the original first training group for each standard-length recording."""
import json

from calibrate import ROOT, KEY, select, aggregate, cv2, np
from alignment import AXES, features, response_maps, objective
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


def trace(clouds, responses, K, D, reference):
    # Same scales, objective, units and bounds as em4_camera/alignment.py.
    target = np.r_[np.rad2deg(Rotation.from_matrix(reference[:3, :3] @ AXES.T).as_rotvec()),
                   reference[:3, 3] / .25]
    q = np.zeros(6)
    bounds = [(-2.5, 2.5)] * 3 + [(-2., 2.)] * 3
    steps = []
    for sigma in (18, 9, 4, 2, 1):
        terms = []
        for cloud, raw, weight in zip(clouds, responses, (1., .2)):
            if len(cloud) < 50:
                continue
            field = cv2.GaussianBlur(raw, (0, 0), sigma)
            field[:2, :] = field[-2:, :] = field[:, :2] = field[:, -2:] = 0
            terms.append((cloud @ AXES.T, field, weight))
        result = minimize(objective, q, args=(terms, K, D), jac=True, method="L-BFGS-B",
                          bounds=bounds, options={"ftol": 1e-10, "maxiter": 80, "maxls": 40})
        q = result.x
        steps.append(dict(sigma=sigma, params=q.tolist(), ok=bool(result.success),
                          score=-float(result.fun),
                          score_at_reference=-float(objective(target, terms, K, D)[0]),
                          bound=bool(np.any(np.abs(q) >= [2.499999]*3+[1.999999]*3))))
    return steps


def main():
    cv2.setNumThreads(2)
    config = json.loads((ROOT.parents[2] / "data" / "experiment_baseline(1).json").read_text(encoding="utf-8-sig"))
    camera = config["camera"]
    size = camera["image_size_roi"]
    K, D = np.array(camera["K_ROI"]), np.array(camera["D"])
    ref = np.array(config["all_pairwise_transforms"][KEY]["matrix"])
    rows = []
    for i, bag in enumerate(sorted((ROOT.parents[2] / "data" / "bags").glob("*.bag")), 1):
        groups, _, _ = select(bag, size)
        if sum(map(len, groups)) != 15:
            continue
        with bag.open("rb") as stream:
            scan, color = aggregate(stream, groups[0], size)
        maps = response_maps(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
        steps = trace(features(scan), maps, K, D, ref)
        print(bag.name, "first stage on boundary:", steps[0]["bound"], flush=True)
        rows.append(dict(bag_index=i, steps=steps))
    (ROOT / "control.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
