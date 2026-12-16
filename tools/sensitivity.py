"""Sensitivity of the radar step (no temporal filter) to its four a-priori constants:
sigma_r (radar noise), a multiplier on the label-free prior width sigma_p, the inlier gate, and the box margin.

Velocity refinement does not change positions or scores, so the official TP matching is computed once on the
baseline and the official AVE (same code as mave_bootstrap.ave, which matches the devkit) is recomputed for every
setting from the refined TP velocities. Labels are used only for evaluation, never for choosing values.

Usage: NUSC_ROOT=... NUSC_VERSION=v1.0-trainval python -m tools.sensitivity name det.json out_dir
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.common.loaders import add_center_dist, filter_eval_boxes, load_gt, load_prediction
from nuscenes.eval.detection.data_classes import DetectionBox
from nuscenes.nuscenes import NuScenes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_refine import config as C  # noqa: E402
import tools.radar_velocity_refine as R  # noqa: E402
from tools.mave_bootstrap import VEL_CLASSES  # noqa: E402
import tools.mave_bootstrap as MB  # noqa: E402

MB.LABELS = ["devkit"]
DEFAULT = dict(sr=0.15, pmult=1.0, gate=1.0, margin=0.3)
GRID = dict(sr=[0.05, 0.1, 0.15, 0.25, 0.5, 1.0], pmult=[0.25, 0.5, 1.0, 2.0, 4.0, 16.0],
            gate=[0.25, 0.5, 1.0, 2.0, 1e9], margin=[0.0, 0.3, 0.6, 1.0])


def key(st, t, conf):
    return (st, round(float(t[0]), 3), round(float(t[1]), 3), round(float(conf), 6))


def match(nusc, cfg, path):
    """Official TP matching on the baseline; per prediction: key, class, conf, tp, GT velocity (devkit)."""
    gt = load_gt(nusc, "val", DetectionBox, verbose=False)
    gt = filter_eval_boxes(nusc, add_center_dist(nusc, gt), cfg.class_range, verbose=False)
    pr, _ = load_prediction(path, cfg.max_boxes_per_sample, DetectionBox, verbose=False)
    pr = filter_eval_boxes(nusc, add_center_dist(nusc, pr), cfg.class_range, verbose=False)
    rows, npos = [], {c: 0 for c in VEL_CLASSES}
    for st in gt.sample_tokens:
        g = gt[st]
        p = pr[st] if st in pr.sample_tokens else []
        for cls in VEL_CLASSES:
            gi = [b for b in g if b.detection_name == cls]
            npos[cls] += len(gi)
            pi = [b for b in p if b.detection_name == cls]
            if not pi:
                continue
            conf = np.array([b.detection_score for b in pi])
            order = np.lexsort((np.arange(len(pi)), conf))[::-1]
            gxy = np.array([b.translation[:2] for b in gi]).reshape(-1, 2)
            taken = np.zeros(len(gi), bool)
            for o in order:
                b = pi[o]
                r = dict(k=key(st, b.translation, b.detection_score), cls=cls, conf=b.detection_score, tp=False,
                         pvx=b.velocity[0], pvy=b.velocity[1], gvx=np.nan, gvy=np.nan)
                if len(gi):
                    d = np.linalg.norm(gxy - np.array(b.translation[:2]), axis=1)
                    d[taken] = np.inf
                    j = int(np.argmin(d))
                    if d[j] < cfg.dist_th_tp:
                        taken[j] = True
                        r.update(tp=True, gvx=gi[j].velocity[0], gvy=gi[j].velocity[1])
                rows.append(r)
    return pd.DataFrame(rows), npos


def sig_p_of(items, results, sr, gate):
    """Label-free prior width from the gated returns, exactly as in radar_velocity_refine.py."""
    sp = {}
    items = [dict(it, r=it["r_all"][np.abs(it["r_all"] - np.median(it["r_all"])) < gate]) for it in items
             if len(it["r_all"])]
    for cls in sorted({it["cls"] for it in items}):
        rb = [(it["r"].mean(), len(it["r"])) for it in items if it["cls"] == cls and len(it["r"]) >= 3
              and results[it["st"]][it["bi"]]["detection_score"] >= 0.3]
        if len(rb) < 50:
            sp[cls] = 1.0
            continue
        mr, n = np.array([x for x, _ in rb]), np.array([k for _, k in rb])
        s2 = R.rscale(mr) ** 2 - np.median(R.SIGMA_R_CLS.get(cls, sr) ** 2 / n)
        sp[cls] = float(np.sqrt(max(s2, 0.05 ** 2)))
    return sp


def refined_vel(items, results, sr, pmult, gate):
    sp = sig_p_of(items, results, sr, gate)
    out = {}
    for it in items:
        U, r = it["U_all"], it["r_all"]
        keep = np.abs(r - np.median(r)) < gate
        U, r = U[keep], r[keep]
        if len(r) == 0:
            continue
        s = R.SIGMA_R_CLS.get(it["cls"], sr)
        A = U.T @ U / s ** 2 + np.eye(2) / (pmult * sp[it["cls"]]) ** 2
        dv = it["R"].T @ np.linalg.solve(A, U.T @ r / s ** 2)
        b = results[it["st"]][it["bi"]]
        out[key(it["st"], b["translation"], b["detection_score"])] = (b["velocity"][0] + dv[0],
                                                                      b["velocity"][1] + dv[1])
    return out


def mave_of(tab, npos, newv):
    t = tab.copy()
    v = t.k.map(newv)
    has = v.notna().to_numpy()
    vx = np.where(has, [x[0] if isinstance(x, tuple) else 0 for x in v], t.pvx)
    vy = np.where(has, [x[1] if isinstance(x, tuple) else 0 for x in v], t.pvy)
    t["ve_devkit"] = np.hypot(vx - t.gvx, vy - t.gvy)
    vals = []
    for cls in VEL_CLASSES:
        d = t[t.cls == cls].sort_values("conf", ascending=False, kind="stable")
        vals.append(MB.ave(d, npos[cls])["devkit"])
    return float(np.nanmean(vals))


def main():
    name, path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    nusc = NuScenes(version=C.NUSC_VERSION, dataroot=C.NUSC_ROOT, verbose=False)
    cfg = config_factory("detection_cvpr_2019")
    tab, npos = match(nusc, cfg, path)
    print(f"{name}: baseline mAVE {mave_of(tab, npos, {}):.4f}", flush=True)
    results = json.loads(Path(path).read_text())["results"]
    samples = list(results)
    R.GATE = 1e9  # keep every return in the box; the gate is applied per setting below
    rows = []
    for margin in GRID["margin"]:
        R.MARGIN = margin
        items = R.collect(nusc, results, samples)
        for it in items:
            it["U_all"], it["r_all"] = it["U"], it["r"]
        settings = [dict(DEFAULT, margin=margin)] if margin != DEFAULT["margin"] else \
            [dict(DEFAULT, **{p: v}) for p in ("sr", "pmult", "gate") for v in GRID[p]]
        for s in settings:
            m = mave_of(tab, npos, refined_vel(items, results, s["sr"], s["pmult"], s["gate"]))
            rows.append(dict(s, mave=m))
            print(name, s, round(m, 4), flush=True)
    df = pd.DataFrame(rows).drop_duplicates()
    df["detector"] = name
    df.to_csv(out / f"sensitivity_{name}.csv", index=False)


if __name__ == "__main__":
    main()
