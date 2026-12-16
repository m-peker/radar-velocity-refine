"""Downstream effect of refined velocities on 3D multi-object tracking (nuScenes val, official tracking eval).

Tracker: the greedy, velocity-based tracker of CenterPoint (Yin et al., CVPR 2021), reimplemented without
changes in logic. Each detection is back-projected by its own velocity, c - v * dt, and greedily matched to the
previous frame's tracks within a class-specific distance. The tracker therefore uses the detector's velocity
directly, so better velocities should give better association. Nothing is tuned on labels.

Usage: NUSC_ROOT=/path/to/nuscenes NUSC_VERSION=v1.0-trainval \
       python -m tools.track_eval out_dir name=det.json [name2=det2.json ...] [--min_score 0.1]
"""
import argparse
import collections
import collections.abc
import json
import sys
from pathlib import Path

import numpy as np

for _n in ("Iterable", "Mapping", "MutableMapping", "Sequence"):  # motmetrics 1.1.3 on Python >= 3.10
    if not hasattr(collections, _n):
        setattr(collections, _n, getattr(collections.abc, _n))
import inspect  # noqa: E402
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec

from nuscenes.eval.common.config import config_factory  # noqa: E402
from nuscenes.nuscenes import NuScenes  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_refine import config as C  # noqa: E402

TRACK_CLS = ["car", "truck", "bus", "trailer", "pedestrian", "motorcycle", "bicycle"]
# CenterPoint's NUSCENE_CLS_VELOCITY_ERROR (max centre distance after back-projection, m)
MAX_DIST = {"car": 4.0, "truck": 4.0, "bus": 5.5, "trailer": 3.0, "pedestrian": 1.0, "motorcycle": 13.0,
            "bicycle": 3.0}
MAX_AGE = 3  # frames a lost track is kept alive (CenterPoint nuScenes setting)


def track(nusc, results, min_score):
    out = {}
    for scene in nusc.scene:
        if scene["token"] not in VAL_SCENES:
            continue
        tracks, next_id, prev_t = [], 0, None
        st = scene["first_sample_token"]
        while st:
            s = nusc.get("sample", st)
            t = s["timestamp"] / 1e6
            dt = 0.0 if prev_t is None else t - prev_t
            prev_t = t
            dets = [b for b in results.get(st, []) if b["detection_name"] in TRACK_CLS
                    and b["detection_score"] >= min_score]
            dets.sort(key=lambda b: -b["detection_score"])
            dc = np.array([b["translation"][:2] for b in dets]).reshape(-1, 2)
            dv = np.array([b["velocity"][:2] for b in dets], float).reshape(-1, 2)
            back = dc - dv * dt
            tc = np.array([tr["ct"] for tr in tracks]).reshape(-1, 2)
            used_t, match = set(), {}
            if len(dets) and len(tracks):
                D = np.linalg.norm(back[:, None] - tc[None], axis=2)
                for i, b in enumerate(dets):  # greedy, in score order (CenterPoint greedy_assignment)
                    ok = [j for j in np.argsort(D[i]) if j not in used_t
                          and tracks[j]["cls"] == b["detection_name"] and D[i, j] <= MAX_DIST[b["detection_name"]]]
                    if ok:
                        match[i] = ok[0]
                        used_t.add(ok[0])
            new_tracks, frame = [], []
            for i, b in enumerate(dets):
                if i in match:
                    tid = tracks[match[i]]["id"]
                else:
                    tid, next_id = next_id, next_id + 1
                new_tracks.append(dict(id=tid, cls=b["detection_name"], ct=dc[i], v=dv[i], age=0))
                frame.append(dict(sample_token=st, translation=b["translation"], size=b["size"],
                                  rotation=b["rotation"], velocity=b["velocity"][:2], tracking_id=str(tid),
                                  tracking_name=b["detection_name"], tracking_score=b["detection_score"]))
            for j, tr in enumerate(tracks):  # keep unmatched tracks alive, coasting with their velocity
                if j not in used_t and tr["age"] + 1 < MAX_AGE:
                    new_tracks.append(dict(tr, ct=tr["ct"] + tr["v"] * dt, age=tr["age"] + 1))
            tracks = new_tracks
            out[st] = frame
            st = s["next"]
    return out


def main():
    global VAL_SCENES
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--min_score", type=float, default=0.1)
    ap.add_argument("--reuse", action="store_true", help="reuse existing tracking_results.json")
    a = ap.parse_args()
    from nuscenes.utils.splits import create_splits_scenes
    from nuscenes.eval.tracking.evaluate import TrackingEval
    nusc = NuScenes(version=C.NUSC_VERSION, dataroot=C.NUSC_ROOT, verbose=False)
    val_names = set(create_splits_scenes()["val"])
    VAL_SCENES = {s["token"] for s in nusc.scene if s["name"] in val_names}
    cfg = config_factory("tracking_nips_2019")
    summary = {}
    for name, path in (r.split("=", 1) for r in a.runs):
        od = Path(a.out_dir) / name
        od.mkdir(parents=True, exist_ok=True)
        tp = od / "tracking_results.json"
        if not (a.reuse and tp.exists()):
            sub = json.loads(Path(path).read_text())
            res = track(nusc, sub["results"], a.min_score)
            tp.write_text(json.dumps(dict(meta=sub["meta"], results=res)))
            del sub, res
        ev = TrackingEval(config=cfg, result_path=str(tp), eval_set="val", output_dir=str(od),
                          nusc_version=C.NUSC_VERSION, nusc_dataroot=str(C.NUSC_ROOT), verbose=False)
        m = ev.main()
        summary[name] = {k: m[k] for k in ("amota", "amotp", "recall", "mota", "ids", "frag", "tp", "fp", "fn")}
        summary[name]["per_class_amota"] = m["label_metrics"]["amota"]
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in summary[name].items()
                     if k != "per_class_amota"}, flush=True)
    Path(a.out_dir, "summary.json").write_text(json.dumps(summary, indent=1))


VAL_SCENES = set()
if __name__ == "__main__":
    main()
