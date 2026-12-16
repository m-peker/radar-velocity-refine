"""Official nuScenes detection eval (val) under two velocity-label definitions:
  devkit   = nusc.box_velocity (central difference, the official labels)
  smoothed = local quadratic fit of the labelled track, +-1 s (radar agrees better with it)
Only the GT velocity changes; boxes, matching and every other metric stay identical.

Usage: NUSC_ROOT=/path/to/nuscenes NUSC_VERSION=v1.0-trainval python -m tools.rerank_mave name=path/to/results.json ...
"""
import json
import sys
from pathlib import Path

import numpy as np
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.detection.evaluate import DetectionEval
from nuscenes.nuscenes import NuScenes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_refine import config as C  # noqa: E402


def smoothed_velocity_fn(nusc, half_window=2, deg=2):
    A = {a["token"]: a for a in nusc.sample_annotation}
    ts = {s["token"]: s["timestamp"] / 1e6 for s in nusc.sample}
    cache = {}
    for inst in nusc.instance:
        toks, tok = [], inst["first_annotation_token"]
        while tok:
            toks.append(tok)
            tok = A[tok]["next"]
        t = np.array([ts[A[k]["sample_token"]] for k in toks])
        xyz = np.array([A[k]["translation"] for k in toks])
        for i, k in enumerate(toks):
            if half_window <= i < len(toks) - half_window:
                sl = slice(i - half_window, i + half_window + 1)
                tt = t[sl] - t[i]
                cache[k] = np.array([np.polyfit(tt, xyz[sl, 0], deg)[-2], np.polyfit(tt, xyz[sl, 1], deg)[-2], 0.0])
    orig = nusc.box_velocity

    def box_velocity(token, max_time_diff=1.5):
        return cache[token] if token in cache else orig(token, max_time_diff)
    return box_velocity, orig


def restrict_to_subset(path):
    """Evaluate only on the samples of `path` (e.g. when not all val images are available).
    GT and every prediction file are filtered to that sample set; the metric code itself is unchanged."""
    import nuscenes.eval.detection.evaluate as ev
    keep = set(json.loads(Path(path).read_text())["results"])
    lg, lp = ev.load_gt, ev.load_prediction

    def load_gt(*a, **k):
        g = lg(*a, **k)
        g.boxes = {s: b for s, b in g.boxes.items() if s in keep}
        return g

    def load_prediction(*a, **k):
        p, meta = lp(*a, **k)
        p.boxes = {s: b for s, b in p.boxes.items() if s in keep}
        return p, meta
    ev.load_gt, ev.load_prediction = load_gt, load_prediction
    print(f"subset evaluation: {len(keep)} samples", flush=True)


def main():
    import os
    if os.environ.get("SUBSET_JSON"):
        restrict_to_subset(os.environ["SUBSET_JSON"])
    runs = dict(a.split("=", 1) for a in sys.argv[1:])
    nusc = NuScenes(version=C.NUSC_VERSION, dataroot=C.NUSC_ROOT, verbose=False)
    smooth, orig = smoothed_velocity_fn(nusc)
    cfg = config_factory("detection_cvpr_2019")
    out_root = C.OUTPUT_DIR / "vel_audit" / "rerank"
    summary = {}
    for name, path in runs.items():
        for label, fn in [("devkit", orig), ("smoothed", smooth)]:
            nusc.box_velocity = fn
            od = out_root / name / label
            od.mkdir(parents=True, exist_ok=True)
            ev = DetectionEval(nusc, config=cfg, result_path=path, eval_set="val", output_dir=str(od), verbose=False)
            m, _ = ev.evaluate()
            d = m.serialize()
            summary.setdefault(name, {})[label] = dict(
                NDS=d["nd_score"], mAP=d["mean_ap"], mAVE=d["tp_errors"]["vel_err"],
                AVE_per_class={c: v["vel_err"] for c, v in d["label_tp_errors"].items()})
            print(name, label, {k: round(v, 4) for k, v in summary[name][label].items() if k != "AVE_per_class"},
                  flush=True)
    nusc.box_velocity = orig
    (out_root / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
