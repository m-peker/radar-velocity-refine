"""Scene-level bootstrap of the official MAN TruckScenes mAVE (detection_cvpr_2024, val), paired between runs.

Reuses the devkit-exact TP matching / AVE reimplementation of tools/mave_bootstrap.py with the TruckScenes loaders.
Classes without any TP score 1.0 (as in the devkit), so the point estimates match ts_eval.py.

Usage: python -m tools.ts_bootstrap name=path.json [name2=path2.json ...]   (first run = reference for paired CIs)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from truckscenes import TruckScenes
from truckscenes.eval.common.loaders import add_center_dist, filter_eval_boxes, load_gt, load_prediction
from truckscenes.eval.detection.config import config_factory
from truckscenes.eval.detection.data_classes import DetectionBox

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import mave_bootstrap as mb  # noqa: E402

VEL_CLASSES = ["car", "truck", "bus", "trailer", "other_vehicle", "pedestrian", "motorcycle", "bicycle", "animal"]
mb.VEL_CLASSES, mb.LABELS = VEL_CLASSES, ["devkit"]
EVAL_CLASSES = os.environ.get("TS_CLASSES", ",".join(VEL_CLASSES)).split(",")  # classes averaged in mAVE
mb.load_prediction, mb.add_center_dist, mb.filter_eval_boxes, mb.DetectionBox = (
    load_prediction, add_center_dist, filter_eval_boxes, DetectionBox)
B = int(os.environ.get("BOOT_B", 1000))
RNG = np.random.default_rng(42)


def mave(tab, npos_by, scene_w):
    w = tab.scene.map(scene_w).fillna(0).astype(int).to_numpy()
    rep = tab.loc[np.repeat(tab.index.to_numpy(), w)]
    res = []
    for cls in EVAL_CLASSES:
        d = rep[rep.cls == cls].sort_values("conf", ascending=False, kind="stable")
        npos = int((npos_by[cls] * scene_w.reindex(npos_by[cls].index).fillna(0)).sum()) if cls in npos_by else 0
        a = mb.ave(d, npos)["devkit"]
        res.append(1.0 if np.isnan(a) else a)
    return float(np.mean(res))


def main():
    runs = dict(a.split("=", 1) for a in sys.argv[1:])
    out = Path(os.environ.get("TS_BOOT_DIR", "outputs/truckscenes/bootstrap"))
    out.mkdir(parents=True, exist_ok=True)
    ts = TruckScenes(os.environ.get("TS_VERSION", "v1.2-trainval"),
                     os.environ.get("TS_ROOT", "data/man-truckscenes"), verbose=False)
    cfg = config_factory("detection_cvpr_2024")
    scene_of = {s["token"]: s["scene_token"] for s in ts.sample}
    g = load_gt(ts, "val", DetectionBox, verbose=False)
    g = filter_eval_boxes(ts, add_center_dist(ts, g), cfg.class_range, verbose=False)
    gts = {"devkit": g}
    rows = [(scene_of[st], b.detection_name) for st in g.sample_tokens for b in g[st]]
    npos_tab = pd.DataFrame(rows, columns=["scene", "cls"]).groupby(["cls", "scene"]).size()
    npos_by = {c: npos_tab[c] for c in VEL_CLASSES if c in npos_tab.index.get_level_values(0)}
    scenes = np.array(sorted({scene_of[st] for st in g.sample_tokens}))

    tabs = {}
    for name, path in runs.items():
        f = out / f"match_{name}.parquet"
        if not f.exists():
            t = mb.match_table(ts, cfg, path, gts)
            t["scene"] = t["sample"].map(scene_of)
            t.to_parquet(f)
        tabs[name] = pd.read_parquet(f)
        print("matched", name, flush=True)

    full = pd.Series(1, index=scenes)
    point = {n: mave(t, npos_by, full) for n, t in tabs.items()}
    boot = []
    for b in range(B):
        w = pd.Series(RNG.choice(scenes, len(scenes), replace=True)).value_counts()
        boot.append({n: mave(t, npos_by, w) for n, t in tabs.items()})
        if b % 100 == 0:
            print("boot", b, flush=True)
    bd = pd.DataFrame(boot)
    ref = list(tabs)[0]
    pc = lambda x: f"[{np.percentile(x, 2.5):.3f}, {np.percentile(x, 97.5):.3f}]"  # noqa: E731
    lines = [f"Scene bootstrap, B={B}, {len(scenes)} val scenes"]
    for n in tabs:
        lines.append(f"{n:10s} mAVE {point[n]:.4f}  CI {pc(bd[n])}")
        if n != ref:
            d = bd[ref] - bd[n]
            lines.append(f"  gain vs {ref}: {point[ref] - point[n]:+.4f}  CI {pc(d)}  "
                         f"({100 * (point[ref] - point[n]) / point[ref]:.1f}%)")
    txt = "\n".join(lines)
    (out / os.environ.get("TS_SUMMARY", "summary.txt")).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
