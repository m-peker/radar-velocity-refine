"""Scene-level bootstrap of nuScenes mAVE, and paired label-definition effects.

Step 1 (slow, once): replicate the official TP matching (center distance < 2 m, greedy by confidence, per sample)
and store every prediction with its matched GT velocity under two label definitions (devkit, smoothed).
Matching is per sample, so it is independent of scene resampling -> the official AVE can be recomputed for
any multiset of scenes in milliseconds.
Step 2: bootstrap scenes (B resamples), report mAVE CIs and paired differences between detectors / labels.

Usage: NUSC_ROOT=/path/to/nuscenes NUSC_VERSION=v1.0-trainval python -m tools.mave_bootstrap name=path.json ...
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
from tools.rerank_mave import smoothed_velocity_fn  # noqa: E402

VEL_CLASSES = ["car", "truck", "bus", "trailer", "construction_vehicle", "pedestrian", "motorcycle", "bicycle"]
B = int(__import__("os").environ.get("BOOT_B", 1000))
RNG = np.random.default_rng(42)


def match_table(nusc, cfg, pred_path, gts):
    preds, _ = load_prediction(pred_path, cfg.max_boxes_per_sample, DetectionBox, verbose=False)
    preds = add_center_dist(nusc, preds)
    preds = filter_eval_boxes(nusc, preds, cfg.class_range, verbose=False)
    gt0 = gts["devkit"]
    rows = []
    for st in gt0.sample_tokens:
        g = gt0[st]
        p = preds[st] if st in preds.sample_tokens else []
        for cls in VEL_CLASSES:
            gi = [i for i, b in enumerate(g) if b.detection_name == cls]
            pi = [i for i, b in enumerate(p) if b.detection_name == cls]
            if not pi:
                continue
            conf = np.array([p[i].detection_score for i in pi])
            order = np.lexsort((np.arange(len(pi)), conf))[::-1]  # same tie-break as the devkit
            gxy = np.array([g[i].translation[:2] for i in gi]).reshape(-1, 2)
            taken = np.zeros(len(gi), bool)
            for o in order:
                pb = p[pi[o]]
                r = dict(sample=st, cls=cls, conf=pb.detection_score, tp=False, dist=float(pb.ego_dist))
                if len(gi):
                    d = np.linalg.norm(gxy - np.array(pb.translation[:2]), axis=1)
                    d[taken] = np.inf
                    j = int(np.argmin(d))
                    if d[j] < cfg.dist_th_tp:
                        taken[j] = True
                        pv = np.array(pb.velocity)
                        r.update(tp=True, gspeed=float(np.linalg.norm(gts["devkit"][st][gi[j]].velocity)),
                                 **{f"ve_{k}": float(np.linalg.norm(np.array(gts[k][st][gi[j]].velocity) - pv))
                                    for k in gts})
                rows.append(r)
    return pd.DataFrame(rows)


def ave(df, npos):
    """Official AVE for one class from a (possibly resampled) prediction table; df sorted by conf desc."""
    if npos == 0 or not df.tp.any():
        return {k: np.nan for k in LABELS}
    tp = df.tp.to_numpy()
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    conf = df.conf.to_numpy()
    rec = ctp / npos
    ri = np.linspace(0, 1, 101)
    conf_i = np.interp(ri, rec, conf, right=0)
    nz = np.nonzero(conf_i)[0]
    last = nz[-1] if len(nz) else 0
    first = round(100 * 0.1) + 1
    tconf = conf[tp]
    out = {}
    for k in LABELS:
        e = df[f"ve_{k}"].to_numpy()[tp]
        ok = ~np.isnan(e)  # devkit cummean is NaN-aware (skips NaN errors)
        cnt = np.cumsum(ok)
        cm = np.divide(np.nancumsum(e), cnt, out=np.zeros(len(e)), where=cnt != 0) if ok.any() else np.ones(len(e))
        curve = np.interp(conf_i[::-1], tconf[::-1], cm[::-1])[::-1]
        out[k] = 1.0 if last < first else float(np.mean(curve[first:last + 1]))
    return out


def mave(tab, npos_by, scene_w):
    """scene_w: Series scene -> multiplicity."""
    res = {k: [] for k in LABELS}
    w = tab.scene.map(scene_w).fillna(0).astype(int).to_numpy()
    rep = tab.loc[np.repeat(tab.index.to_numpy(), w)]
    for cls in VEL_CLASSES:
        d = rep[rep.cls == cls].sort_values("conf", ascending=False, kind="stable")
        npos = int((npos_by[cls] * scene_w.reindex(npos_by[cls].index).fillna(0)).sum()) if cls in npos_by else 0
        a = ave(d, npos)
        for k in LABELS:
            res[k].append(a[k])
    return {k: float(np.nanmean(v)) for k, v in res.items()}


LABELS = ["devkit", "smoothed"]


def main():
    runs = dict(a.split("=", 1) for a in sys.argv[1:])
    out = C.OUTPUT_DIR / "vel_audit" / "bootstrap"
    out.mkdir(parents=True, exist_ok=True)
    nusc = NuScenes(version=C.NUSC_VERSION, dataroot=C.NUSC_ROOT, verbose=False)
    cfg = config_factory("detection_cvpr_2019")
    scene_of = {s["token"]: s["scene_token"] for s in nusc.sample}

    gts = {}
    smooth, orig = smoothed_velocity_fn(nusc)
    for k, fn in [("devkit", orig), ("smoothed", smooth)]:
        nusc.box_velocity = fn
        g = load_gt(nusc, "val", DetectionBox, verbose=False)
        g = add_center_dist(nusc, g)
        gts[k] = filter_eval_boxes(nusc, g, cfg.class_range, verbose=False)
    nusc.box_velocity = orig
    gt_rows = [(scene_of[st], b.detection_name) for st in gts["devkit"].sample_tokens for b in gts["devkit"][st]]
    npos_tab = pd.DataFrame(gt_rows, columns=["scene", "cls"]).groupby(["cls", "scene"]).size()
    npos_by = {c: npos_tab[c] for c in VEL_CLASSES if c in npos_tab.index.get_level_values(0)}
    scenes = np.array(sorted({scene_of[st] for st in gts["devkit"].sample_tokens}))

    tabs = {}
    for name, path in runs.items():
        f = out / f"match_{name}.parquet"
        if not f.exists():
            t = match_table(nusc, cfg, path, gts)
            t["scene"] = t["sample"].map(scene_of)
            t.to_parquet(f)
        tabs[name] = pd.read_parquet(f)

    lines = []
    full = pd.Series(1, index=scenes)
    point = {n: mave(t, npos_by, full) for n, t in tabs.items()}
    for n, m in point.items():
        lines.append(f"{n:14s} mAVE devkit {m['devkit']:.4f}  smoothed {m['smoothed']:.4f}  (check vs official)")

    boot = []
    for b in range(B):
        sc = RNG.choice(scenes, len(scenes), replace=True)
        w = pd.Series(sc).value_counts()
        boot.append({(n, k): v for n, t in tabs.items() for k, v in mave(t, npos_by, w).items()})
        if b % 100 == 0:
            print("boot", b, flush=True)
    bd = pd.DataFrame(boot)
    bd.to_parquet(out / "boot.parquet")

    def ci(x):
        return f"[{np.percentile(x, 2.5):.4f}, {np.percentile(x, 97.5):.4f}]"
    lines.append(f"\nScene bootstrap, B={B}, {len(scenes)} val scenes: 95% CI")
    for n in tabs:
        for k in LABELS:
            x = bd[(n, k)]
            lines.append(f"{n:14s} {k:9s} mAVE {point[n][k]:.4f}  CI {ci(x)}  half-width {(np.percentile(x, 97.5) - np.percentile(x, 2.5)) / 2:.4f}")
        d = bd[(n, "smoothed")] - bd[(n, "devkit")]
        lines.append(f"{n:14s} smoothed-devkit {point[n]['smoothed'] - point[n]['devkit']:+.4f}  CI {ci(d)}")
    names = list(tabs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            for k in LABELS:
                d = bd[(names[i], k)] - bd[(names[j], k)]
                lines.append(f"{names[i]} - {names[j]} ({k}): {point[names[i]][k] - point[names[j]][k]:+.4f}  CI {ci(d)}")
    txt = "\n".join(lines)
    (out / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
