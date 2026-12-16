"""Ablation of the radar step (no temporal filter) on nuScenes val, official AVE recomputed on fixed TP matching.

Rows (same boxes, same returns, same official matching; only the velocity update differs):
  radial_replace   v = v_p + u_bar * median(r): replace the radial component along the mean line of sight, no prior
  least_squares    MAP with a vague prior (sigma_p = 100 m/s): radar-only LS, tangential kept by the tiny prior
  fixed_0.5/1/2    MAP with one fixed prior width for every class (no estimation)
  lf_full          MAP, label-free sigma_p from all val frames (transductive; the setting of the main results)
  lf_crossfit      MAP, label-free sigma_p estimated on the other half of the val scenes (2-fold, by scene)
  lf_online        MAP, label-free sigma_p from past frames only (val frames streamed in time order; default 1 m/s
                   until 50 boxes of the class have been seen): fully causal
  lf_huber         lf_full prior, Huber IRLS weights instead of the median inlier gate
  oracle           MAP with sigma_p from the labels (robust spread of the TP velocity error): reference only
Labels are used only for evaluation and for the oracle row.

Usage: NUSC_ROOT=... NUSC_VERSION=v1.0-trainval python -m tools.ablation_radar out_dir name=det.json [...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from nuscenes.eval.common.config import config_factory
from nuscenes.nuscenes import NuScenes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_refine import config as C  # noqa: E402
import tools.radar_velocity_refine as R  # noqa: E402
from tools.sensitivity import key, match, mave_of  # noqa: E402

SR, GATE, MIN_N, MIN_BOX, FLOOR, DEFAULT_SP = 0.15, 1.0, 3, 50, 0.05, 1.0


def sp_from(stats, cls):
    """stats: list of (mean residual, n) for one class -> label-free sigma_p (Eq. 4) or None if < MIN_BOX boxes."""
    if len(stats) < MIN_BOX:
        return None
    mr, n = np.array([s[0] for s in stats]), np.array([s[1] for s in stats])
    return float(np.sqrt(max(R.rscale(mr) ** 2 - np.median(sigma_r(cls) ** 2 / n), FLOOR ** 2)))


def sigma_r(cls):
    return R.SIGMA_R_CLS.get(cls, SR)


def gated(it):
    r = it["r_all"]
    k = np.abs(r - np.median(r)) < GATE
    return it["U_all"][k], r[k]


def map_dv(U, r, sr, sp, w=None):
    w = np.ones(len(r)) if w is None else w
    A = (U * w[:, None]).T @ U / sr ** 2 + np.eye(2) / sp ** 2
    return np.linalg.solve(A, (U * w[:, None]).T @ r / sr ** 2)


def huber_dv(U, r, sr, sp, k=1.345, iters=5):
    dv = map_dv(U, r, sr, sp)
    for _ in range(iters):
        e = np.abs(r - U @ dv) / sr
        w = np.minimum(1.0, k / np.maximum(e, 1e-9))
        dv = map_dv(U, r, sr, sp, w)
    return dv


def class_stats(items, results, sel=None):
    """Per class (mean residual, n) of confident boxes with >= MIN_N gated returns."""
    st = {}
    for it in items:
        if sel is not None and not sel(it):
            continue
        b = results[it["st"]][it["bi"]]
        if len(it["rg"]) >= MIN_N and b["detection_score"] >= 0.3:
            st.setdefault(it["cls"], []).append((it["rg"].mean(), len(it["rg"])))
    return st


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    runs = dict(a.split("=", 1) for a in sys.argv[2:])
    nusc = NuScenes(version=C.NUSC_VERSION, dataroot=C.NUSC_ROOT, verbose=False)
    cfg = config_factory("detection_cvpr_2019")
    scene_of = {s["token"]: s["scene_token"] for s in nusc.sample}
    ts_of = {s["token"]: s["timestamp"] for s in nusc.sample}
    scenes = sorted({s["token"] for s in nusc.scene})
    fold = {sc: i % 2 for i, sc in enumerate(scenes)}  # deterministic 2-fold split by scene token order

    all_rows, sp_rows = [], []
    for name, path in runs.items():
        t0 = time.time()
        tab, npos = match(nusc, cfg, path)
        results = json.loads(Path(path).read_text())["results"]
        R.GATE = 1e9
        items = R.collect(nusc, results, list(results))
        for it in items:
            it["U_all"], it["r_all"] = it["U"], it["r"]
            it["Ug"], it["rg"] = gated(it)
            it["fold"] = fold[scene_of[it["st"]]]
        # oracle sigma_p from labels: robust per-axis spread of the TP velocity error (score >= 0.3)
        tp = tab[tab.tp & (tab.conf >= 0.3)]
        sp_oracle = {c: float(np.sqrt(np.mean([R.rscale(g.pvx - g.gvx) ** 2, R.rscale(g.pvy - g.gvy) ** 2])))
                     for c, g in tp.groupby("cls") if len(g) >= MIN_BOX}

        st_full = class_stats(items, results)
        sp_full = {c: sp_from(s, c) or DEFAULT_SP for c, s in st_full.items()}
        sp_fold = {f: {c: sp_from(s, c) or DEFAULT_SP
                       for c, s in class_stats(items, results, lambda it, f=f: it["fold"] == f).items()} for f in (0, 1)}

        def key_of(it):
            b = results[it["st"]][it["bi"]]
            return key(it["st"], b["translation"], b["detection_score"])

        def apply(fn):
            newv = {}
            for it in items:
                dv = fn(it)
                if dv is None:
                    continue
                b = results[it["st"]][it["bi"]]
                g = it["R"].T @ dv
                newv[key_of(it)] = (b["velocity"][0] + g[0], b["velocity"][1] + g[1])
            return newv

        def mapf(spfun, huber=False):
            def f(it):
                U, r = (it["U_all"], it["r_all"]) if huber else (it["Ug"], it["rg"])
                if not len(r):
                    return None
                sp = spfun(it)
                return (huber_dv if huber else map_dv)(U, r, sigma_r(it["cls"]), sp)
            return f

        def radial(it):
            U, r = it["Ug"], it["rg"]
            if not len(r):
                return None
            ub = U.mean(0)
            nb = np.linalg.norm(ub)
            if nb < 1e-6:
                return None
            ub /= nb
            return ub * np.median(r)

        # online (causal) sigma_p: stream frames in time order, estimate from strictly earlier frames
        by_frame = {}
        for it in items:
            by_frame.setdefault(it["st"], []).append(it)
        hist, sp_on, n_default = {}, {}, 0
        for st in sorted(by_frame, key=ts_of.get):
            cur = {}
            for it in by_frame[st]:
                c = it["cls"]
                if c not in cur:
                    cur[c] = sp_from(hist.get(c, []), c) if len(hist.get(c, [])) >= MIN_BOX else None
                sp = cur[c] if cur[c] is not None else DEFAULT_SP
                n_default += cur[c] is None
                it["sp_online"] = sp
            for it in by_frame[st]:
                b = results[it["st"]][it["bi"]]
                if len(it["rg"]) >= MIN_N and b["detection_score"] >= 0.3:
                    hist.setdefault(it["cls"], []).append((it["rg"].mean(), len(it["rg"])))
        variants = {
            "baseline": lambda it: None,
            "radial_replace": radial,
            "least_squares": mapf(lambda it: 100.0),
            "fixed_0.5": mapf(lambda it: 0.5),
            "fixed_1": mapf(lambda it: 1.0),
            "fixed_2": mapf(lambda it: 2.0),
            "lf_full": mapf(lambda it: sp_full.get(it["cls"], DEFAULT_SP)),
            "lf_crossfit": mapf(lambda it: sp_fold[1 - it["fold"]].get(it["cls"], DEFAULT_SP)),
            "lf_online": mapf(lambda it: it["sp_online"]),
            "lf_huber": mapf(lambda it: sp_full.get(it["cls"], DEFAULT_SP), huber=True),
            "oracle": mapf(lambda it: sp_oracle.get(it["cls"], DEFAULT_SP)),
        }
        for vn, fn in variants.items():
            m = mave_of(tab, npos, apply(fn))
            all_rows.append(dict(detector=name, variant=vn, mave=m))
            print(name, vn, round(m, 4), flush=True)
        n_items = sum(len(it["rg"]) > 0 for it in items)
        for c in sorted(set(st_full) | set(sp_oracle)):
            sp_rows.append(dict(detector=name, cls=c, n_boxes=len(st_full.get(c, [])),
                                fallback=len(st_full.get(c, [])) < MIN_BOX, sp_full=sp_full.get(c),
                                sp_fold0=sp_fold[0].get(c), sp_fold1=sp_fold[1].get(c), sp_oracle=sp_oracle.get(c)))
        print(f"{name}: {n_items} boxes with returns; online default-prior share "
              f"{n_default / max(1, len(items)):.3f}; {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(all_rows).to_csv(out / "ablation_radar.csv", index=False)
        pd.DataFrame(sp_rows).to_csv(out / "sigma_p.csv", index=False)


if __name__ == "__main__":
    main()
