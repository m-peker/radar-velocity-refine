"""Training-free radar Doppler refinement of any 3D detector's velocity (post-hoc, on a nuScenes result JSON).

For every predicted box, radar returns inside the (enlarged) BEV box measure the radial ground velocity
  vr_i = u_i . v + noise(sigma_r).
With the detector's velocity v_p as a Gaussian prior (isotropic, sigma_p), the MAP update is
  (sum u_i u_i^T / sigma_r^2 + I / sigma_p^2) dv = sum u_i (vr_i - u_i . v_p) / sigma_r^2,  v = v_p + dv.
Only the radial direction(s) seen by the radar get corrected; the rest keeps the detector's estimate.

No training and no labels: sigma_p is estimated per detector and class from the radar residuals themselves
(robust spread of the per-box mean residual minus the radar noise share); sigma_r is a fixed sensor value.

Usage: NUSC_ROOT=/path/to/nuscenes NUSC_VERSION=v1.0-trainval \
       python -m tools.radar_velocity_refine in.json out.json [--limit N]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_refine import config as C  # noqa: E402
from radar_refine.nusc_radar import radar_points  # noqa: E402

SIGMA_R = 0.15   # m/s, radar Doppler + association noise (sensor-level value, not tuned on labels)
# Articulated road users: limbs / pedals add micro-Doppler of order +-0.5 m/s around the body velocity
# (set a priori from the micro-Doppler literature, not tuned on nuScenes)
SIGMA_R_CLS = {"pedestrian": 0.5, "bicycle": 0.5}
MARGIN = 0.3     # m, BEV box enlargement
GATE = 1.0       # m/s, inlier gate around the per-box median residual
NO_VEL = {"barrier", "traffic_cone"}
NSWEEPS = 1      # radar sweeps per radar (1 = keyframe only; >1 adds the preceding sweeps, causal)
DATASET = "nusc"  # "nusc" or "ts" (MAN TruckScenes, see tools/ts_radar.py)
# Static-clutter rejection (TruckScenes ablation only, off by default): returns that read as static are dropped when
# the prior predicts a clear radial speed. It trusts the prior, and hurts when the prior is poor. None disables it.
STATIC_REJECT = None  # (|vr| below which a return is static, |u.v_p| above which the prior says "moving")
# Prior-consistency gate (TruckScenes only): returns whose residual to the prior exceeds PRIOR_GATE m/s are dropped.
# Removes gross Doppler outliers (e.g. sign-flipped / folded returns of fast oncoming traffic). None = off (nuScenes).
PRIOR_GATE = None
# Direction test (TruckScenes only, TS_SIGN_TEST=1): choose between v_p and -v_p by radar consistency.
SIGN_TEST = False


def radar_points_multi(nusc, sample, ref, nsweeps):
    """Keyframe sweep + the (nsweeps - 1) preceding sweeps of each radar, all in the ego frame at `ref`.
    Ego motion between sweeps is compensated by the transform; object motion is handled at association (dt column)."""
    import pandas as pd
    from nuscenes.utils.data_classes import RadarPointCloud
    from radar_refine.nusc_radar import apply_T, sensor_to_ref_ego
    out = []
    for ch in C.RADARS:
        tok = sample["data"][ch]
        for _ in range(nsweeps):
            if not tok:
                break
            sd = nusc.get("sample_data", tok)
            p = RadarPointCloud.from_file(nusc.get_sample_data_path(tok)).points
            if p.shape[1]:
                T = sensor_to_ref_ego(nusc, tok, ref)
                xyz = apply_T(T, p[:3].T)
                v = np.stack([p[8], p[9], np.zeros_like(p[8])], 1) @ T[:3, :3].T
                u = xyz[:, :2] - T[:2, 3]
                u /= np.linalg.norm(u, axis=1, keepdims=True)
                vr = np.sign((v[:, :2] * u).sum(1)) * np.linalg.norm(v[:, :2], axis=1)
                dt = (sd["timestamp"] - nusc.get("sample_data", ref)["timestamp"]) / 1e6
                out.append(pd.DataFrame(dict(px=xyz[:, 0], py=xyz[:, 1], ux=u[:, 0], uy=u[:, 1], vr=vr, dt=dt)))
            tok = sd["prev"]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def rscale(x):
    x = np.asarray(x)
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def collect(nusc, results, samples):
    """Per box: radar inliers (u, residual) in the ego frame, plus what is needed to write back."""
    out = []
    for st in tqdm(samples, mininterval=10):
        boxes = results.get(st, [])
        if not boxes:
            continue
        sample = nusc.get("sample", st)
        if DATASET == "ts":
            from tools import ts_radar
            ref = sample["data"][ts_radar.REF_CHANNEL]
            P = ts_radar.radar_points(nusc, sample, ref)
        else:
            ref = sample["data"]["LIDAR_TOP"]
            P = radar_points(nusc, sample, ref) if NSWEEPS == 1 else radar_points_multi(nusc, sample, ref, NSWEEPS)
        if P is None or P.empty:
            continue
        pose = nusc.get("ego_pose", nusc.get("sample_data", ref)["ego_pose_token"])
        q_inv, t = Quaternion(pose["rotation"]).inverse, np.array(pose["translation"])
        R = q_inv.rotation_matrix[:2, :2]
        px, py = P.px.to_numpy(), P.py.to_numpy()
        ux, uy, vr = P.ux.to_numpy(), P.uy.to_numpy(), P.vr.to_numpy()
        pdt = P.dt.to_numpy() if NSWEEPS > 1 else np.zeros(len(P))  # keyframe mode unchanged
        for bi, b in enumerate(boxes):
            if b["detection_name"] in NO_VEL:
                continue
            c = q_inv.rotate(np.array(b["translation"]) - t)[:2]
            yaw = (q_inv * Quaternion(b["rotation"])).yaw_pitch_roll[0]
            w, l = b["size"][0], b["size"][1]
            vp = R @ np.array(b["velocity"][:2], float)
            # box centre at each return's timestamp (constant velocity with the detector's estimate)
            dx, dy = px - (c[0] + vp[0] * pdt), py - (c[1] + vp[1] * pdt)
            cs, sn = np.cos(-yaw), np.sin(-yaw)
            lx, ly = dx * cs - dy * sn, dx * sn + dy * cs
            m = (np.abs(lx) <= l / 2 + MARGIN) & (np.abs(ly) <= w / 2 + MARGIN)
            if not m.any():
                continue
            U = np.stack([ux[m], uy[m]], 1)
            flip = False
            if SIGN_TEST and PRIOR_GATE is not None and len(U) >= 2:
                # single-frame detectors cannot tell the direction of travel: keep the sign of the prior that
                # explains more returns within PRIOR_GATE (ties keep the detector's sign)
                n_pos = (np.abs(vr[m] - U @ vp) < PRIOR_GATE).sum()
                n_neg = (np.abs(vr[m] + U @ vp) < PRIOR_GATE).sum()
                flip = n_neg > n_pos
                if flip:
                    vp = -vp
            r = vr[m] - U @ vp
            if STATIC_REJECT is not None or PRIOR_GATE is not None:
                ok = np.ones(len(r), bool)
                if STATIC_REJECT is not None:
                    ok &= ~((np.abs(vr[m]) < STATIC_REJECT[0]) & (np.abs(U @ vp) > STATIC_REJECT[1]))
                if PRIOR_GATE is not None:
                    ok &= np.abs(r) < PRIOR_GATE
                U, r = U[ok], r[ok]
                if not len(r):
                    continue
            keep = np.abs(r - np.median(r)) < GATE
            out.append(dict(st=st, bi=bi, cls=b["detection_name"], U=U[keep], r=r[keep], vp=vp, R=R, flip=flip))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min_score", type=float, default=0.0)
    ap.add_argument("--nsweeps", type=int, default=1, help="radar sweeps per radar (causal accumulation)")
    ap.add_argument("--dataset", default="nusc", choices=["nusc", "ts"])
    a = ap.parse_args()
    global NSWEEPS, DATASET
    NSWEEPS, DATASET = a.nsweeps, a.dataset
    if DATASET == "ts":  # TS_ROOT / TS_VERSION env vars
        import os
        from truckscenes import TruckScenes
        NO_VEL.add("traffic_sign")
        global STATIC_REJECT, PRIOR_GATE, SIGN_TEST
        # Default: prior-consistency gate only. Chosen on a noisy-GT test on 8 TRAIN scenes (prior N(0,1)):
        # mean error 1.25 -> 0.98 with the prior gate, 3.42 without any gate, 1.02 with both gates.
        STATIC_REJECT, PRIOR_GATE = None, 5.0
        if os.environ.get("TS_STATIC_REJECT", "0") == "1":  # ablation switches
            STATIC_REJECT = (0.5, 1.5)
        if os.environ.get("TS_PRIOR_GATE", "1") == "0":
            PRIOR_GATE = None
        SIGN_TEST = os.environ.get("TS_SIGN_TEST", "0") == "1"
        nusc = TruckScenes(os.environ.get("TS_VERSION", "v1.2-trainval"),
                           os.environ.get("TS_ROOT", "data/man-truckscenes"), verbose=False)
    else:
        nusc = NuScenes(version=C.NUSC_VERSION, dataroot=C.NUSC_ROOT, verbose=False)
    sub = json.loads(Path(a.inp).read_text())
    results = sub["results"]
    samples = list(results)[: a.limit] if a.limit else list(results)
    for st in samples:  # only refine boxes above min_score (all boxes stay in the file)
        results[st] = [b for b in results[st]]
    items = [it for it in collect(nusc, results, samples)
             if results[it["st"]][it["bi"]]["detection_score"] >= a.min_score]

    # label-free prior width per class: spread of per-box mean radial residual, minus radar noise share
    sig_p = {}
    for cls in sorted({it["cls"] for it in items}):
        rb = [(it["r"].mean(), len(it["r"])) for it in items if it["cls"] == cls and len(it["r"]) >= 3
              and results[it["st"]][it["bi"]]["detection_score"] >= 0.3]
        if len(rb) < 50:
            sig_p[cls] = 1.0
            continue
        mr = np.array([x for x, _ in rb])
        n = np.array([k for _, k in rb])
        s2 = rscale(mr) ** 2 - np.median(SIGMA_R_CLS.get(cls, SIGMA_R) ** 2 / n)
        sig_p[cls] = float(np.sqrt(max(s2, 0.05 ** 2)))
    print("label-free prior sigma_p (m/s):", {k: round(v, 3) for k, v in sig_p.items()})

    import time
    t0 = time.perf_counter()
    n_ref, shifts, cov, nret = 0, [], {}, {}
    for it in items:
        if len(it["r"]) == 0:
            continue
        U, r = it["U"], it["r"]
        sr = SIGMA_R_CLS.get(it["cls"], SIGMA_R)
        A = U.T @ U / sr ** 2 + np.eye(2) / sig_p[it["cls"]] ** 2
        dv = np.linalg.solve(A, U.T @ r / sr ** 2)
        b = results[it["st"]][it["bi"]]
        dv_g = it["R"].T @ dv  # ego -> global (rotation only)
        v0 = -np.array(b["velocity"][:2], float) if it.get("flip") else np.array(b["velocity"][:2], float)
        b["velocity"] = [float(v0[0] + dv_g[0]), float(v0[1] + dv_g[1])]
        Ainv = np.linalg.inv(A)  # posterior velocity covariance (ego frame) -> global
        cov[(it["st"], it["bi"])] = it["R"].T @ Ainv @ it["R"]
        nret[(it["st"], it["bi"])] = len(r)
        n_ref += 1
        shifts.append(np.linalg.norm(dv))
    print(f"MAP update: {1000 * (time.perf_counter() - t0) / len(samples):.2f} ms / frame")
    print(f"refined {n_ref} boxes; median |dv| {np.median(shifts):.3f} m/s, p90 {np.percentile(shifts, 90):.3f}")
    sub["meta"]["use_radar"] = True
    Path(a.out).write_text(json.dumps(sub))
    import pickle  # side info for the temporal filter: per-box velocity covariance + class prior widths
    Path(a.out).with_suffix(".cov.pkl").write_bytes(pickle.dumps(dict(cov=cov, sig_p=sig_p, nret=nret)))


if __name__ == "__main__":
    main()
