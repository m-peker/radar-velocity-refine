"""Causal (online) temporal filter on top of the radar-refined detections. Training-free.

Per scene, frames in time order:
  - greedy association of detections to tracks (same class, predicted-position gate, by score),
  - constant-velocity Kalman filter, state [x, y, vx, vy] (global frame),
    measurement = detected centre (sigma_pos) + radar-refined velocity (its MAP posterior covariance,
    or sigma_p^2 I for boxes without radar returns).
The output velocity of each box is the filtered (not smoothed) state, so only past frames are used.

Usage: python -m tools.radar_temporal_filter refined.json out.json --sigma_pos 0.3 [--accel 2.0]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_refine import config as C  # noqa: E402

NO_VEL = {"barrier", "traffic_cone"}
GATE = {"pedestrian": 1.5, "bicycle": 2.0, "motorcycle": 2.5}  # m, default 3.0 for vehicles
ACC_VRU = 1.0  # m/s^2 process noise for pedestrians / bicycles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--sigma_pos", type=float, default=0.3, help="detector centre noise (m), a priori per modality")
    ap.add_argument("--accel", type=float, default=2.0, help="vehicle process noise (m/s^2)")
    ap.add_argument("--min_score", type=float, default=0.1)
    ap.add_argument("--max_age", type=int, default=2)
    ap.add_argument("--dataset", default="nusc", choices=["nusc", "ts"])
    ap.add_argument("--vel_cov", default="post_n", choices=["post", "post_n", "iso", "prior"],
                    help="velocity measurement covariance of radar-refined boxes: MAP posterior A^-1, one "
                         "isotropic variance (median of trace(A^-1)/2 over all refined boxes), the prior sigma_p^2 I, or "
                         "post_n = A^-1 x n_returns (default; returns of one object treated as one correlated measurement)")
    ap.add_argument("--inflate", type=float, default=1.0,
                    help="covariance inflation factor for boxes refined from <= 2 returns (1 = off)")
    a = ap.parse_args()

    if a.dataset == "ts":  # MAN TruckScenes: same scene / sample API
        import os
        from truckscenes import TruckScenes
        nusc = TruckScenes(os.environ.get("TS_VERSION", "v1.2-trainval"),
                           os.environ.get("TS_ROOT", "data/man-truckscenes"), verbose=False)
    else:
        nusc = NuScenes(version=C.NUSC_VERSION, dataroot=C.NUSC_ROOT, verbose=False)
    sub = json.loads(Path(a.inp).read_text())
    side = pickle.loads(Path(a.inp).with_suffix(".cov.pkl").read_bytes())
    cov, sig_p = side["cov"], side["sig_p"]
    nret = side.get("nret", {})
    if a.vel_cov == "iso" and cov:
        v_iso = float(np.median([np.trace(c) / 2 for c in cov.values()]))
        cov = {k: np.eye(2) * v_iso for k in cov}
    elif a.vel_cov == "prior":
        cov = {}
    elif a.vel_cov == "post_n":
        assert nret or not cov, "post_n needs per-box return counts (nret) in the .cov.pkl; re-run the radar step"
        cov = {k: c * max(nret.get(k, 1), 1) for k, c in cov.items()}
    if a.inflate != 1.0:
        cov = {k: c * (a.inflate if nret.get(k, 99) <= 2 else 1.0) for k, c in cov.items()}
    res = sub["results"]
    n_upd, n_tracks, n_frames = 0, 0, 0
    import time
    t0 = time.perf_counter()

    for scene in nusc.scene:
        if scene["first_sample_token"] not in res:
            continue
        st, frames = scene["first_sample_token"], []
        while st:
            s = nusc.get("sample", st)
            frames.append((st, s["timestamp"] / 1e6))
            st = s["next"]
        tracks = []  # dict(x, P, cls, age)
        t_prev = None
        for st, t in frames:
            n_frames += 1
            boxes = res.get(st, [])
            dt = 0.5 if t_prev is None else t - t_prev
            t_prev = t
            F = np.eye(4)
            F[0, 2] = F[1, 3] = dt
            for tr in tracks:
                q = (ACC_VRU if tr["cls"] in ("pedestrian", "bicycle") else a.accel) ** 2
                G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
                tr["x"] = F @ tr["x"]
                tr["P"] = F @ tr["P"] @ F.T + q * G @ G.T
                tr["used"] = False
            TX = np.array([tr["x"][:2] for tr in tracks]).reshape(-1, 2)
            TC = np.array([tr["cls"] for tr in tracks])
            used = np.zeros(len(tracks), bool)
            order = sorted((i for i, b in enumerate(boxes)
                            if b["detection_name"] not in NO_VEL and b["detection_score"] >= a.min_score),
                           key=lambda i: -boxes[i]["detection_score"])
            for i in order:
                b = boxes[i]
                cls = b["detection_name"]
                z = np.array([*b["translation"][:2], *b["velocity"][:2]], float)
                Rv = cov.get((st, i), np.eye(2) * sig_p.get(cls, 1.0) ** 2)
                R = np.zeros((4, 4))
                R[:2, :2] = np.eye(2) * a.sigma_pos ** 2
                R[2:, 2:] = Rv
                best = None
                if len(TX):
                    d = np.hypot(*(TX - z[:2]).T)
                    d[used | (TC != cls)] = np.inf
                    j = int(np.argmin(d))
                    if d[j] < GATE.get(cls, 3.0):
                        best = tracks[j]
                        used[j] = True
                if best is None:
                    tracks.append(dict(x=z.copy(), P=R.copy(), cls=cls, age=0, used=True))
                    n_tracks += 1
                    continue
                S = best["P"] + R
                K = best["P"] @ np.linalg.inv(S)
                best["x"] = best["x"] + K @ (z - best["x"])
                best["P"] = (np.eye(4) - K) @ best["P"]
                best["used"], best["age"] = True, 0
                b["velocity"] = [float(best["x"][2]), float(best["x"][3])]
                n_upd += 1
            for tr in tracks:
                if not tr["used"]:
                    tr["age"] += 1
            tracks = [tr for tr in tracks if tr["age"] <= a.max_age]
    dt_ms = 1000 * (time.perf_counter() - t0) / max(n_frames, 1)
    print(f"filtered velocities of {n_upd} boxes, {n_tracks} tracks; {dt_ms:.2f} ms / frame")
    Path(a.out).write_text(json.dumps(sub))


if __name__ == "__main__":
    main()
