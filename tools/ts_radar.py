"""MAN TruckScenes radar returns in the ego frame of a reference sample_data, with ego-motion-compensated radial velocity.

TruckScenes radar PCDs store x y z vrel_x vrel_y vrel_z rcs in the sensor frame. vrel is the radial velocity
vector along the line of sight and is NOT ego-motion compensated (static returns read about -ego speed).
We compensate with the ego motion (vx, vy, yaw rate in the ego frame) obtained by central differences of the ego
poses of the neighbouring radar sweeps (the ego_motion_chassis table reads vx = 0 in some moving frames):
  v_sensor = (vx - w * y_s, vy + w * x_s)            # rigid-body velocity of the radar mount
Pose differencing leaves a few percent of scale error per sensor (static returns at 25 m/s keep 0.3-1 m/s), so the
sensor velocity is then re-estimated from the radar itself on the static returns (Kellner et al. 2013): a robust
least-squares fit of r_i = -u_i . v_sensor, started from the pose value. Finally
  vr = (u3 . vrel + u3 . v_sensor) / cos(elevation)  # radial ground velocity, as nuScenes vx_comp/vy_comp
"""
import numpy as np
import pandas as pd
from pyquaternion import Quaternion
from truckscenes.utils.data_classes import RadarPointCloud

RADARS = ["RADAR_LEFT_FRONT", "RADAR_LEFT_SIDE", "RADAR_LEFT_BACK",
          "RADAR_RIGHT_FRONT", "RADAR_RIGHT_SIDE", "RADAR_RIGHT_BACK"]
REF_CHANNEL = "LIDAR_TOP_FRONT"


def _T(rec):
    T = np.eye(4)
    T[:3, :3] = Quaternion(rec["rotation"]).rotation_matrix
    T[:3, 3] = rec["translation"]
    return T


def ego_motion(ts, sd):
    """(vx, vy, yaw_rate) of the ego in its own frame at sample_data sd, from neighbouring ego poses."""
    a = ts.get("sample_data", sd["prev"]) if sd["prev"] else sd
    b = ts.get("sample_data", sd["next"]) if sd["next"] else sd
    if a is b:
        return 0.0, 0.0, 0.0
    pa, pb = ts.get("ego_pose", a["ego_pose_token"]), ts.get("ego_pose", b["ego_pose_token"])
    dt = (b["timestamp"] - a["timestamp"]) / 1e6
    q = Quaternion(ts.get("ego_pose", sd["ego_pose_token"])["rotation"])
    v = q.inverse.rotate(np.array(pb["translation"]) - np.array(pa["translation"])) / dt
    yaw = lambda p: Quaternion(p["rotation"]).yaw_pitch_roll[0]
    w = ((yaw(pb) - yaw(pa) + np.pi) % (2 * np.pi) - np.pi) / dt
    return v[0], v[1], w


def static_fit(U, rm, v0, gate=(1.0, 0.5, 0.3), min_n=15):
    """Robust LS of the sensor ground velocity from static returns: rm_i = -U_i . v. Returns v0 if too few inliers."""
    v = np.asarray(v0, float)
    for g in gate:
        m = np.abs(rm + U @ v) < g
        if m.sum() < min_n:
            return np.asarray(v0, float)
        v = np.linalg.lstsq(-U[m], rm[m], rcond=None)[0]
    return v


def radar_points(ts, sample, ref):
    ref_sd = ts.get("sample_data", ref)
    g2ref = np.linalg.inv(_T(ts.get("ego_pose", ref_sd["ego_pose_token"])))
    out = []
    for ch in RADARS:
        tok = sample["data"].get(ch)
        if not tok:
            continue
        sd = ts.get("sample_data", tok)
        p = RadarPointCloud.from_file(ts.get_sample_data_path(tok)).points
        if not p.shape[1]:
            continue
        cs = ts.get("calibrated_sensor", sd["calibrated_sensor_token"])
        S = _T(cs)                                       # sensor -> ego(t_s)
        xyz_e = p[:3].T @ S[:3, :3].T + S[:3, 3]         # ego(t_s)
        vrel_e = p[3:6].T @ S[:3, :3].T
        vx, vy, w = ego_motion(ts, sd)
        xs, ys = S[0, 3], S[1, 3]
        v_s = np.array([vx - w * ys, vy + w * xs])
        d3 = xyz_e - S[:3, 3]                            # line of sight from the radar, ego(t_s)
        u3 = d3 / np.maximum(np.linalg.norm(d3, axis=1, keepdims=True), 1e-6)
        rm = (u3 * vrel_e).sum(1)                        # signed measured radial velocity (relative)
        v_s = static_fit(u3[:, :2], rm, v_s)
        ce = np.clip(np.linalg.norm(u3[:, :2], axis=1), 0.9, 1.0)
        vr = (rm + u3[:, :2] @ v_s) / ce
        u_e = u3[:, :2] / np.linalg.norm(u3[:, :2], axis=1, keepdims=True)
        # ego(t_s) -> global -> ego(t_ref)
        M = g2ref @ _T(ts.get("ego_pose", sd["ego_pose_token"]))
        xyz = xyz_e @ M[:3, :3].T + M[:3, 3]
        u = u_e @ M[:2, :2].T
        out.append(pd.DataFrame(dict(px=xyz[:, 0], py=xyz[:, 1], ux=u[:, 0], uy=u[:, 1], vr=vr)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
