"""nuScenes coordinate transforms and ego-motion-compensated radar returns.

All outputs live in the reference ego frame: ego pose at the LIDAR_TOP timestamp of the
keyframe (x forward, y left, z up).
"""
import os

import numpy as np
import pandas as pd
from nuscenes.utils.data_classes import RadarPointCloud
from pyquaternion import Quaternion

from . import config as C


def make_T(translation, rotation) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Quaternion(rotation).rotation_matrix
    T[:3, 3] = translation
    return T


def apply_T(T: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    return xyz @ T[:3, :3].T + T[:3, 3]


def sensor_to_ego(nusc, sd_token) -> np.ndarray:
    sd = nusc.get("sample_data", sd_token)
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    return make_T(cs["translation"], cs["rotation"])


def ego_to_global(nusc, sd_token) -> np.ndarray:
    sd = nusc.get("sample_data", sd_token)
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    return make_T(pose["translation"], pose["rotation"])


def sensor_to_ref_ego(nusc, sd_token, ref_sd_token) -> np.ndarray:
    """Sensor frame -> ego frame at the reference timestamp (through the global frame,
    which compensates the ego motion between the two timestamps)."""
    return (np.linalg.inv(ego_to_global(nusc, ref_sd_token))
            @ ego_to_global(nusc, sd_token)
            @ sensor_to_ego(nusc, sd_token))


def radar_points(nusc, sample, ref):
    """Radar returns of one keyframe in the reference ego frame.

    vr is the ego-motion-compensated (ground-relative) radial Doppler speed, u the unit
    line of sight from the sensor. Returns None if a radar file is missing.
    """
    out = []
    for ch in C.RADARS:
        tok = sample["data"][ch]
        path = nusc.get_sample_data_path(tok)
        if not os.path.exists(path):
            return None
        p = RadarPointCloud.from_file(path).points
        if p.shape[1] == 0:
            continue
        T = sensor_to_ref_ego(nusc, tok, ref)
        xyz = apply_T(T, p[:3].T)
        v = np.stack([p[8], p[9], np.zeros_like(p[8])], 1) @ T[:3, :3].T
        u = xyz[:, :2] - T[:2, 3]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        vr = np.sign((v[:, :2] * u).sum(1)) * np.linalg.norm(v[:, :2], axis=1)
        dt = (nusc.get("sample_data", tok)["timestamp"] - nusc.get("sample_data", ref)["timestamp"]) / 1e6
        out.append(pd.DataFrame(dict(px=xyz[:, 0], py=xyz[:, 1], ux=u[:, 0], uy=u[:, 1], vr=vr,
                                     dyn=p[3].astype(int), rcs=p[5], radar=ch, dt=dt)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
