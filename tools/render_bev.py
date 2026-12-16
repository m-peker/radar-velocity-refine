"""Side-by-side bird's-eye view of one nuScenes keyframe: detector velocities vs radar-refined velocities.

Left: the detector's own velocity (orange). Right: after radar refinement (blue). Both panels show the drivable
area, the radar returns with their ego-compensated radial Doppler (teal ticks, 0.5 s), ground-truth boxes and
ground-truth velocity (black). Arrows show the displacement over 1 s.

Usage: NUSC_ROOT=/path/to/nuscenes NUSC_VERSION=v1.0-trainval \
       python -m tools.render_bev base.json refined.json SAMPLE_TOKEN out.png [--view 36 22]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.map_mask import MapMask
from pyquaternion import Quaternion

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_refine import config as C  # noqa: E402
from radar_refine.nusc_radar import radar_points  # noqa: E402

INK, INK2, ROAD, RADAR = "#191919", "#8a8f98", "#eef0f3", "#00a383"
DET, REF = "#f47230", "#257de0"
VEL = {"car", "truck", "bus", "trailer", "construction_vehicle", "pedestrian", "motorcycle", "bicycle"}
ARROW_T = 1.0  # s


def corners(c, w, l, yaw):
    d = np.array([[l, w], [l, -w], [-l, -w], [-l, w]]) / 2
    cs, sn = np.cos(yaw), np.sin(yaw)
    return c + d @ np.array([[cs, sn], [-sn, cs]])


def to_ego(q_inv, t, xyz):
    return q_inv.rotate(np.asarray(xyz, float) - t)


def drivable(nusc, sample, pose, X, Y):
    """Drivable-area raster of the scene's map, resampled on an ego-frame grid (0.1 m map resolution)."""
    log = nusc.get("log", nusc.get("scene", sample["scene_token"])["log_token"])
    mp = next(m for m in nusc.map if log["token"] in m["log_tokens"])
    mask = MapMask(str(Path(nusc.dataroot) / mp["filename"]), resolution=0.1)
    R = Quaternion(pose["rotation"]).rotation_matrix
    g = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1) @ R.T + np.array(pose["translation"])
    return mask.is_on_mask(g[:, 0], g[:, 1]).reshape(X.shape)


def mean_error(boxes, gts, thr=2.0):
    """Mean |v_pred - v_gt| over boxes whose centre is within thr m of a GT centre (nearest GT)."""
    if not gts:
        return float("nan")
    G = np.array([g[0] for g in gts])
    e = []
    for c, *_, v in boxes:
        d = np.linalg.norm(G - c, axis=1)
        if d.min() < thr:
            e.append(np.linalg.norm(v - gts[int(d.argmin())][4]))
    return float(np.mean(e)) if e else float("nan")


def draw(ax, boxes, color, gts, P, road, ext, title):
    ax.imshow(np.where(road, 1.0, np.nan), extent=ext, origin="lower", cmap=plt.matplotlib.colors.ListedColormap([ROAD]),
              interpolation="bilinear", zorder=0)
    for vx, vy, ux, uy, vr in P:  # radar: return + radial Doppler tick
        ax.plot([vx, vx + ux * vr * 0.5], [vy, vy + uy * vr * 0.5], color=RADAR, lw=1.1, alpha=0.9, zorder=2)
    ax.scatter(P[:, 0], P[:, 1], s=5, color=RADAR, lw=0, zorder=3)
    for c, w, l, yaw, v in gts:
        ax.add_patch(Polygon(corners(c, w, l, yaw), closed=True, fill=False, ec=INK2, lw=0.8, zorder=4))
        if np.linalg.norm(v) > 0.3:
            ax.annotate("", c + v * ARROW_T, c, arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.55",
                                                               color=INK, lw=1.3, shrinkA=0, shrinkB=0), zorder=6)
    for c, w, l, yaw, v in boxes:
        ax.add_patch(Polygon(corners(c, w, l, yaw), closed=True, fill=True, fc=color, alpha=0.12, ec=color,
                             lw=1.0, zorder=5))
        if np.linalg.norm(v) > 0.3:
            ax.annotate("", c + v * ARROW_T, c, arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.55",
                                                               color=color, lw=1.6, shrinkA=0, shrinkB=0), zorder=7)
    ax.add_patch(FancyBboxPatch((-2.4, -0.95), 4.8, 1.9, boxstyle="round,pad=0,rounding_size=0.5", fc=INK, ec="none",
                                zorder=8))
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=6, fontweight="bold")
    err = mean_error(boxes, gts)
    ax.text(1.0, 1.012, f"mean velocity error  {err:.2f} m/s", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=11, color=color)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("refined")
    ap.add_argument("sample")
    ap.add_argument("out")
    ap.add_argument("--view", type=float, nargs=2, default=[36.0, 22.0], help="half-width x, half-height y (m)")
    ap.add_argument("--min_score", type=float, default=0.3)
    ap.add_argument("--labels", nargs=2, default=["Detector velocity", "+ radar refinement"])
    a = ap.parse_args()
    nusc = NuScenes(version=C.NUSC_VERSION, dataroot=C.NUSC_ROOT, verbose=False)
    sample = nusc.get("sample", a.sample)
    ref = sample["data"]["LIDAR_TOP"]
    pose = nusc.get("ego_pose", nusc.get("sample_data", ref)["ego_pose_token"])
    q_inv, t = Quaternion(pose["rotation"]).inverse, np.array(pose["translation"])
    hx, hy = a.view

    def ego_boxes(path):
        res = json.loads(Path(path).read_text())["results"][a.sample]
        out = []
        for b in res:
            if b["detection_score"] < a.min_score or b["detection_name"] not in VEL:
                continue
            c = to_ego(q_inv, t, b["translation"])[:2]
            if abs(c[0]) > hx + 3 or abs(c[1]) > hy + 3:
                continue
            yaw = (q_inv * Quaternion(b["rotation"])).yaw_pitch_roll[0]
            v = q_inv.rotate(np.array([*b["velocity"], 0.0]))[:2]
            out.append((c, b["size"][0], b["size"][1], yaw, v))
        return out

    gts = []
    for at in sample["anns"]:
        ann = nusc.get("sample_annotation", at)
        if not ann["category_name"].startswith(("vehicle", "human")) or ann["num_radar_pts"] + ann["num_lidar_pts"] == 0:
            continue
        box = nusc.get_box(at)
        c = to_ego(q_inv, t, box.center)[:2]
        if abs(c[0]) > hx + 3 or abs(c[1]) > hy + 3:
            continue
        vg = nusc.box_velocity(at)
        v = np.zeros(2) if np.any(np.isnan(vg)) else q_inv.rotate(vg)[:2]
        yaw = (q_inv * box.orientation).yaw_pitch_roll[0]
        gts.append((c, box.wlh[0], box.wlh[1], yaw, v))

    df = radar_points(nusc, sample, ref)
    P = df[["px", "py", "ux", "uy", "vr"]].to_numpy()
    P = P[(np.abs(P[:, 0]) < hx) & (np.abs(P[:, 1]) < hy)]
    xs, ys = np.linspace(-hx, hx, int(hx * 10)), np.linspace(-hy, hy, int(hy * 10))
    X, Y = np.meshgrid(xs, ys)
    road = drivable(nusc, sample, pose, X, Y)
    ext = (-hx, hx, -hy, hy)

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axs = plt.subplots(1, 2, figsize=(12, 12 * hy / (2 * hx) + 0.9))
    draw(axs[0], ego_boxes(a.base), DET, gts, P, road, ext, a.labels[0])
    draw(axs[1], ego_boxes(a.refined), REF, gts, P, road, ext, a.labels[1])
    h = [plt.Line2D([], [], color=INK, lw=1.6, label="ground-truth velocity"),
         plt.Line2D([], [], color=DET, lw=1.6, label="detector velocity"),
         plt.Line2D([], [], color=REF, lw=1.6, label="refined velocity"),
         plt.Line2D([], [], color=RADAR, lw=1.1, marker="o", ms=3, label="radar return + Doppler")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=10, handlelength=1.8)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.08, wspace=0.03)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=160, facecolor="white")
    print("saved", a.out)


if __name__ == "__main__":
    main()
