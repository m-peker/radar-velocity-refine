"""Qualitative BEV examples on MAN TruckScenes val (ego frame) -> outputs/figs/fig_ts_qualitative.pdf

Same legend as fig_qualitative (nuScenes): radar returns with their ego-compensated radial velocity, GT boxes and GT
velocity (black), detector boxes (score >= 0.3) with the detector velocity (orange) and the final radar + temporal
velocity (blue). Frames: largest summed TP velocity-error reduction (base -> radar+temporal), one per scene,
from the matched tables of tools/ts_bootstrap.py, so the selection is reproducible.

Usage: python -m tools.ts_render_qualitative base.json final.json [n_panels]
"""
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon
from pyquaternion import Quaternion
from truckscenes import TruckScenes
from truckscenes.eval.detection.utils import category_to_detection_name

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import ts_radar  # noqa: E402

S = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def corners(c, w, l, yaw):
    d = np.array([[l, w], [l, -w], [-l, -w], [-l, w]]) / 2
    cs, sn = np.cos(yaw), np.sin(yaw)
    return c + d @ np.array([[cs, sn], [-sn, cs]])


OUT = Path(__file__).resolve().parents[1] / "outputs" / "figs"
VEL = {"car", "truck", "bus", "trailer", "other_vehicle", "pedestrian", "motorcycle", "bicycle"}
X0, X1, Y0, Y1 = -35.0, 80.0, -8.0, 26.0  # m, view in the ego frame (highway: long and narrow)
RX = X1
ARROW_T = 0.5  # s, arrows show displacement over 0.5 s


def main():
    base_p, fin_p = sys.argv[1:3]
    n_pan = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    ts = TruckScenes(os.environ.get("TS_VERSION", "v1.2-trainval"),
                     os.environ.get("TS_ROOT", "data/man-truckscenes"), verbose=False)
    bd = Path(os.environ.get("TS_BOOT_DIR", "outputs/truckscenes/bootstrap"))
    b = pd.read_parquet(bd / "match_base.parquet")
    f = pd.read_parquet(bd / "match_pgn_rt.parquet")  # main setting: prior gate only
    m = b[b.tp].merge(f[f.tp], on=["sample", "cls", "conf"], suffixes=("_b", "_f"))
    m = m[m.dist_b < RX]
    m["gain"] = m.ve_devkit_b - m.ve_devkit_f
    g = m.groupby(["scene_b", "sample"]).agg(gain=("gain", "sum"), n=("gain", "size")).reset_index()
    g = g[g.n >= 4].sort_values("gain", ascending=False).drop_duplicates("scene_b").head(n_pan)
    picks = list(g["sample"])
    base = json.loads(Path(base_p).read_text())["results"]
    fin = json.loads(Path(fin_p).read_text())["results"]

    fig, axs = plt.subplots(n_pan, 1, figsize=(7.2, n_pan * 7.2 * (Y1 - Y0) / (X1 - X0) + 0.6))
    for ax, st in zip(np.atleast_1d(axs), picks):
        s = ts.get("sample", st)
        ref = s["data"][ts_radar.REF_CHANNEL]
        pose = ts.get("ego_pose", ts.get("sample_data", ref)["ego_pose_token"])
        q_inv, t = Quaternion(pose["rotation"]).inverse, np.array(pose["translation"])
        Rm = q_inv.rotation_matrix[:2, :2]

        def to_ego(p):
            return q_inv.rotate(np.array(p) - t)[:2]

        def yaw_e(rot):
            return (q_inv * Quaternion(rot)).yaw_pitch_roll[0]

        def inside(c):
            return X0 < c[0] < X1 and Y0 < c[1] < Y1

        P = ts_radar.radar_points(ts, s, ref)
        P = P[(P.px > X0) & (P.px < X1) & (P.py > Y0) & (P.py < Y1)]
        ax.scatter(P.px, P.py, s=1.5, color=S[3], zorder=3, lw=0, alpha=0.8)
        for a in (ts.get("sample_annotation", k) for k in s["anns"]):
            if category_to_detection_name(a["category_name"]) not in VEL:
                continue
            c = to_ego(a["translation"])
            if not inside(c):
                continue
            ax.add_patch(Polygon(corners(c, a["size"][0], a["size"][1], yaw_e(a["rotation"])), fill=False,
                                 ec=INK2, lw=0.6, zorder=2))
            gv = np.array(ts.box_velocity(a["token"])[:2])
            if not np.isnan(gv).any() and np.linalg.norm(gv) > 0.5:
                v = Rm @ gv * ARROW_T
                ax.annotate("", c + v, c, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, mutation_scale=6),
                            zorder=4)
        for bb, bf in zip(base[st], fin[st]):
            if bb["detection_name"] not in VEL or bb["detection_score"] < 0.3:
                continue
            c = to_ego(bb["translation"])
            if not inside(c):
                continue
            ax.add_patch(Polygon(corners(c, bb["size"][0], bb["size"][1], yaw_e(bb["rotation"])), fill=False,
                                 ec=S[0], lw=0.8, zorder=2, alpha=0.7))
            for vv, col in [(bb["velocity"], S[1]), (bf["velocity"], S[0])]:
                v = Rm @ np.array(vv[:2]) * ARROW_T
                if np.linalg.norm(v) > 0.25:
                    ax.annotate("", c + v, c, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1, mutation_scale=6),
                                zorder=5)
        ax.add_patch(Polygon(corners(np.zeros(2), 2.5, 7.0, 0.0) - [2.5, 0], fill=True, fc=INK, ec=INK, zorder=6))
        ax.set_xlim(X0, X1)
        ax.set_ylim(Y0, Y1)
        ax.set_aspect("equal")
        ax.grid(True, color=GRID, lw=0.5)
        ax.tick_params(length=0, labelsize=6)
        ax.set_ylabel("y (m)", fontsize=6.5, color=INK2)
        ax.set_title(f"({'abc'[list(picks).index(st)]})", fontsize=7, color=INK2, loc="left")
    np.atleast_1d(axs)[-1].set_xlabel("x (m), driving direction \u2192", fontsize=6.5, color=INK2)
    h = [plt.Line2D([], [], color=INK, lw=1.2, label="GT velocity"),
         plt.Line2D([], [], color=S[1], lw=1.2, label="detector velocity"),
         plt.Line2D([], [], color=S[0], lw=1.2, label="ours (radar + temporal)"),
         plt.Line2D([], [], color=S[3], marker="o", ls="", ms=3, label="radar return")]
    fig.legend(handles=h, ncol=4, loc="upper center", fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
    fig.savefig(OUT / "fig_ts_qualitative.pdf")
    fig.savefig(OUT / "fig_ts_qualitative.png", dpi=200)
    print("frames:", picks)


if __name__ == "__main__":
    main()
