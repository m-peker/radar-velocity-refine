# Radar Velocity Refine

**Training-free radar Doppler refinement of 3D object velocities, for any detector.**

Camera detectors guess how fast objects move; radar *measures* it. This module takes the boxes of any 3D detector
(a nuScenes-format result JSON), fuses them with the radar Doppler returns inside each box and writes a new JSON
with better velocities. No training, no labels, ~27 ms per frame on a CPU.

![Before and after radar refinement on a nuScenes val frame](assets/hero.png)

## How it works

1. **MAP update.** Each radar return in a box measures the radial speed `vr = u·v`. The detector's velocity is a
   Gaussian prior; the update corrects only the directions the radar sees. The prior width σp is estimated per
   class from the radar residuals themselves, so no labels are needed.
2. **Causal Kalman filter** (optional). A constant-velocity filter over past frames, using the update's covariance.
   Use it for single-frame detectors; skip it for detectors that already fuse several frames.

## Results

nuScenes val, official evaluation, mAVE (m/s, lower is better). All gains are significant (95% scene bootstrap).

| Detector | Input | Baseline | Refined | Gain |
|---|---|---:|---:|---:|
| MonoDIS | camera | 1.362 | **0.704** | −48% |
| PETR | camera | 0.871 | **0.544** | −38% |
| RepDETR3D | camera, multi-frame | 0.250 | **0.219** | −12% |
| PointPillars | LiDAR | 0.286 | **0.245** | −14% |
| CBGS | LiDAR | 0.228 | **0.199** | −13% |

On MAN TruckScenes (highway trucks, 4D radar) mAVE drops by 36% and 43% for two CenterPoint detectors.
Detectors that already use radar (e.g. RCTrans) gain nothing measurable.

## Quick start

```bash
pip install -r requirements.txt
export NUSC_ROOT=/path/to/nuscenes NUSC_VERSION=v1.0-trainval

# 1) radar MAP update
python -m tools.radar_velocity_refine det.json det_radar.json
# 2) causal filter (single-frame detectors; --sigma_pos 1.0 camera, 0.3 LiDAR)
python -m tools.radar_temporal_filter det_radar.json det_final.json --sigma_pos 1.0
# 3) evaluate with confidence intervals
python -m tools.mave_bootstrap base=det.json refined=det_final.json
```

For TruckScenes add `--dataset ts` and set `TS_ROOT`. `tools/render_bev.py` draws the figure above.

| File | Purpose |
|---|---|
| `tools/radar_velocity_refine.py` | MAP Doppler update (nuScenes, TruckScenes) |
| `tools/radar_temporal_filter.py` | causal constant-velocity Kalman filter |
| `tools/mave_bootstrap.py`, `ts_bootstrap.py` | devkit-exact AVE + paired scene bootstrap |
| `tools/sensitivity.py`, `ablation_radar.py` | hyper-parameter sweep and ablations |
| `tools/track_eval.py`, `ts_eval.py` | tracking / TruckScenes evaluation |
| `tools/ts_to_nusc_kf.py`, `ts_cfgs/` | TruckScenes → nuScenes format, OpenPCDet configs |

## License

Code: MIT. nuScenes and MAN TruckScenes data are under their own licenses (CC BY-NC-SA 4.0); the figure is
rendered from nuScenes val.
