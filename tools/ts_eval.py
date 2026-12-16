"""Official MAN TruckScenes detection eval (detection_cvpr_2024) for several result JSONs on the val split.

The evaluator loads all scenes' annotations; restricting the results to a subset of val samples is not supported
(the eval asserts that every val sample is present), so pass full-val result files.

Usage: python -m tools.ts_eval out_dir name=result.json [name2=result2.json ...]
Writes <out_dir>/<name>/metrics_summary.json and prints mAP, NDS, mAVE and per-class AVE.
"""
import json
import os
import sys
from pathlib import Path

from truckscenes import TruckScenes
from truckscenes.eval.detection.config import config_factory
from truckscenes.eval.detection.evaluate import DetectionEval


def main():
    out = Path(sys.argv[1])
    pairs = [a.split("=", 1) for a in sys.argv[2:]]
    ts = TruckScenes(os.environ.get("TS_VERSION", "v1.2-trainval"),
                     os.environ.get("TS_ROOT", "data/man-truckscenes"), verbose=False)
    cfg = config_factory("detection_cvpr_2024")
    for name, path in pairs:
        od = out / name
        if (od / "metrics_summary.json").exists():
            m = json.loads((od / "metrics_summary.json").read_text())
        else:
            od.mkdir(parents=True, exist_ok=True)
            ev = DetectionEval(ts, cfg, result_path=path, eval_set="val", output_dir=str(od), verbose=False)
            ev.main(render_curves=False)
            m = json.loads((od / "metrics_summary.json").read_text())
        m = m.get("all", m)
        tp = m["tp_errors"]
        ave = {c: round(v["vel_err"], 3) for c, v in m["label_tp_errors"].items() if v["vel_err"] == v["vel_err"]}
        print(name, dict(mAP=round(m["mean_ap"], 4), NDS=round(m["nd_score"], 4), mAVE=round(tp["vel_err"], 4)), ave,
              flush=True)
    print("TS_EVAL_DONE")


if __name__ == "__main__":
    main()
