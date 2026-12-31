"""Fit the small-sample calibrator on 300 dev examples and audit on 600."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kgqa.calibration import (  # noqa: E402
    Calibrator,
    classification_metrics,
    fit_calibrator,
    selective_curve,
)


def main() -> None:
    rows = json.loads((ROOT / "data" / "processed" / "dev_trustpath_search_k6.json").read_text(encoding="utf-8"))
    # Stratified 300-example calibration split (100 per hop); the other 600
    # examples form an untouched audit split for calibration diagnostics.
    rng = np.random.default_rng(42)
    cal_idx, audit_idx = [], []
    for hop in (1, 2, 3):
        idx = [i for i, r in enumerate(rows) if r["hop"] == hop]
        rng.shuffle(idx)
        cal_idx.extend(idx[:100])
        audit_idx.extend(idx[100:])
    cal = [rows[i] for i in cal_idx]
    audit = [rows[i] for i in audit_idx]
    calibrator = fit_calibrator(cal, C=0.3)
    calibrator.save(ROOT / "data" / "processed" / "calibrator.json")

    y_audit = [int(r["llm_hit"]) for r in audit]
    raw = [float(r["llm_probs"][r["llm_index"] - 1]) for r in audit]
    p_cal = [float(x) for x in calibrator.predict(audit)]
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
    report = {
        "calibration_n": len(cal),
        "audit_n": len(audit),
        "raw": classification_metrics(y_audit, raw),
        "calibrated": classification_metrics(y_audit, p_cal),
        "selective_raw": selective_curve(y_audit, raw, thresholds),
        "selective_calibrated": selective_curve(y_audit, p_cal, thresholds),
        "calibrator": calibrator.__dict__,
        "feature_names": __import__("kgqa.calibration", fromlist=["FEATURE_NAMES"]).FEATURE_NAMES,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "calibration_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: report[k] for k in ("calibration_n", "audit_n", "raw", "calibrated")}, indent=2))
    print("calibrated selective:")
    for row in report["selective_calibrated"]:
        print(row)


if __name__ == "__main__":
    main()
