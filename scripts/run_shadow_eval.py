#!/usr/bin/env python3
"""
scripts/run_shadow_eval.py
==========================
Runs Phase 6 Shadow Mode + Camera Health Monitors across all 4 BatSU lots (10 CCTV cameras)
strictly in `BackendMode.MOCK` (zero network calls) and writes:
  - `outputs/shadow_disagreements.jsonl`
  - `outputs/camera_health_report.json`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from parking_occupancy.cctv_engine import CCTVEngine, CameraFrameInput  # noqa: E402
from parking_occupancy.health_monitors import CameraHealthMonitor  # noqa: E402
from parking_occupancy.shadow_runner import ShadowRunner  # noqa: E402


def main() -> int:
    cctv_dir = REPO_ROOT.parent.parent / "CCTV CAMERAS" / "BatSU-Parking CCTV"
    out_dir = REPO_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    dis_path = out_dir / "shadow_disagreements.jsonl"
    if dis_path.exists():
        dis_path.unlink()

    engine = CCTVEngine(REPO_ROOT)
    runner = ShadowRunner(REPO_ROOT, disagreements_path=dis_path, engine=engine)
    health_mon = CameraHealthMonitor()

    # Register empty-parking static structure anchors per camera
    for cam_id, cam in sorted(engine.site.cameras_by_id.items()):
        emp_img = cv2.imread(str(cctv_dir / "empty-parking" / f"{cam.dataset_name}.jpeg"))
        health_mon.register_reference_frame(cam_id, emp_img, engine.poly_by_cam[cam_id])

    health_reports = []
    total_disagreements = 0
    for lot_code in ("B1", "B2", "B3", "B4"):
        cam_inputs = {}
        for cam_id, cam in sorted(engine.site.cameras_by_id.items()):
            if cam.lot_code != lot_code:
                continue
            live_img = cv2.imread(str(cctv_dir / "with-vehicle" / f"{cam.dataset_name}.jpeg"))
            cam_inputs[cam_id] = CameraFrameInput(camera_id=cam_id, image_bgr=live_img, captured_at=100.0)

        res = runner.run_lot_cycle(lot_code, cam_inputs, now=102.0)
        total_disagreements += res["disagreements_count"]

        for cam_id, finp in cam_inputs.items():
            certs = [
                r["wire_confidence"]
                for r in res["cctv_result"].sidecar_rows
                if r.get("active_camera") == cam_id and r["wire_confidence"] is not None
            ]
            hrep = health_mon.evaluate(cam_id, lot_code, finp.image_bgr, engine.poly_by_cam[cam_id], certs)
            health_reports.append(hrep.to_dict())

    (out_dir / "camera_health_report.json").write_text(json.dumps(health_reports, indent=2) + "\n", encoding="utf-8")
    print(f"Shadow eval complete: lots=4, cameras={len(health_reports)}, shadow_disagreements={total_disagreements}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
