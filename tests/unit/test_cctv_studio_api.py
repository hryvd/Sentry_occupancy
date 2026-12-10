"""
tests/unit/test_cctv_studio_api.py
==================================
Unit tests for `CCTVStudioService` powering the 10-Camera Live CCTV AI &
Interactive Geometry Studio inside `ui/index.html` and `scripts/run_lots_b2_b4_local.py`.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np

from parking_occupancy.cctv_studio_api import CCTVStudioService, _bump_version_string
from parking_occupancy.models.yolo_anchor import AnchorDetection

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_fake_det() -> AnchorDetection:
    return AnchorDetection(
        det_id="D1",
        class_id=2,
        kind="car",
        score=0.91,
        bbox_xyxy=(420.0, 320.0, 620.0, 520.0),
        footprint_px=[(430.0, 440.0), (610.0, 440.0), (610.0, 520.0), (430.0, 520.0)],
        footprint_bev=[(500.0, 500.0), (580.0, 500.0), (580.0, 580.0), (500.0, 580.0)],
        near_edge_truncated=False,
    )


def test_bump_version_string():
    assert _bump_version_string("cctv-b2-cam01-v1") == "cctv-b2-cam01-v2"
    assert _bump_version_string("cctv-b4-cam02-v9") == "cctv-b4-cam02-v10"
    assert _bump_version_string("custom-cal") == "custom-cal-v2"


def test_cctv_studio_service_end_to_end(tmp_path: Path):
    # Redirect mutable files (polygon save, truth checks, reviewed feedback, captured dataset) to tmp_path
    svc = CCTVStudioService(REPO_ROOT)
    svc.truth_path = tmp_path / "truth_checks.json"
    svc.truth_store.path = svc.truth_path
    svc.reviewed_jsonl = tmp_path / "reviewed_feedback.jsonl"
    svc.captured_dir = tmp_path / "captured_cctv"
    svc.rtsp_cfg_path = tmp_path / "rtsp_sources.json"

    # Copy cam_area_b2_01.json into tmp_path so geometry save doesn't mutate the repo's tracked file
    tmp_poly_rel = Path("configs/polygons/cctv/cam_area_b2_01.json")
    tmp_poly_abs = tmp_path / tmp_poly_rel
    tmp_poly_abs.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / tmp_poly_rel, tmp_poly_abs)

    # 1. Studio state returns all 10 cameras
    st = svc.get_studio_state("cam-area-b2-01")
    assert st["ok"] is True
    assert len(st["cameras"]) == 10
    assert st["active_camera"]["camera_id"] == "cam-area-b2-01"

    # Patch heavy YOLOX ONNX call with fast deterministic detection for unit test speed
    fake_dets = [_make_fake_det()]
    fake_meta = {
        "provider": "CPUExecutionProvider",
        "passes_run": 1,
        "night_boosted": False,
        "total_detections": 1,
        "car_detections": 1,
        "motorcycle_detections": 0,
    }
    with patch("parking_occupancy.cctv_studio_api.detect_yolo_anchored", return_value=(fake_dets, fake_meta)), \
         patch("parking_occupancy.cctv_engine.detect_yolo_anchored", return_value=(fake_dets, fake_meta)):

        # 2. Live evaluation on seed frame
        ev = svc.evaluate_camera_live("cam-area-b2-01", source_mode="with-vehicle", include_peer_cameras=False)
        assert ev["ok"] is True
        assert ev["lot_code"] == "B2"
        assert ev["frame_data_url"].startswith("data:image/jpeg;base64,")
        assert len(ev["camera_slots"]) > 0
        assert "healthy" in ev["health"]

        # 3. Interactive Truth-Check updates bounded bias (|bias| <= 0.15) & increments reviewed_frames
        first_sid = ev["camera_slots"][0]["slot_id"]
        tc_res = svc.apply_camera_truth_check("cam-area-b2-01", {first_sid: 1}, note="unit test truth")
        assert tc_res["ok"] is True
        assert tc_res["checked_slots"] == 1
        assert abs(tc_res["updated_slot_biases"][first_sid]) <= 0.15
        assert tc_res["reviewed_frames_for_camera"] == 3  # 2 seed + 1 new reviewed

        # 4. Diverse Dataset Frame Capture (64-bit dHash gate + SEC-02 blur)
        cap1 = svc.capture_diverse_dataset_frame("cam-area-b2-01", force_keep=False)
        assert cap1["ok"] is True
        assert cap1["kept"] is True
        assert (tmp_path / "captured_cctv" / "captured_manifest.jsonl").is_file()

        # Immediate duplicate frame is skipped by dHash gate unless force_keep=True
        cap2 = svc.capture_diverse_dataset_frame("cam-area-b2-01", force_keep=False)
        assert cap2["kept"] is False
        cap3 = svc.capture_diverse_dataset_frame("cam-area-b2-01", force_keep=True)
        assert cap3["kept"] is True

        # 5. One-Click Empty Reference Refresh
        ref_res = svc.refresh_empty_reference_from_vacant("cam-area-b2-01")
        assert ref_res["ok"] is True
        assert ref_res["refreshed_vacant_slots_count"] >= 1

        # 6. Interactive Geometry Save: valid edit passes & bumps version; out-of-bounds edit rejected
        orig_poly = ev["camera_slots"][0]["polygon_px"]
        # Point polygon_config of cam-area-b2-01 to tmp_path for isolated write test
        with patch.object(svc, "repo_root", tmp_path):
            good_save = svc.save_updated_geometry("cam-area-b2-01", {first_sid: orig_poly}, bump_version=True)
            assert good_save["ok"] is True
            assert good_save["new_calibration_version"] == _bump_version_string(good_save["old_calibration_version"])

            # Out-of-bounds polygon (-500, -500) must be rejected by validate_cctv_polygon_file
            bad_poly = [[-500.0, -500.0], [-400.0, -500.0], [-400.0, -400.0], [-500.0, -400.0]]
            bad_save = svc.save_updated_geometry("cam-area-b2-01", {first_sid: bad_poly}, bump_version=True)
            assert bad_save["ok"] is False
            assert len(bad_save["validation_errors"]) >= 1
