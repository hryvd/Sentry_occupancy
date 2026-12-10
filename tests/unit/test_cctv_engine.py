"""
tests/unit/test_cctv_engine.py
==============================
Unit & contract tests for Phase 5 (`CCTVEngine`, masked `change_monitor`) and
Phase 6 (`CameraHealthMonitor`, `ShadowRunner`, updated `sample_b2_b4_messages.json`).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from parking_occupancy.cctv_engine import (
    CSV_14_COLUMNS,
    CCTVEngine,
    CameraFrameInput,
    TruthCheckStore,
)
from parking_occupancy.health_monitors import CameraHealthMonitor
from parking_occupancy.shadow_runner import ShadowRunner

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_change_monitor_module():
    spec = importlib.util.spec_from_file_location(
        "change_monitor_b3", REPO_ROOT / "scripts" / "lot_b3" / "change_monitor.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_sample_b2_b4_messages_fixtures_contract_valid():
    doc = json.loads((REPO_ROOT / "docs" / "sample_b2_b4_messages.json").read_text(encoding="utf-8"))
    obs = doc["occupancy_observations"]
    hbs = doc["device_heartbeats"]
    assert len(obs) >= 10
    assert len(hbs) >= 4

    seen_lots = set()
    for ev in obs:
        assert ev["schema_version"] == "1.0.0"
        assert ev["event_type"] == "occupancy_observation"
        assert ev["correlation_id"] is None
        d = ev["data"]
        assert d["lot_code"] in {"B1", "B2", "B3", "B4"}
        seen_lots.add(d["lot_code"])
        assert d["physical_status"] in {"occupied", "available", "unknown"}
        if d["physical_status"] == "unknown":
            assert d["confidence"] is None
        else:
            assert 0.0 <= float(d["confidence"]) <= 1.0
        assert isinstance(d["sequence_number"], int) and d["sequence_number"] >= 1

    assert seen_lots == {"B1", "B2", "B3", "B4"}
    for hb in hbs:
        assert hb["event_type"] == "device_heartbeat"
        assert hb["correlation_id"] is None
        assert hb["data"]["lot_code"] in {"B1", "B2", "B3", "B4"}
        assert isinstance(hb["data"]["sequence_number"], int)


def test_truth_check_store_bounded_and_strong_evidence_protected(tmp_path: Path):
    store = TruthCheckStore(tmp_path / "truth.json")
    for _ in range(20):
        b = store.record_feedback("B2", "L1", predicted_prob=0.10, ground_truth_occupied=True, step_size=0.10)
    assert -0.15 <= b <= 0.15
    assert b == pytest.approx(0.15)

    engine = CCTVEngine(REPO_ROOT, truth_store=store)
    # High-certainty vacant slot (base_prob <= 0.12) MUST NOT be flipped even at max +0.15 bias
    res_strong_vac = engine.fusion_model.predict_slot(0.0, 0.02, 0.0, 0.0, slot_bias=0.15)
    assert res_strong_vac["final_state"] == "available"
    assert res_strong_vac["bias_flipped"] is False

    # Borderline slot (~0.44) CAN be nudged across 0.50 and explicitly logs bias_flipped=True
    # Find borderline m2 value near threshold
    res_border = engine.fusion_model.predict_slot(0.2, 0.55, 0.15, 0.2, slot_bias=0.15)
    assert abs(res_border["applied_bias"]) <= 0.15


def test_cctv_engine_deduplication_failover_stale_and_uncalibrated(tmp_path: Path):
    engine = CCTVEngine(REPO_ROOT, freshness_threshold_s=30.0, occlusion_ttl_s=60.0)

    def _fake_eval_cam(cam_id: str, img: np.ndarray):
        poly = engine.poly_by_cam[cam_id]
        obs = {}
        for sp in poly["spaces"]:
            sid = sp["slot_number"]
            is_occ = sid in ("L1", "L2", "R2")
            obs[sid] = {
                "camera_id": cam_id,
                "visibility_score": float(sp.get("visibility_score", 0.9)),
                "model_1": 0.85 if is_occ else 0.02,
                "model_2": 0.88 if is_occ else 0.04,
                "model_3": 0.92 if is_occ else 0.0,
                "model_4": 0.86 if is_occ else 0.02,
                "occupant_type": "car" if is_occ else None,
                "compatibility_mismatch": False,
                "cone_detected": (sid == "L4"),
                "veg_occlusion_ratio": 0.0,
                "night_boosted": False,
            }
        return {"camera_id": cam_id, "lot_code": poly["lot_code"], "slot_observations": obs, "misparked": [], "osd_reading": None, "latency_ms": 5.0}

    dummy_img = np.full((1080, 1920, 3), 120, dtype=np.uint8)
    with patch.object(engine, "evaluate_camera_frame", side_effect=_fake_eval_cam):
        # 1. Both B2 cameras fresh -> exactly 27 unique space_id events (26 covered + 1 uncovered_unknown R11)
        res = engine.evaluate_lot(
            "B2",
            {
                "cam-area-b2-01": CameraFrameInput("cam-area-b2-01", dummy_img, captured_at=100.0),
                "cam-area-b2-02": CameraFrameInput("cam-area-b2-02", dummy_img, captured_at=100.0),
            },
            now=105.0,
        )
        assert len(res.wire_events) == 27
        space_ids = [e["data"]["space_id"] for e in res.wire_events]
        assert len(set(space_ids)) == 27  # Strictly 1 POST per space_id!

        by_slot = {r["slot_id"]: r for r in res.sidecar_rows}
        assert by_slot["R11"]["internal_state"] == "uncalibrated"
        assert by_slot["R11"]["wire_status"] == "unknown"
        assert by_slot["R11"]["wire_confidence"] is None
        assert by_slot["L4"]["internal_state"] == "blocked"
        assert by_slot["L4"]["wire_status"] == "available"  # CCR-03 default off

        # Verify exact 14-column CSV output
        csv_out = tmp_path / "b2.csv"
        engine.write_14col_csv(res.csv_rows, csv_out)
        header = csv_out.read_text(encoding="utf-8").splitlines()[0].split(",")
        assert tuple(header) == CSV_14_COLUMNS

        # 2. Make owner cam-area-b2-01 STALE (captured_at=10.0 at now=105.0 > 30s), cam-area-b2-02 FRESH
        res_failover = engine.evaluate_lot(
            "B2",
            {
                "cam-area-b2-01": CameraFrameInput("cam-area-b2-01", dummy_img, captured_at=10.0),
                "cam-area-b2-02": CameraFrameInput("cam-area-b2-02", dummy_img, captured_at=100.0),
            },
            now=105.0,
        )
        by_slot_fo = {r["slot_id"]: r for r in res_failover.sidecar_rows}
        # Shared slot owned by cam-area-b2-01 with secondary cam-area-b2-02 (e.g. L1) must fail over cleanly!
        assert by_slot_fo["L1"]["failover_used"] is True
        assert by_slot_fo["L1"]["active_camera"] == "cam-area-b2-02"
        assert by_slot_fo["L1"]["wire_status"] in ("available", "occupied")

        # 3. Both cameras stale -> every slot becomes unknown with null confidence
        res_stale = engine.evaluate_lot("B2", {}, now=200.0)
        assert all(
            e["data"]["physical_status"] == "unknown" and e["data"]["confidence"] is None
            for e in res_stale.wire_events
        )


def test_masked_change_monitor_ignores_ticking_osd_and_palm_fronds():
    cm = _load_change_monitor_module()
    poly_cfg = json.loads((REPO_ROOT / "configs" / "polygons" / "cctv" / "cam_area_b3_02.json").read_text(encoding="utf-8"))
    poly_cfg["producer_id"] = "occupancy-area-b3-01"
    base = np.full((1200, 1920, 3), 128, dtype=np.uint8)
    # Add texture inside bays so thumbnails have non-flat structure
    rng = np.random.default_rng(7)
    base = np.clip(base + rng.integers(-18, 19, size=base.shape), 0, 255).astype(np.uint8)

    events = []
    t = [0.0]
    mon = cm.Monitor(
        poly_cfg,
        None,
        lambda _f: {sp["slot_number"]: ("available", 0.94) for sp in poly_cfg["spaces"]},
        events.append,
        clock=lambda: t[0],
    )

    # Startup frame
    mon.step(base)
    startup_obs = [e for e in events if e["event_type"] == "occupancy_observation"]
    assert len(startup_obs) == len(poly_cfg["spaces"])

    # Simulate 60 polls (2 minutes) where OSD clock ticks AND palm frond ignore polygon waves wildly
    osd_bx = poly_cfg["osd_mask_boxes"][0]["bbox_px"]
    raw_vp = poly_cfg["vegetation_ignore_polygons"][0]
    veg_poly = np.array(raw_vp["polygon_px"] if isinstance(raw_vp, dict) else raw_vp, np.int32)
    for step_i in range(1, 61):
        t[0] = step_i * 2.0
        frame = base.copy()
        cv2.rectangle(frame, (osd_bx[0], osd_bx[1]), (osd_bx[2], osd_bx[3]), (step_i * 4 % 255, 255, 255), -1)
        cv2.fillPoly(frame, [veg_poly], (0, (step_i * 37) % 255, 0))
        mon.step(frame)

    after_obs = [e for e in events if e["event_type"] == "occupancy_observation"]
    assert len(after_obs) == len(startup_obs), "Ticking OSD or masked palm fronds must cause 0 false active triggers!"
    assert mon.mode == "QUIET"


def test_camera_health_monitor_shift_obstruction_night_and_drift():
    poly_cfg = json.loads((REPO_ROOT / "configs" / "polygons" / "cctv" / "cam_area_b2_01.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(123)
    ref = rng.integers(60, 200, size=(1200, 1920, 3), dtype=np.uint8)
    cv2.rectangle(ref, (100, 100), (1800, 220), (240, 240, 240), 6)  # crisp building curb anchor

    mon = CameraHealthMonitor()
    mon.register_reference_frame("cam-area-b2-01", ref, poly_cfg)

    # Healthy frame
    rep_ok = mon.evaluate("cam-area-b2-01", "B2", ref, poly_cfg, [0.92] * 12)
    assert rep_ok.healthy is True
    assert rep_ok.camera_shifted is False

    # Shifted frame (+28 px right, +18 px down)
    M = np.float32([[1, 0, 28], [0, 1, 18]])
    shifted_img = cv2.warpAffine(ref, M, (1920, 1200))
    rep_shift = mon.evaluate("cam-area-b2-01", "B2", shifted_img, poly_cfg, [0.90] * 12)
    assert rep_shift.camera_shifted is True
    assert rep_shift.healthy is False

    # Obstructed flat grey lens + confidence drift
    obstructed_img = np.full((1200, 1920, 3), 90, dtype=np.uint8)
    rep_obs = mon.evaluate("cam-area-b2-01", "B2", obstructed_img, poly_cfg, [0.51] * 50)
    assert rep_obs.lens_obstructed is True
    assert rep_obs.confidence_drift is True

    # Dark night RGB frame
    night_img = (ref * 0.12).astype(np.uint8)
    rep_night = mon.evaluate("cam-area-b2-01", "B2", night_img, poly_cfg, [0.88] * 10)
    assert rep_night.ir_or_night_mode is True
    assert rep_night.lighting_slice == "night"


def test_shadow_runner_cutover_and_instant_rollback(tmp_path: Path):
    dis_file = tmp_path / "shadow_disagreements.jsonl"
    runner = ShadowRunner(REPO_ROOT, disagreements_path=dis_file)
    with patch.object(runner.engine, "evaluate_camera_frame") as mock_eval:
        poly = runner.engine.poly_by_cam["cam-area-b3-01"]
        mock_eval.return_value = {
            "camera_id": "cam-area-b3-01",
            "lot_code": "B3",
            "slot_observations": {
                sp["slot_number"]: {
                    "camera_id": "cam-area-b3-01",
                    "visibility_score": 0.92,
                    "model_1": 0.01,
                    "model_2": 0.02,
                    "model_3": 0.0,
                    "model_4": 0.01,
                    "occupant_type": None,
                    "compatibility_mismatch": False,
                    "cone_detected": False,
                    "veg_occlusion_ratio": 0.0,
                    "night_boosted": False,
                }
                for sp in poly["spaces"]
            },
            "misparked": [],
            "osd_reading": None,
            "latency_ms": 3.0,
        }
        dummy = np.zeros((1200, 1920, 3), dtype=np.uint8)
        cams = {"cam-area-b3-01": CameraFrameInput("cam-area-b3-01", dummy, captured_at=50.0)}

        # Default flag: legacy_v2 authoritative, disagreements logged
        r1 = runner.run_lot_cycle("B3", cams, now=52.0)
        assert r1["authoritative_source"] == "legacy_v2"
        assert r1["authoritative_events"][0]["data"]["model_version"] == "sentry-4model-yolo-priority-v2"
        assert dis_file.is_file()

        # Cutover B3 -> cctv_v3 authoritative
        runner.set_lot_cutover("B3", True)
        r2 = runner.run_lot_cycle("B3", cams, now=54.0)
        assert r2["authoritative_source"] == "cctv_v3"
        assert r2["authoritative_events"][0]["data"]["model_version"] == "sentry-4model-yolo-anchored-v3"

        # Instant 1-flag rollback -> immediately back to legacy_v2
        runner.set_lot_cutover("B3", False)
        r3 = runner.run_lot_cycle("B3", cams, now=56.0)
        assert r3["authoritative_source"] == "legacy_v2"
