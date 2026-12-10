"""
tests/unit/test_data_engine.py — Unit tests for Phase 3 Data Engine:
  - AdaptiveFrameSampler dHash deduplication and lighting-slice capture
  - Identical train/inference OSD + vignette masking
  - Plate/face privacy blur
  - Camera + session-block splitting (no random frame leakage)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from parking_occupancy.data_engine import (
    AdaptiveFrameSampler,
    apply_visual_model_mask,
    assign_dataset_split,
    blur_plates_and_faces,
    classify_lighting_slice,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_adaptive_sampler_deduplicates_static_and_keeps_night_switch():
    sampler = AdaptiveFrameSampler(min_hamming_dist=6, min_interval_s=10.0)
    rng = np.random.default_rng(42)
    day_frame = rng.integers(110, 190, size=(240, 320, 3), dtype=np.uint8)

    keep1, _, sl1 = sampler.should_keep(day_frame, timestamp_s=0.0)
    assert keep1 is True
    assert sl1 == "day"

    # Identical static frame 20s later -> dropped by dHash dedup
    keep2, _, _ = sampler.should_keep(day_frame.copy(), timestamp_s=20.0)
    assert keep2 is False

    # Sudden switch to dark night frame -> kept immediately even within min_interval_s
    night_frame = (day_frame * 0.12).astype(np.uint8)
    keep3, _, sl3 = sampler.should_keep(night_frame, timestamp_s=24.0)
    assert keep3 is True
    assert sl3 == "night"


def test_visual_model_mask_zeros_osd_and_vignette():
    img = np.full((200, 300, 3), 240, dtype=np.uint8)
    valid_poly = [[20, 20], [280, 20], [280, 180], [20, 180]]
    osd_boxes = [{"role": "counter_band", "bbox_px": [20, 150, 160, 180]}]
    masked = apply_visual_model_mask(img, valid_poly, osd_boxes, fill_value=114)

    # Corner vignette pixel -> 114
    assert tuple(masked[5, 5]) == (114, 114, 114)
    # OSD counter pixel -> 114
    assert tuple(masked[165, 80]) == (114, 114, 114)
    # Interior lot pixel -> untouched (240)
    assert tuple(masked[90, 150]) == (240, 240, 240)


def test_privacy_blur_modifies_vehicle_plate_band_only():
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    # Sharp white checkerboard in lower bumper region of vehicle [50, 40, 210, 160]
    img[130:150:2, 100:160:2] = 255
    blurred = blur_plates_and_faces(img, vehicle_boxes_xyxy=[(50, 40, 210, 160)])
    assert not np.array_equal(blurred[130:150, 100:160], img[130:150, 100:160])
    assert np.array_equal(blurred[0:30, 0:30], img[0:30, 0:30])


def test_seed_manifest_splits_by_camera_and_session():
    manifest_p = REPO_ROOT / "data" / "seed_v1" / "manifest.json"
    assert manifest_p.is_file()
    doc = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert doc["seed_frames_count"] == 20
    assert doc["slot_instances_count"] >= 140
    assert assign_dataset_split("B2_CAMERA2", "2026-11-17_day_with-vehicle") == "rehearsal_smoke"
