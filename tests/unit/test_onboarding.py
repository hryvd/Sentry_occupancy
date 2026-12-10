"""
tests/unit/test_onboarding.py
=============================
Verifies Phase 7 `scripts/onboard.py` can onboard both a new camera in an existing lot
and a brand-new parking lot from an SVG schematic in an isolated workspace with zero
pipeline code edits.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

from parking_occupancy.site_model import validate_cctv_polygon_file

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_onboard_module():
    spec = importlib.util.spec_from_file_location("onboard_cli", REPO_ROOT / "scripts" / "onboard.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_onboard_new_lot_and_extra_camera_zero_code_edits(tmp_path: Path):
    onboard = _load_onboard_module()
    sample_img = tmp_path / "sample_empty.jpg"
    canvas = np.full((1200, 1920, 3), 135, dtype=np.uint8)
    cv2.imwrite(str(sample_img), canvas)

    svg_path = REPO_ROOT / "ui" / "samples" / "3.svg"
    if not svg_path.is_file():
        svg_path = REPO_ROOT.parent.parent / "CCTV CAMERAS" / "PARKING SLOTS" / "3.svg"

    # 1. Onboard brand-new lot E1
    args_lot = argparse.Namespace(
        mode="lot",
        lot_code="E1",
        svg=str(svg_path),
        camera_id="cam-area-e1-01",
        dataset_name="E1_CAMERA1",
        sample_empty=str(sample_img),
        sample_vehicle=str(sample_img),
        out_root=str(tmp_path / "ws"),
    )
    res_lot = onboard.onboard_target(args_lot)
    assert res_lot["lot_code"] == "E1"
    assert validate_cctv_polygon_file(Path(res_lot["polygon_path"])) == []
    assert Path(res_lot["qa_overlay_path"]).is_file()
    sample_ev = json.loads(Path(res_lot["sample_events_path"]).read_text(encoding="utf-8"))
    assert sample_ev["occupancy_observation"]["correlation_id"] is None
    assert sample_ev["occupancy_observation"]["data"]["lot_code"] == "E1"
    assert sample_ev["device_heartbeat"]["data"]["lot_code"] == "E1"

    # 2. Onboard supplemental camera into existing lot B2
    args_cam = argparse.Namespace(
        mode="camera",
        lot_code="B2",
        camera_id="cam-area-b2-03",
        dataset_name="B2_CAMERA3",
        sample_empty=str(sample_img),
        sample_vehicle=str(sample_img),
        out_root=str(tmp_path / "ws"),
    )
    res_cam = onboard.onboard_target(args_cam)
    assert res_cam["camera_id"] == "cam-area-b2-03"
    assert validate_cctv_polygon_file(Path(res_cam["polygon_path"])) == []
