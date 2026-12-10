"""
tests/unit/test_site_model.py — Phase 1 & Phase 2 unit tests for:
  1. Canonical SVG schematic parser (50/27/23/27 = 127 bays + UUID parity)
  2. Multi-camera registry, token fallback resolution, and feature-flagged producer_id
  3. 127-slot coverage matrix (covered vs explicit uncovered_unknown, zero duplicate owners)
  4. Per-camera geometry validator (valid mask, OSD overlap, pairwise IoU, calibration_version)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from parking_occupancy.site_model import (
    SiteModel,
    validate_cctv_polygon_file,
    validate_site_model,
)
from parking_occupancy.svg_parser import (
    EXPECTED_LOT_COUNTS,
    LOT_TO_SVG_FILE,
    parse_sentry_svg,
    validate_svg_against_existing_polygon_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("lot_code,expected_count", list(EXPECTED_LOT_COUNTS.items()))
def test_svg_parser_counts_and_legacy_config_parity(lot_code: str, expected_count: int):
    svg_path = REPO_ROOT / "ui" / "samples" / f"sentry_{lot_code.lower()}_slots.svg"
    assert svg_path.is_file(), f"Missing SVG sample: {svg_path}"
    slots = parse_sentry_svg(svg_path, lot_code=lot_code)
    assert len(slots) == expected_count

    legacy_json = REPO_ROOT / "configs" / "polygons" / f"area_{lot_code.lower()}.json"
    errs = validate_svg_against_existing_polygon_config(slots, legacy_json)
    assert errs == [], f"SVG parity errors for {lot_code}: {errs}"


def test_b3_l10_is_only_canonical_pwd_slot_in_svg():
    b3_slots = parse_sentry_svg(REPO_ROOT / "ui" / "samples" / "sentry_b3_slots.svg", lot_code="B3")
    pwd_ids = [s.slot_id for s in b3_slots if s.is_pwd]
    assert pwd_ids == ["L10"]


def test_full_site_model_and_10_camera_geometry_validator():
    errs = validate_site_model(REPO_ROOT)
    assert errs == [], f"Site validation failed:\n" + "\n".join(errs)


def test_camera_registry_tokens_and_default_producer_parity():
    site = SiteModel.load(REPO_ROOT)
    assert len(site.cameras_by_id) == 10
    assert len(site.cameras_by_dataset) == 10

    # Default flag off -> secondary camera uses lot-level producer_id for wire compatibility
    assert site.feature_flags.get("emit_per_camera_producer_id") is False
    assert site.effective_producer_id("cam-area-b2-02") == "occupancy-area-b2-01"

    # Additive token resolution: camera-specific -> lot-level -> global fallback
    env_specific = {
        "SENTRY_DEVICE_TOKEN_B2_02": "tok-cam-02",
        "SENTRY_DEVICE_TOKEN_B2": "tok-lot-b2",
    }
    assert site.resolve_device_token("cam-area-b2-02", env_specific) == "tok-cam-02"
    assert site.resolve_device_token("cam-area-b2-02", {"SENTRY_DEVICE_TOKEN_B2": "tok-lot-b2"}) == "tok-lot-b2"
    assert site.resolve_device_token("cam-area-b2-02", {"SENTRY_DEVICE_TOKEN": "tok-global"}) == "tok-global"


def test_uncovered_slots_are_explicitly_marked_and_never_owned():
    site = SiteModel.load(REPO_ROOT)
    uncovered = [r for r in site.coverage.values() if r.status == "uncovered_unknown"]
    covered = [r for r in site.coverage.values() if r.status == "covered"]
    assert len(covered) + len(uncovered) == 127
    assert len(uncovered) == 3  # B1: M9-M10 (2), B2: R11 (1)
    for rec in uncovered:
        assert rec.owner_camera_id is None
        assert rec.secondary_camera_ids == ()
        assert rec.uncovered_reason


def test_validator_rejects_out_of_mask_polygon(tmp_path: Path):
    src_poly = REPO_ROOT / "configs" / "polygons" / "cctv" / "cam_area_b3_01.json"
    bad_data = json.loads(src_poly.read_text(encoding="utf-8"))
    # Move first slot deep into top-left black fisheye vignette corner
    bad_data["spaces"][0]["polygon_px"] = [[2.0, 2.0], [60.0, 2.0], [60.0, 60.0], [2.0, 60.0]]
    bad_path = tmp_path / "bad_cam.json"
    bad_path.write_text(json.dumps(bad_data), encoding="utf-8")

    errs = validate_cctv_polygon_file(bad_path)
    assert any("valid_mask_polygon" in e for e in errs)
