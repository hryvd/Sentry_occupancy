"""
site_model.py — Multi-camera site registry, slot coverage matrix, and config validator.

Supports additive multi-camera topology (10 BatSU CCTV cameras across B1..B4)
while keeping existing single-camera `configs/cameras/area_b1..b4.yaml` and
`configs/polygons/area_b1..b4.json` untouched and fully functional.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import unary_union

from parking_occupancy.capture import CaptureConfig
from parking_occupancy.geometry import PolygonMap, SpaceCompatibility
from parking_occupancy.svg_parser import (
    EXPECTED_LOT_COUNTS,
    LOT_TO_SVG_FILE,
    parse_sentry_svg,
    validate_svg_against_existing_polygon_config,
)


@dataclass(frozen=True)
class CameraRegistryEntry:
    dataset_name: str           # e.g. "B2_CAMERA1"
    camera_id: str              # e.g. "cam-area-b2-01"
    producer_id: str            # e.g. "occupancy-area-b2-01"
    lot_level_producer_id: str  # e.g. "occupancy-area-b2-01" (wire default while CCR-01 flag off)
    lot_code: str               # "B1" | "B2" | "B3" | "B4"
    resolution: tuple[int, int]
    yaml_config: str
    polygon_config: str
    calibration_version: str
    token_env_primary: str      # e.g. "SENTRY_DEVICE_TOKEN_B2_02"
    token_env_fallback: str     # e.g. "SENTRY_DEVICE_TOKEN_B2"
    osd_reported_capacity: int
    osd_label: str
    dataset_frames: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SlotCoverageRecord:
    lot_code: str
    slot_id: str
    space_id: str
    zone: str
    compatibility: SpaceCompatibility
    is_pwd: bool
    status: str  # "covered" | "uncovered_unknown"
    owner_camera_id: str | None
    secondary_camera_ids: tuple[str, ...]
    visibility_by_camera: dict[str, float]
    uncovered_reason: str | None = None


@dataclass
class SiteModel:
    schema_version: str
    feature_flags: dict[str, bool]
    cameras_by_id: dict[str, CameraRegistryEntry]
    cameras_by_dataset: dict[str, CameraRegistryEntry]
    lots: dict[str, dict[str, Any]]
    coverage: dict[tuple[str, str], SlotCoverageRecord]

    @classmethod
    def load(cls, repo_root: Path) -> "SiteModel":
        reg_path = repo_root / "configs" / "site" / "camera_registry.yaml"
        cov_path = repo_root / "configs" / "site" / "coverage_matrix.json"
        reg_raw = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
        cov_raw = json.loads(cov_path.read_text(encoding="utf-8"))

        cams_by_id: dict[str, CameraRegistryEntry] = {}
        cams_by_ds: dict[str, CameraRegistryEntry] = {}
        for item in reg_raw.get("cameras", []):
            entry = CameraRegistryEntry(
                dataset_name=str(item["dataset_name"]),
                camera_id=str(item["camera_id"]),
                producer_id=str(item["producer_id"]),
                lot_level_producer_id=str(item["lot_level_producer_id"]),
                lot_code=str(item["lot_code"]),
                resolution=(int(item["resolution"][0]), int(item["resolution"][1])),
                yaml_config=str(item["yaml_config"]),
                polygon_config=str(item["polygon_config"]),
                calibration_version=str(item["calibration_version"]),
                token_env_primary=str(item["token_env_primary"]),
                token_env_fallback=str(item["token_env_fallback"]),
                osd_reported_capacity=int(item["osd_reported_capacity"]),
                osd_label=str(item.get("osd_label", "Camera 01")),
                dataset_frames=dict(item.get("dataset_frames", {})),
            )
            cams_by_id[entry.camera_id] = entry
            cams_by_ds[entry.dataset_name] = entry

        lots_data: dict[str, dict[str, Any]] = {}
        for lot_code in ("B1", "B2", "B3", "B4"):
            lp = repo_root / "configs" / "site" / "lots" / f"lot_{lot_code.lower()}.yaml"
            lots_data[lot_code] = yaml.safe_load(lp.read_text(encoding="utf-8"))

        cov_records: dict[tuple[str, str], SlotCoverageRecord] = {}
        for row in cov_raw.get("slots", []):
            key = (str(row["lot_code"]), str(row["slot_id"]))
            cov_records[key] = SlotCoverageRecord(
                lot_code=key[0],
                slot_id=key[1],
                space_id=str(row["space_id"]),
                zone=str(row["zone"]),
                compatibility=SpaceCompatibility(row["compatibility"]),
                is_pwd=bool(row.get("is_pwd", False)),
                status=str(row["status"]),
                owner_camera_id=row.get("owner_camera_id"),
                secondary_camera_ids=tuple(row.get("secondary_camera_ids", [])),
                visibility_by_camera={
                    str(k): float(v) for k, v in row.get("visibility_by_camera", {}).items()
                },
                uncovered_reason=row.get("uncovered_reason"),
            )

        return cls(
            schema_version=str(reg_raw.get("schema_version", "1.0.0")),
            feature_flags={str(k): bool(v) for k, v in reg_raw.get("feature_flags", {}).items()},
            cameras_by_id=cams_by_id,
            cameras_by_dataset=cams_by_ds,
            lots=lots_data,
            coverage=cov_records,
        )

    def resolve_device_token(
        self,
        camera_id: str,
        env: Mapping[str, str] | None = None,
    ) -> str:
        """Resolve per-camera API token with additive fallback to lot-level and global token."""
        source = os.environ if env is None else env
        cam = self.cameras_by_id[camera_id]
        return (
            source.get(cam.token_env_primary, "")
            or source.get(cam.token_env_fallback, "")
            or source.get("SENTRY_DEVICE_TOKEN", "")
        )

    def effective_producer_id(self, camera_id: str) -> str:
        """
        Return producer_id to emit on the wire.
        While `emit_per_camera_producer_id` is False (default, CCR-01 pending),
        uses the lot-level producer (`occupancy-area-bN-01`) so wire payloads remain
        100% compatible with single-device-per-lot backend auth.
        """
        cam = self.cameras_by_id[camera_id]
        if self.feature_flags.get("emit_per_camera_producer_id", False):
            return cam.producer_id
        return cam.lot_level_producer_id


def validate_cctv_polygon_file(
    poly_path: Path,
    *,
    max_pairwise_iou: float = 0.22,
    min_valid_mask_ratio: float = 0.88,
    max_osd_overlap_ratio: float = 0.15,
) -> list[str]:
    """
    Validate a per-camera CCTV polygon calibration JSON:
      1. Loads cleanly via PolygonMap.from_json (BEV + homography valid)
      2. Has lens_distortion, valid_mask_polygon, and osd_mask_boxes
      3. Every space's image-space polygon_px lies inside canvas, >=88% inside valid_mask_polygon,
         has <=15% overlap with OSD mask boxes, and pairwise IoU <= 0.22.
    """
    errors: list[str] = []
    if not poly_path.is_file():
        return [f"Missing polygon file: {poly_path}"]

    try:
        pmap = PolygonMap.from_json(poly_path)
    except Exception as exc:
        return [f"{poly_path.name}: PolygonMap.from_json failed: {exc}"]

    raw = pmap.raw_config
    for req_key in (
        "dataset_camera",
        "lot_code",
        "lens_distortion",
        "valid_mask_polygon",
        "osd_mask_boxes",
    ):
        if req_key not in raw:
            errors.append(f"{poly_path.name}: missing required CCTV key '{req_key}'")
    if errors:
        return errors

    w, h = pmap.reference_resolution
    valid_poly = ShapelyPolygon([tuple(p) for p in raw["valid_mask_polygon"]])
    if not valid_poly.is_valid or valid_poly.area < 0.40 * w * h:
        errors.append(f"{poly_path.name}: invalid or undersized valid_mask_polygon")
        return errors

    osd_polys = []
    for bx in raw["osd_mask_boxes"]:
        x0, y0, x1, y1 = [float(v) for v in bx["bbox_px"]]
        osd_polys.append(ShapelyPolygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))
    osd_union = unary_union(osd_polys) if osd_polys else ShapelyPolygon()

    cam_polys: list[tuple[str, ShapelyPolygon]] = []
    for sp in raw["spaces"]:
        sid = sp.get("slot_number", sp["space_id"])
        pts_px = sp.get("polygon_px")
        if not pts_px or len(pts_px) < 3:
            errors.append(f"{poly_path.name} [{sid}]: missing or <3 vertices in polygon_px")
            continue
        for px, py in pts_px:
            if not (-2.0 <= float(px) <= w + 2.0 and -2.0 <= float(py) <= h + 2.0):
                errors.append(f"{poly_path.name} [{sid}]: vertex ({px}, {py}) outside {w}x{h}")
        sp_poly = ShapelyPolygon([(float(px), float(py)) for px, py in pts_px])
        if not sp_poly.is_valid or sp_poly.area < 120.0:
            errors.append(
                f"{poly_path.name} [{sid}]: invalid or tiny polygon_px (area={sp_poly.area:.1f})"
            )
            continue

        in_valid_ratio = sp_poly.intersection(valid_poly).area / sp_poly.area
        if in_valid_ratio < min_valid_mask_ratio:
            errors.append(
                f"{poly_path.name} [{sid}]: only {in_valid_ratio:.2%} inside valid_mask_polygon "
                f"(min {min_valid_mask_ratio:.0%})"
            )

        if not osd_union.is_empty:
            osd_ratio = sp_poly.intersection(osd_union).area / sp_poly.area
            if osd_ratio > max_osd_overlap_ratio:
                errors.append(
                    f"{poly_path.name} [{sid}]: overlaps OSD mask by {osd_ratio:.2%} "
                    f"(max {max_osd_overlap_ratio:.0%})"
                )

        vis_sc = float(sp.get("visibility_score", 0.0))
        if not (0.0 < vis_sc <= 1.0):
            errors.append(f"{poly_path.name} [{sid}]: visibility_score {vis_sc} not in (0, 1]")

        cam_polys.append((sid, sp_poly))

    # Bounded pairwise overlap check
    for i in range(len(cam_polys)):
        sid_i, pi = cam_polys[i]
        for j in range(i + 1, len(cam_polys)):
            sid_j, pj = cam_polys[j]
            if not pi.intersects(pj):
                continue
            inter = pi.intersection(pj).area
            union = pi.union(pj).area
            iou = inter / max(union, 1e-6)
            if iou > max_pairwise_iou:
                errors.append(
                    f"{poly_path.name}: slots {sid_i} & {sid_j} overlap IoU={iou:.3f} > {max_pairwise_iou}"
                )

    return errors


def validate_site_model(repo_root: Path, svg_dir: Path | None = None) -> list[str]:
    """
    Full Phase 1 & Phase 2 site configuration validation:
      - Legacy area_b1..b4 configs remain intact and valid
      - Canonical SVGs (1..4.svg) parse to 50/27/23/27 = 127 slots and match legacy IDs/UUIDs
      - Camera registry defines all 10 real BatSU CCTV cameras and valid YAMLs/polygons
      - Coverage matrix accounts for all 127 slots (either covered with valid owner+polygon
        or explicitly marked uncovered_unknown with a reason) with zero duplicate owners.
    """
    errors: list[str] = []
    resolved_svg_dir = svg_dir or (repo_root / "ui" / "samples")

    # 1. Verify legacy configs untouched & SVG parity
    svg_slots_by_lot = {}
    for lot_code, exp_n in EXPECTED_LOT_COUNTS.items():
        legacy_yaml = repo_root / "configs" / "cameras" / f"area_{lot_code.lower()}.yaml"
        legacy_json = repo_root / "configs" / "polygons" / f"area_{lot_code.lower()}.json"
        if not legacy_yaml.is_file() or not legacy_json.is_file():
            errors.append(f"Legacy config missing for {lot_code}")
            continue
        cfg = CaptureConfig.from_yaml(legacy_yaml)
        if cfg.lot_code != lot_code:
            errors.append(f"{legacy_yaml.name}: expected lot_code={lot_code}, got {cfg.lot_code}")

        svg_candidates = [
            resolved_svg_dir / LOT_TO_SVG_FILE[lot_code],
            resolved_svg_dir / f"sentry_{lot_code.lower()}_slots.svg",
            repo_root.parent.parent / "CCTV CAMERAS" / "PARKING SLOTS" / LOT_TO_SVG_FILE[lot_code],
        ]
        svg_file = next((p for p in svg_candidates if p.is_file()), None)
        if svg_file is None:
            errors.append(f"Cannot locate SVG schematic for {lot_code}")
            continue

        parsed = parse_sentry_svg(svg_file, lot_code=lot_code)
        if len(parsed) != exp_n:
            errors.append(f"{lot_code}: parsed {len(parsed)} SVG slots, expected {exp_n}")
        errors.extend(validate_svg_against_existing_polygon_config(parsed, legacy_json))
        svg_slots_by_lot[lot_code] = parsed

    # 2. Load multi-camera SiteModel
    try:
        site = SiteModel.load(repo_root)
    except Exception as exc:
        return errors + [f"SiteModel.load failed: {exc}"]

    if len(site.cameras_by_id) != 10:
        errors.append(f"Expected 10 CCTV cameras in registry, got {len(site.cameras_by_id)}")

    # 3. Validate each CCTV camera YAML + polygon JSON and index space_ids per camera
    cam_spaces_index: dict[str, dict[str, dict[str, Any]]] = {}
    for cam_id, cam in site.cameras_by_id.items():
        ypath = repo_root / cam.yaml_config
        ppath = repo_root / cam.polygon_config
        if not ypath.is_file():
            errors.append(f"{cam_id}: missing camera YAML {cam.yaml_config}")
            continue
        ccfg = CaptureConfig.from_yaml(ypath)
        if ccfg.camera_id != cam_id:
            errors.append(f"{ypath.name}: camera_id {ccfg.camera_id} != {cam_id}")
        if ccfg.lot_code != cam.lot_code:
            errors.append(f"{ypath.name}: lot_code {ccfg.lot_code} != {cam.lot_code}")
        if tuple(ccfg.reference_resolution) != cam.resolution:
            errors.append(
                f"{ypath.name}: resolution {ccfg.reference_resolution} != {cam.resolution}"
            )

        poly_errs = validate_cctv_polygon_file(ppath)
        errors.extend(poly_errs)
        if not poly_errs:
            raw_poly = json.loads(ppath.read_text(encoding="utf-8"))
            if raw_poly.get("calibration_version") != cam.calibration_version:
                errors.append(
                    f"{ppath.name}: calibration_version {raw_poly.get('calibration_version')} "
                    f"!= registry {cam.calibration_version}"
                )
            cam_spaces_index[cam_id] = {sp["slot_number"]: sp for sp in raw_poly["spaces"]}

    # 4. Validate 127-slot coverage completeness and ownership consistency
    if len(site.coverage) != 127:
        errors.append(f"coverage_matrix.json has {len(site.coverage)} slots, expected 127")

    seen_space_uuids: set[str] = set()
    for lot_code, svg_slots in svg_slots_by_lot.items():
        lot_doc = site.lots.get(lot_code, {})
        lot_slots_yaml = {s["slot_id"]: s for s in lot_doc.get("slots", [])}
        if len(lot_slots_yaml) != len(svg_slots):
            errors.append(
                f"lot_{lot_code.lower()}.yaml has {len(lot_slots_yaml)} slots, expected {len(svg_slots)}"
            )

        for s in svg_slots:
            key = (lot_code, s.slot_id)
            if key not in site.coverage:
                errors.append(f"coverage_matrix.json missing ({lot_code}, {s.slot_id})")
                continue
            rec = site.coverage[key]
            if rec.space_id in seen_space_uuids:
                errors.append(f"Duplicate space_id in coverage matrix: {rec.space_id}")
            seen_space_uuids.add(rec.space_id)

            if rec.space_id != s.space_id or rec.compatibility != s.compatibility:
                errors.append(f"Coverage mismatch against SVG for ({lot_code}, {s.slot_id})")

            if rec.status == "uncovered_unknown":
                if rec.owner_camera_id is not None or rec.secondary_camera_ids:
                    errors.append(
                        f"({lot_code}, {s.slot_id}) marked uncovered_unknown but has cameras assigned"
                    )
                if not rec.uncovered_reason:
                    errors.append(f"({lot_code}, {s.slot_id}) uncovered_unknown requires uncovered_reason")
            elif rec.status == "covered":
                owner = rec.owner_camera_id
                if not owner or owner not in site.cameras_by_id:
                    errors.append(f"({lot_code}, {s.slot_id}) has invalid owner_camera_id={owner}")
                    continue
                if site.cameras_by_id[owner].lot_code != lot_code:
                    errors.append(f"({lot_code}, {s.slot_id}) owner {owner} belongs to wrong lot")
                for cid in (owner, *rec.secondary_camera_ids):
                    if cid in cam_spaces_index and s.slot_id not in cam_spaces_index[cid]:
                        errors.append(
                            f"({lot_code}, {s.slot_id}) listed on {cid} in coverage_matrix, "
                            f"but missing from {cid} polygon file"
                        )
                if len(set(rec.secondary_camera_ids)) != len(rec.secondary_camera_ids) or owner in rec.secondary_camera_ids:
                    errors.append(f"({lot_code}, {s.slot_id}) duplicate camera in owner/secondaries")
                if rec.secondary_camera_ids:
                    owner_v = rec.visibility_by_camera.get(owner, 0.0)
                    max_sec_v = max(rec.visibility_by_camera.get(c, 0.0) for c in rec.secondary_camera_ids)
                    if owner_v < max_sec_v:
                        errors.append(
                            f"({lot_code}, {s.slot_id}) owner {owner} visibility ({owner_v}) < secondary ({max_sec_v})"
                        )
            else:
                errors.append(f"({lot_code}, {s.slot_id}) invalid coverage status '{rec.status}'")

    return errors
