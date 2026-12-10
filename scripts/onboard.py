#!/usr/bin/env python3
"""
scripts/onboard.py
==================
Phase 7 Zero-Code Camera & Lot Onboarding CLI.

Onboards either:
  1. A brand-new parking lot (`onboard.py lot --lot-code E1 --svg ... --camera-id ...`)
  2. A new camera in an existing lot (`onboard.py camera --lot-code B2 --camera-id cam-area-b2-03 ...`)

Generates in `--out-root` (defaults to repo root) with zero pipeline code edits:
  - Canonical slot inventory YAML (`configs/site/lots/lot_<lot>.yaml`) + provisional `space_id` UUIDs
  - Per-camera YAML (`configs/cameras/cctv/<cam_name>.yaml`) + token env documentation
  - Validated starter CCTV polygon JSON (`configs/polygons/cctv/<cam_name>.json`, `0` validation errors)
  - Updated `camera_registry.yaml` and `coverage_matrix.json`
  - Anonymized QA overlay PNG + contract-valid sample event fixtures (`correlation_id: null`).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from parking_occupancy.data_engine import blur_plates_and_faces  # noqa: E402
from parking_occupancy.events import build_heartbeat_event, build_occupancy_event, status_confidence  # noqa: E402
from parking_occupancy.geometry import PhysicalStatus, SpaceCompatibility, SpaceState  # noqa: E402
from parking_occupancy.site_model import validate_cctv_polygon_file  # noqa: E402
from parking_occupancy.svg_parser import parse_sentry_svg  # noqa: E402


def _make_provisional_space_id(lot_code: str, index_1based: int) -> str:
    """Deterministic provisional UUIDv4-formatted space_id for newly onboarded lots."""
    lot_num = sum(ord(c) for c in lot_code) % 900 + 500
    return f"30000000-0000-4000-8000-{lot_num:04d}{index_1based:08d}"[-36:]


def _default_valid_mask(w: int, h: int) -> list[list[float]]:
    mx = round(0.06 * w, 1)
    my = round(0.02 * h, 1)
    return [
        [mx, my],
        [w - mx, my],
        [w - 12.0, round(0.25 * h, 1)],
        [w - 12.0, round(0.80 * h, 1)],
        [w - mx, h - my],
        [mx, h - my],
        [12.0, round(0.80 * h, 1)],
        [12.0, round(0.25 * h, 1)],
    ]


def _default_osd_boxes(w: int, h: int) -> list[dict[str, Any]]:
    return [
        {"role": "timestamp_top_left", "bbox_px": [0, 0, min(w, 680), min(h, 62)]},
        {"role": "counter_band", "bbox_px": [0, max(0, int(0.78 * h)), min(w, 1020), max(64, int(0.83 * h))]},
        {"role": "camera_label_bottom_right", "bbox_px": [max(0, w - 520), max(0, h - 92), w, h]},
    ]


def _generate_starter_spaces(
    slots_meta: list[dict[str, Any]],
    lot_code: str,
    w: int,
    h: int,
    ownership_role: str = "primary",
) -> tuple[list[dict[str, Any]], list[list[float]], list[list[float]], list[list[float]], list[dict[str, Any]]]:
    """Place non-overlapping starter perspective quads inside the safe central band of `w x h`."""
    n = max(1, len(slots_meta))
    cols = min(10, max(3, int(np.ceil(np.sqrt(n * 1.8)))))
    rows = int(np.ceil(n / cols))

    x_start, x_end = 0.14 * w, 0.86 * w
    y_start, y_end = 0.24 * h, 0.72 * h
    cell_w = (x_end - x_start) / cols
    cell_h = (y_end - y_start) / max(rows, 1)

    bev_anchors = [[200.0, 200.0], [1000.0, 200.0], [1000.0, 900.0], [200.0, 900.0]]
    px_anchors = [[round(x_start, 1), round(y_start, 1)], [round(x_end, 1), round(y_start, 1)], [round(x_end, 1), round(y_end, 1)], [round(x_start, 1), round(y_end, 1)]]
    H_mat, _ = cv2.findHomography(np.array(px_anchors, dtype=np.float64), np.array(bev_anchors, dtype=np.float64))
    H_list = [[round(float(v), 8) for v in row] for row in H_mat]

    spaces: list[dict[str, Any]] = []
    for idx, sm in enumerate(slots_meta):
        r = idx // cols
        c = idx % cols
        px0 = round(x_start + c * cell_w + 0.08 * cell_w, 1)
        px1 = round(x_start + (c + 1) * cell_w - 0.08 * cell_w, 1)
        py0 = round(y_start + r * cell_h + 0.10 * cell_h, 1)
        py1 = round(y_start + (r + 1) * cell_h - 0.10 * cell_h, 1)
        quad_px = [[px0, py0], [px1, py0], [px1, py1], [px0, py1]]

        pts_arr = np.array([[[x, y]] for x, y in quad_px], dtype=np.float64)
        bev_pts = cv2.perspectiveTransform(pts_arr, H_mat)[:, 0, :]
        quad_bev = [[round(float(bx), 1), round(float(by), 1)] for bx, by in bev_pts]

        spaces.append({
            "space_id": sm["space_id"],
            "lot_code": lot_code,
            "slot_number": sm["slot_id"],
            "zone": sm["zone"],
            "compatibility": sm["compatibility"],
            "is_pwd": bool(sm.get("is_pwd", False)),
            "ownership_role": ownership_role,
            "visibility_score": 0.90 if ownership_role == "primary" else 0.72,
            "polygon_px": quad_px,
            "polygon_bev": quad_bev,
        })

    anchors = [
        {"anchor_id": f"A{i+1}", "pixel_px": px_anchors[i], "bev_px": bev_anchors[i]}
        for i in range(4)
    ]
    return spaces, H_list, px_anchors, bev_anchors, anchors


def _render_qa_overlay(img_bgr: np.ndarray, poly_doc: dict[str, Any], out_png: Path) -> None:
    vis = blur_plates_and_faces(img_bgr)
    cv2.polylines(vis, [np.array(poly_doc["valid_mask_polygon"], np.int32)], True, (255, 220, 0), 2)
    for obx in poly_doc["osd_mask_boxes"]:
        x0, y0, x1, y1 = [int(v) for v in obx["bbox_px"]]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (80, 80, 220), 2)
    for sp in poly_doc["spaces"]:
        pts = np.array(sp["polygon_px"], np.int32)
        color = (0, 220, 100) if sp["ownership_role"] == "primary" else (0, 180, 255)
        cv2.polylines(vis, [pts], True, color, 2)
        cx = int(pts[:, 0].mean()) - 12
        cy = int(pts[:, 1].mean()) + 4
        cv2.putText(vis, sp["slot_number"], (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), vis)


def onboard_target(args: argparse.Namespace) -> dict[str, Any]:
    out_root = Path(args.out_root).resolve()
    # Seed site directory in out_root if running in an isolated test workspace
    if out_root != REPO_ROOT and not (out_root / "configs" / "site" / "camera_registry.yaml").exists():
        for rel in ("configs/site", "configs/cameras/cctv", "configs/polygons/cctv"):
            src_d = REPO_ROOT / rel
            dst_d = out_root / rel
            if src_d.exists():
                shutil.copytree(src_d, dst_d, dirs_exist_ok=True)

    emp_img = cv2.imread(str(args.sample_empty))
    if emp_img is None:
        raise FileNotFoundError(f"Cannot read --sample-empty image: {args.sample_empty}")
    h, w = emp_img.shape[:2]

    lot_code = args.lot_code.upper()
    cam_id = args.camera_id
    ds_name = args.dataset_name
    cam_slug = cam_id.replace("-", "_")
    cam_idx = cam_id.split("-")[-1] if "-" in cam_id else "01"
    producer_id = f"occupancy-area-{lot_code.lower()}-{cam_idx}"
    lot_producer_id = f"occupancy-area-{lot_code.lower()}-01"
    cal_ver = f"cctv-{lot_code.lower()}-cam{cam_idx}-v1"
    token_primary = f"SENTRY_DEVICE_TOKEN_{lot_code}_{cam_idx}"
    token_fallback = f"SENTRY_DEVICE_TOKEN_{lot_code}"

    lot_yaml_path = out_root / "configs" / "site" / "lots" / f"lot_{lot_code.lower()}.yaml"
    lot_yaml_path.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "lot":
        parsed_svg = parse_sentry_svg(Path(args.svg), lot_code=lot_code, allow_custom_lot=True)
        slots_meta = [
            {
                "slot_id": s.slot_id,
                "space_id": _make_provisional_space_id(lot_code, i + 1),
                "zone": s.zone,
                "compatibility": s.compatibility.value,
                "is_pwd": s.is_pwd,
            }
            for i, s in enumerate(parsed_svg)
        ]
        lot_doc = {
            "lot_code": lot_code,
            "total_slots": len(slots_meta),
            "cameras": [cam_id],
            "slots": slots_meta,
        }
        lot_yaml_path.write_text(yaml.safe_dump(lot_doc, sort_keys=False), encoding="utf-8")
        starter_subset = slots_meta[: min(len(slots_meta), 16)]
        ownership_role = "primary"
    else:
        if not lot_yaml_path.is_file():
            raise FileNotFoundError(f"Existing lot file not found: {lot_yaml_path}")
        lot_doc = yaml.safe_load(lot_yaml_path.read_text(encoding="utf-8"))
        if cam_id not in lot_doc.get("cameras", []):
            lot_doc.setdefault("cameras", []).append(cam_id)
            lot_yaml_path.write_text(yaml.safe_dump(lot_doc, sort_keys=False), encoding="utf-8")
        slots_meta = lot_doc["slots"]
        starter_subset = slots_meta[: min(len(slots_meta), 10)]
        ownership_role = "secondary"

    spaces, H_list, src_pts, dst_pts, anchors = _generate_starter_spaces(
        starter_subset, lot_code, w, h, ownership_role=ownership_role
    )
    poly_rel = f"configs/polygons/cctv/{cam_slug}.json"
    yaml_rel = f"configs/cameras/cctv/{cam_slug}.yaml"

    poly_doc = {
        "_comment": f"Onboarded starter CCTV geometry for {ds_name} ({cam_id}) in Lot {lot_code}.",
        "camera_id": cam_id,
        "dataset_camera": ds_name,
        "lot_code": lot_code,
        "calibration_version": cal_ver,
        "camera_angle_type": "cctv_oblique",
        "reference_resolution": [w, h],
        "bev_canvas_size": [1200, 1200],
        "lens_distortion": {"model": "radial_brown_conrady", "k1": -0.14, "k2": 0.02, "focal_scale": 0.84},
        "valid_mask_polygon": _default_valid_mask(w, h),
        "osd_mask_boxes": _default_osd_boxes(w, h),
        "vegetation_ignore_polygons": [],
        "ground_anchors": anchors,
        "homography_matrix": H_list,
        "src_points": src_pts,
        "dst_points": dst_pts,
        "spaces": spaces,
    }
    poly_path = out_root / poly_rel
    poly_path.parent.mkdir(parents=True, exist_ok=True)
    poly_path.write_text(json.dumps(poly_doc, indent=2) + "\n", encoding="utf-8")

    val_errs = validate_cctv_polygon_file(poly_path)
    if val_errs:
        raise ValueError(f"Generated polygon config failed validation: {val_errs}")

    cam_yaml_doc = {
        "camera_id": cam_id,
        "dataset_name": ds_name,
        "lot_code": lot_code,
        "device_id": producer_id,
        "lot_level_device_id": lot_producer_id,
        "model_version": "sentry-4model-yolo-anchored-v3",
        "source": str(args.sample_vehicle or args.sample_empty),
        "fps": 1.0,
        "reference_resolution": [w, h],
        "polygon_config": poly_rel,
        "heartbeat_interval_s": 60.0,
        "token_env_primary": token_primary,
        "token_env_fallback": token_fallback,
    }
    yaml_path = out_root / yaml_rel
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml.safe_dump(cam_yaml_doc, sort_keys=False), encoding="utf-8")

    # Update camera_registry.yaml & coverage_matrix.json additively
    reg_path = out_root / "configs" / "site" / "camera_registry.yaml"
    reg_doc = yaml.safe_load(reg_path.read_text(encoding="utf-8")) if reg_path.is_file() else {"schema_version": "1.0.0", "feature_flags": {}, "cameras": []}
    reg_doc["cameras"] = [c for c in reg_doc.get("cameras", []) if c["camera_id"] != cam_id]
    reg_doc["cameras"].append({
        "dataset_name": ds_name,
        "camera_id": cam_id,
        "producer_id": producer_id,
        "lot_level_producer_id": lot_producer_id,
        "lot_code": lot_code,
        "resolution": [w, h],
        "yaml_config": yaml_rel,
        "polygon_config": poly_rel,
        "calibration_version": cal_ver,
        "token_env_primary": token_primary,
        "token_env_fallback": token_fallback,
        "osd_reported_capacity": len(spaces),
        "osd_label": f"Camera {cam_idx}",
        "dataset_frames": {"empty": str(args.sample_empty), "with_vehicle": str(args.sample_vehicle or args.sample_empty)},
    })
    reg_path.write_text(yaml.safe_dump(reg_doc, sort_keys=False), encoding="utf-8")

    cov_path = out_root / "configs" / "site" / "coverage_matrix.json"
    cov_doc = json.loads(cov_path.read_text(encoding="utf-8")) if cov_path.is_file() else {"schema_version": "1.0.0", "slots": []}
    covered_ids = {sp["slot_number"] for sp in spaces}

    if args.mode == "lot":
        cov_doc["slots"] = [s for s in cov_doc["slots"] if s["lot_code"] != lot_code]
        for sm in slots_meta:
            sid = sm["slot_id"]
            if sid in covered_ids:
                cov_doc["slots"].append({
                    "lot_code": lot_code,
                    "slot_id": sid,
                    "space_id": sm["space_id"],
                    "zone": sm["zone"],
                    "compatibility": sm["compatibility"],
                    "is_pwd": bool(sm.get("is_pwd", False)),
                    "status": "covered",
                    "owner_camera_id": cam_id,
                    "secondary_camera_ids": [],
                    "visibility_by_camera": {cam_id: 0.90},
                })
            else:
                cov_doc["slots"].append({
                    "lot_code": lot_code,
                    "slot_id": sid,
                    "space_id": sm["space_id"],
                    "zone": sm["zone"],
                    "compatibility": sm["compatibility"],
                    "is_pwd": bool(sm.get("is_pwd", False)),
                    "status": "uncovered_unknown",
                    "owner_camera_id": None,
                    "secondary_camera_ids": [],
                    "visibility_by_camera": {},
                    "uncovered_reason": "Pending additional camera view calibration",
                })
    else:
        for row in cov_doc["slots"]:
            if row["lot_code"] == lot_code and row["slot_id"] in covered_ids:
                if row["status"] == "uncovered_unknown":
                    row["status"] = "covered"
                    row["owner_camera_id"] = cam_id
                    row["visibility_by_camera"] = {cam_id: 0.72}
                    row.pop("uncovered_reason", None)
                elif row["owner_camera_id"] != cam_id and cam_id not in row["secondary_camera_ids"]:
                    row["secondary_camera_ids"].append(cam_id)
                    row["visibility_by_camera"][cam_id] = 0.72

    cov_path.write_text(json.dumps(cov_doc, indent=2) + "\n", encoding="utf-8")

    # Render QA overlay & generate contract-compliant sample fixtures
    onboard_out = out_root / "outputs" / "onboarding"
    qa_png = onboard_out / f"{ds_name}_starter_qa.png"
    _render_qa_overlay(emp_img, poly_doc, qa_png)

    boot_id = str(uuid.uuid4())
    first_sp = spaces[0]
    sample_state = SpaceState(
        space_id=first_sp["space_id"],
        lot_code=lot_code,
        compatibility=SpaceCompatibility(first_sp["compatibility"]),
        physical_status=PhysicalStatus.AVAILABLE,
        confidence=status_confidence(PhysicalStatus.AVAILABLE, 0.06),
    )
    sample_events = {
        "occupancy_observation": build_occupancy_event(
            producer_id=lot_producer_id,
            space_state=sample_state,
            boot_id=boot_id,
            sequence_number=1,
            calibration_version=cal_ver,
            model_version="sentry-4model-yolo-anchored-v3",
        ),
        "device_heartbeat": build_heartbeat_event(
            producer_id=lot_producer_id,
            boot_id=boot_id,
            lot_code=lot_code,
            sequence_number=1,
        ),
        "required_secrets_env": [token_primary, token_fallback],
    }
    sample_json = onboard_out / f"{ds_name}_sample_events.json"
    sample_json.write_text(json.dumps(sample_events, indent=2) + "\n", encoding="utf-8")

    return {
        "lot_code": lot_code,
        "camera_id": cam_id,
        "polygon_path": str(poly_path),
        "camera_yaml_path": str(yaml_path),
        "qa_overlay_path": str(qa_png),
        "sample_events_path": str(sample_json),
        "calibrated_spaces": len(spaces),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Onboard a new SENTRY parking lot or camera with zero code changes.")
    sub = ap.add_subparsers(dest="mode", required=True)

    p_lot = sub.add_parser("lot", help="Onboard a new parking lot from an SVG schematic + starter camera")
    p_lot.add_argument("--lot-code", required=True)
    p_lot.add_argument("--svg", required=True)
    p_lot.add_argument("--camera-id", required=True)
    p_lot.add_argument("--dataset-name", required=True)
    p_lot.add_argument("--sample-empty", required=True)
    p_lot.add_argument("--sample-vehicle", default="")
    p_lot.add_argument("--out-root", default=str(REPO_ROOT))

    p_cam = sub.add_parser("camera", help="Add a secondary/supplemental camera to an existing lot")
    p_cam.add_argument("--lot-code", required=True)
    p_cam.add_argument("--camera-id", required=True)
    p_cam.add_argument("--dataset-name", required=True)
    p_cam.add_argument("--sample-empty", required=True)
    p_cam.add_argument("--sample-vehicle", default="")
    p_cam.add_argument("--out-root", default=str(REPO_ROOT))

    args = ap.parse_args()
    summary = onboard_target(args)
    print(f"Onboarded {summary['lot_code']} / {summary['camera_id']} -> {summary['calibrated_spaces']} starter spaces (0 validation errors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
