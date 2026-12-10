#!/usr/bin/env python3
"""
scripts/calibrate_camera_polygons.py
====================================
Phase 2 Camera Geometry Calibration, Polygon Generator, Hand-Adjust Tool,
and Dual-Frame QA Overlay Renderer for the 10 BatSU CCTV cameras.

Usage:
  # Validate all 10 CCTV camera configs & coverage matrix
  PYTHONPATH=src python scripts/calibrate_camera_polygons.py validate

  # Render all 20 QA overlay PNGs (empty-parking + with-vehicle across 10 cameras)
  PYTHONPATH=src python scripts/calibrate_camera_polygons.py render-qa \
      --cctv-dir "../../CCTV CAMERAS/BatSU-Parking CCTV" \
      --out outputs/qa_overlays

  # Hand-adjust a slot polygon by pixel offset or explicit vertices and bump calibration_version
  PYTHONPATH=src python scripts/calibrate_camera_polygons.py adjust \
      --camera B2_CAMERA1 --slot R1 --dx 6 --dy -4
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from parking_occupancy.site_model import SiteModel, validate_cctv_polygon_file, validate_site_model  # noqa: E402

ZONE_BGR: dict[str, tuple[int, int, int]] = {
    "left": (237, 173, 115),    # #73aded
    "middle": (175, 225, 175),  # #cee6ce
    "right": (114, 167, 242),   # #f2a772
    "moto": (230, 108, 203),    # #cb6ce6
}


def undistort_pts(pts_px: np.ndarray, w: int, h: int, k1: float, k2: float, f_scale: float = 0.82) -> np.ndarray:
    """Map distorted image points -> undistorted pixel coordinates using radial model (k1, k2)."""
    if abs(k1) < 1e-7 and abs(k2) < 1e-7:
        return pts_px.astype(np.float64)
    fx = fy = float(w) * f_scale
    K = np.array([[fx, 0.0, w / 2.0], [0.0, fy, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, k2, 0.0, 0.0], dtype=np.float64)
    arr = np.asarray(pts_px, dtype=np.float64).reshape(-1, 1, 2)
    undist = cv2.undistortPoints(arr, K, dist, P=K)
    return undist[:, 0, :]


def distort_pts(pts_undist: np.ndarray, w: int, h: int, k1: float, k2: float, f_scale: float = 0.82) -> np.ndarray:
    """Project undistorted pixel coordinates -> distorted raw CCTV image pixels."""
    if abs(k1) < 1e-7 and abs(k2) < 1e-7:
        return pts_undist.astype(np.float64)
    fx = fy = float(w) * f_scale
    K = np.array([[fx, 0.0, w / 2.0], [0.0, fy, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, k2, 0.0, 0.0], dtype=np.float64)
    norm_x = (pts_undist[:, 0] - w / 2.0) / fx
    norm_y = (pts_undist[:, 1] - h / 2.0) / fy
    pts_3d = np.column_stack([norm_x, norm_y, np.ones(len(pts_undist), dtype=np.float64)])
    proj, _ = cv2.projectPoints(
        pts_3d,
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        K,
        dist,
    )
    return proj[:, 0, :]


def subdivide_row_corridor_persp(
    quad_distorted_px: list[list[float]],
    n_slots: int,
    w: int,
    h: int,
    k1: float = -0.14,
    k2: float = 0.02,
    depth_gamma: float = 1.0,
    shrink_u: float = 0.03,
    shrink_v: float = 0.02,
) -> list[list[list[float]]]:
    """
    Subdivide a 4-point row corridor quad [start_front, start_back, end_back, end_front]
    into `n_slots` individual bay polygons:
      1. Undistorts the 4 quad corners so straight ground lines are rectilinear
      2. Applies perspective foreshortening parameter `depth_gamma` along the row axis
      3. Re-projects each slot's 4 vertices back through radial distortion (k1, k2)
         into native distorted CCTV image coordinates.
    """
    quad_u = undistort_pts(np.array(quad_distorted_px, dtype=np.float64), w, h, k1, k2)
    sf, sb, eb, ef = quad_u[0], quad_u[1], quad_u[2], quad_u[3]

    # Automatic perspective foreshortening from near stall width vs far stall depth
    near_len = max(float(np.linalg.norm(sb - sf)), 1.0)
    far_len = max(float(np.linalg.norm(eb - ef)), 1.0)
    auto_gamma = float(np.clip(np.sqrt(near_len / far_len), 0.55, 2.2)) if depth_gamma <= 0 else depth_gamma

    ts_lin = np.linspace(0.0, 1.0, n_slots + 1)
    # Map s in [0, 1] via projective homographic spacing: t(s) = (g*s) / (1 + (g - 1)*s)
    g = auto_gamma
    ts = (g * ts_lin) / (1.0 + (g - 1.0) * ts_lin)

    polys_dist: list[list[list[float]]] = []
    for idx in range(n_slots):
        t0_raw, t1_raw = float(ts[idx]), float(ts[idx + 1])
        dt = t1_raw - t0_raw
        t0 = t0_raw + shrink_u * dt
        t1 = t1_raw - shrink_u * dt

        p_f0 = sf + t0 * (ef - sf)
        p_b0 = sb + t0 * (eb - sb)
        p_b1 = sb + t1 * (eb - sb)
        p_f1 = sf + t1 * (ef - sf)

        # Slight depth inset to avoid inter-row edge collision
        q0 = p_f0 + shrink_v * (p_b0 - p_f0)
        q1 = p_b0 - shrink_v * (p_b0 - p_f0)
        q2 = p_b1 - shrink_v * (p_b1 - p_f1)
        q3 = p_f1 + shrink_v * (p_b1 - p_f1)

        slot_u = np.array([q0, q1, q2, q3], dtype=np.float64)
        slot_d = distort_pts(slot_u, w, h, k1, k2)
        slot_d[:, 0] = np.clip(slot_d[:, 0], 2.0, w - 2.0)
        slot_d[:, 1] = np.clip(slot_d[:, 1], 2.0, h - 2.0)
        polys_dist.append([[round(float(px), 1), round(float(py), 1)] for px, py in slot_d])

    return polys_dist


def apply_privacy_blur(img: np.ndarray, blur_boxes: list[list[int]] | None = None) -> np.ndarray:
    """Apply Gaussian blur to any configured plate/face regions before saving QA artifacts."""
    out = img.copy()
    if not blur_boxes:
        return out
    h, w = out.shape[:2]
    for bx in blur_boxes:
        x0, y0, x1, y1 = [int(v) for v in bx]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 > x0 + 2 and y1 > y0 + 2:
            out[y0:y1, x0:x1] = cv2.GaussianBlur(out[y0:y1, x0:x1], (31, 31), 11)
    return out


def render_camera_qa_overlay(
    img_bgr: np.ndarray,
    poly_data: dict[str, Any],
    split_label: str,
) -> np.ndarray:
    """Render QA overlay with valid mask, OSD masks, vegetation masks, and primary/secondary slot polygons."""
    vis = apply_privacy_blur(img_bgr, poly_data.get("qa_privacy_blurs", {}).get(split_label, []))
    h, w = vis.shape[:2]

    # 1. Dim outside valid_mask_polygon slightly to show fisheye vignette boundary
    valid_pts = np.array(poly_data["valid_mask_polygon"], dtype=np.int32)
    vmask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(vmask, [valid_pts], 255)
    dark = (vis * 0.45).astype(np.uint8)
    vis = np.where(vmask[..., None] > 0, vis, dark)
    cv2.polylines(vis, [valid_pts], True, (80, 235, 120), 2, cv2.LINE_AA)

    # 2. Draw vegetation ignore masks (if any) in translucent teal
    for veg in poly_data.get("vegetation_ignore_polygons", []):
        vpts = np.array(veg["polygon_px"], dtype=np.int32)
        ov = vis.copy()
        cv2.fillPoly(ov, [vpts], (140, 160, 40))
        vis = cv2.addWeighted(ov, 0.22, vis, 0.78, 0)
        cv2.polylines(vis, [vpts], True, (180, 220, 70), 1, cv2.LINE_AA)

    # 3. Draw OSD ignore masks (top timestamp + bottom counter + camera label)
    for obx in poly_data.get("osd_mask_boxes", []):
        x0, y0, x1, y1 = [int(round(v)) for v in obx["bbox_px"]]
        ov = vis.copy()
        cv2.rectangle(ov, (x0, y0), (x1, y1), (20, 95, 165), -1)
        vis = cv2.addWeighted(ov, 0.35, vis, 0.65, 0)
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 190, 255), 1, cv2.LINE_AA)
        cv2.putText(
            vis,
            f"OSD_MASK:{obx.get('role','osd')}",
            (x0 + 6, max(16, y0 + 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (140, 235, 255),
            1,
            cv2.LINE_AA,
        )

    # 4. Draw calibrated parking slot polygons
    spaces = poly_data.get("spaces", [])
    n_primary = 0
    n_secondary = 0
    for sp in spaces:
        pts = np.array(sp["polygon_px"], dtype=np.int32)
        role = sp.get("ownership_role", "primary")
        if role == "primary":
            n_primary += 1
        else:
            n_secondary += 1
        fill_col = ZONE_BGR.get(sp.get("zone", "left"), (200, 200, 200))
        ov = vis.copy()
        cv2.fillPoly(ov, [pts], fill_col)
        alpha = 0.30 if role == "primary" else 0.16
        vis = cv2.addWeighted(ov, alpha, vis, 1.0 - alpha, 0)

        edge_col = (0, 235, 255) if role == "primary" else (235, 210, 90)
        thickness = 2 if role == "primary" else 1
        cv2.polylines(vis, [pts], True, edge_col, thickness, cv2.LINE_AA)

    # 5. Draw crisp centered slot labels
    for sp in spaces:
        pts = np.array(sp["polygon_px"], dtype=np.float64)
        cx, cy = int(round(pts[:, 0].mean())), int(round(pts[:, 1].mean()))
        sid = sp.get("slot_number", "")
        pwd = " PWD" if sp.get("is_pwd") else ""
        sec_tag = "*" if sp.get("ownership_role") != "primary" else ""
        lbl = f"{sid}{sec_tag}{pwd}"
        scale = 0.44 if sp.get("compatibility") != "motorcycle_only" else 0.35
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        tx = int(np.clip(cx - tw // 2, 4, w - tw - 6))
        ty = int(np.clip(cy + th // 2, th + 6, h - 8))
        bg = (16, 22, 36) if sp.get("ownership_role") == "primary" else (42, 48, 58)
        cv2.rectangle(vis, (tx - 3, ty - th - 3), (tx + tw + 3, ty + 3), bg, -1)
        fg = (255, 255, 255) if sp.get("ownership_role") == "primary" else (190, 235, 255)
        cv2.putText(vis, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA)

    # 6. Header telemetry banner (placed at top-right so top-left OSD mask remains clearly visible)
    cam_ds = poly_data.get("dataset_camera", poly_data.get("camera_id"))
    cal_ver = poly_data.get("calibration_version", "v1")
    ld = poly_data.get("lens_distortion", {})
    hdr1 = f"{cam_ds} ({poly_data['camera_id']}) | {split_label} | {w}x{h}"
    hdr2 = f"cal={cal_ver} | k1={ld.get('k1',0):.2f}, k2={ld.get('k2',0):.2f} | Primary={n_primary}  Secondary(*)={n_secondary}"
    bx0 = max(600, w - 890)
    cv2.rectangle(vis, (bx0, 10), (w - 12, 66), (12, 18, 30), -1)
    cv2.rectangle(vis, (bx0, 10), (w - 12, 66), (56, 189, 248), 2)
    cv2.putText(vis, hdr1, (bx0 + 12, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 248, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, hdr2, (bx0 + 12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (125, 230, 190), 1, cv2.LINE_AA)
    return vis


def _bump_cal_version(ver: str) -> str:
    m = re.search(r"-r(\d+)$", ver)
    if m:
        return ver[: m.start()] + f"-r{int(m.group(1)) + 1}"
    return ver + "-r1"


def cmd_adjust(args: argparse.Namespace) -> int:
    site = SiteModel.load(REPO_ROOT)
    cam = site.cameras_by_dataset.get(args.camera) or site.cameras_by_id.get(args.camera)
    if cam is None:
        raise SystemExit(f"Unknown camera '{args.camera}'")
    ppath = REPO_ROOT / cam.polygon_config
    data = json.loads(ppath.read_text(encoding="utf-8"))
    target = next((s for s in data["spaces"] if s.get("slot_number") == args.slot), None)
    if target is None:
        raise SystemExit(f"Slot '{args.slot}' not found in {ppath}")

    if args.set_poly:
        new_pts = json.loads(args.set_poly)
        if len(new_pts) < 3:
            raise SystemExit("--set-poly requires at least 3 [x, y] vertices")
        target["polygon_px"] = [[round(float(x), 1), round(float(y), 1)] for x, y in new_pts]
    else:
        w, h = data["reference_resolution"]
        shifted = []
        for px, py in target["polygon_px"]:
            nx = round(float(np.clip(px + args.dx, 2.0, w - 2.0)), 1)
            ny = round(float(np.clip(py + args.dy, 2.0, h - 2.0)), 1)
            shifted.append([nx, ny])
        target["polygon_px"] = shifted

    if args.bump_version:
        data["calibration_version"] = _bump_cal_version(str(data["calibration_version"]))

    ppath.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    errs = validate_cctv_polygon_file(ppath)
    if errs:
        print("VALIDATION WARNINGS/ERRORS:", errs)
        return 1
    print(f"Adjusted {cam.dataset_name} [{args.slot}] -> {ppath} (calibration_version={data['calibration_version']})")
    return 0


def cmd_render_qa(args: argparse.Namespace) -> int:
    site = SiteModel.load(REPO_ROOT)
    cctv_dir = Path(args.cctv_dir).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for ds_name, cam in sorted(site.cameras_by_dataset.items()):
        ppath = REPO_ROOT / cam.polygon_config
        poly_data = json.loads(ppath.read_text(encoding="utf-8"))
        for split_folder, tag in (("empty-parking", "empty"), ("with-vehicle", "vehicle")):
            img_p = cctv_dir / split_folder / f"{ds_name}.jpeg"
            img = cv2.imread(str(img_p))
            if img is None:
                raise FileNotFoundError(f"Missing CCTV frame: {img_p}")
            ov = render_camera_qa_overlay(img, poly_data, split_folder)
            out_file = out_dir / f"{ds_name}_{tag}_qa.png"
            cv2.imwrite(str(out_file), ov)
            written += 1
    print(f"Rendered {written} QA overlay PNGs into {out_dir}")
    return 0


def cmd_validate(_args: argparse.Namespace) -> int:
    errs = validate_site_model(REPO_ROOT)
    if errs:
        for e in errs:
            print("ERROR:", e)
        return 1
    print("SITE MODEL & 10-CAMERA GEOMETRY VALIDATION PASSED (0 errors).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate, validate, hand-adjust, and render QA overlays for CCTV cameras.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("validate", help="Validate site registry, lot inventories, coverage matrix, and all 10 polygon files")

    p_qa = sub.add_parser("render-qa", help="Render QA overlay PNGs on both empty-parking and with-vehicle frames")
    p_qa.add_argument("--cctv-dir", default=str(REPO_ROOT.parent.parent / "CCTV CAMERAS" / "BatSU-Parking CCTV"))
    p_qa.add_argument("--out", default=str(REPO_ROOT / "outputs" / "qa_overlays"))

    p_adj = sub.add_parser("adjust", help="Hand-adjust a slot polygon in distorted CCTV coordinates")
    p_adj.add_argument("--camera", required=True, help="Dataset camera name (e.g. B2_CAMERA1) or camera_id")
    p_adj.add_argument("--slot", required=True, help="Slot ID (e.g. L1, R5, M3)")
    p_adj.add_argument("--dx", type=float, default=0.0, help="Horizontal pixel shift")
    p_adj.add_argument("--dy", type=float, default=0.0, help="Vertical pixel shift")
    p_adj.add_argument("--set-poly", default="", help="JSON list of [x, y] vertices overriding polygon_px")
    p_adj.add_argument("--bump-version", action="store_true", help="Increment -rN suffix on calibration_version")

    args = ap.parse_args()
    if args.cmd == "validate":
        return cmd_validate(args)
    if args.cmd == "render-qa":
        return cmd_render_qa(args)
    if args.cmd == "adjust":
        return cmd_adjust(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
