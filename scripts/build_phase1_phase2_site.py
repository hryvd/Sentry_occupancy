#!/usr/bin/env python3
"""
scripts/build_phase1_phase2_site.py
===================================
Deterministic generator for Phase 1 (Multi-camera site model & 127-slot coverage matrix)
and Phase 2 (Per-camera lens/mask/homography/polygon configs for all 10 BatSU CCTV cameras).

Leaves existing `configs/cameras/area_b1..b4.yaml` and `configs/polygons/area_b1..b4.json`
100% untouched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from shapely.geometry import Polygon as ShapelyPolygon

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from calibrate_camera_polygons import subdivide_row_corridor_persp  # noqa: E402
from parking_occupancy.svg_parser import LOT_TO_SVG_FILE, SchematicSlot, parse_sentry_svg  # noqa: E402


# Valid non-vignette image polygons per camera (verified against 1920x1200 / 1920x1080 fisheye frames)
VALID_MASK_STD_1200 = [
    [135, 18], [1785, 18], [1895, 250], [1912, 600],
    [1890, 960], [1795, 1182], [125, 1182], [22, 955],
    [10, 600], [28, 250],
]
VALID_MASK_B2_CAM2_1080 = [
    [115, 16], [1795, 16], [1902, 235], [1914, 540],
    [1892, 885], [1810, 1066], [105, 1066], [18, 885],
    [8, 540], [24, 235],
]

# Per-camera OSD boxes: top timestamp + bottom parkingNum counter + camera label
OSD_STD_1200 = [
    {"role": "timestamp", "bbox_px": [30, 14, 595, 62]},
    {"role": "counter_band", "bbox_px": [0, 1066, 1190, 1126]},
    {"role": "camera_label", "bbox_px": [1380, 1066, 1650, 1126]},
]
OSD_B2_CAM2_1080 = [
    {"role": "timestamp", "bbox_px": [30, 14, 595, 62]},
    {"role": "counter_band", "bbox_px": [0, 950, 1185, 1006]},
    {"role": "camera_label", "bbox_px": [1380, 892, 1665, 948]},
]
OSD_B4_CAM1_1200 = [
    {"role": "timestamp", "bbox_px": [30, 14, 595, 62]},
    {"role": "counter_band", "bbox_px": [0, 938, 1020, 992]},
    {"role": "camera_label", "bbox_px": [1395, 872, 1620, 916]},
]


def _fit_safe_polygon(
    pts: list[list[float]],
    valid_poly: ShapelyPolygon,
    w: int,
    h: int,
) -> list[list[float]]:
    """Clip polygon cleanly inside valid_mask_polygon if any corner brushes the vignette."""
    sp = ShapelyPolygon(pts)
    if not sp.is_valid:
        sp = sp.buffer(0)
    inter = sp.intersection(valid_poly.buffer(-3.0))
    if inter.geom_type == "MultiPolygon":
        inter = max(inter.geoms, key=lambda g: g.area)
    if inter.area >= 0.70 * sp.area and inter.area >= 140.0:
        min_rect = inter.minimum_rotated_rectangle
        if min_rect.area > 0 and inter.intersection(valid_poly).area / min_rect.area >= 0.90:
            coords = list(min_rect.exterior.coords)[:-1]
            return [
                [round(float(np.clip(x, 4.0, w - 4.0)), 1), round(float(np.clip(y, 4.0, h - 4.0)), 1)]
                for x, y in coords
            ]
        hull = inter.convex_hull
        coords = list(hull.exterior.coords)[:-1]
        return [
            [round(float(np.clip(x, 4.0, w - 4.0)), 1), round(float(np.clip(y, 4.0, h - 4.0)), 1)]
            for x, y in coords
        ]
    return pts


def project_svg_corridor_to_camera(
    svg_slots_map: dict[str, SchematicSlot],
    slot_ids: list[str],
    quad_px: list[list[float]],
    depth_gamma: float = 1.0,
    inset_frac: float = 0.03,
) -> list[list[list[float]]]:
    """
    Use the canonical SVG schematic (`1..4.svg`) as the exact geometric reference for a corridor:
    computes normalized slot start/end intervals directly from each slot's `svg_bbox` along the
    corridor's primary axis, and projects them into the camera image via true 2D projective
    homography (`cv2.getPerspectiveTransform`) onto `quad_px = [start_front, start_back, end_back, end_front]`.
    """
    n = len(slot_ids)
    if n == 0:
        return []
    # Measure exact SVG spacing along the vertical axis of the column in 1..4.svg
    bboxes = [svg_slots_map[sid].svg_bbox for sid in slot_ids]
    y_mins = [b[1] for b in bboxes]
    y_maxs = [b[3] for b in bboxes]
    # Detect whether slot_ids run bottom->top (descending SVG y) or top->bottom (ascending SVG y)
    if n >= 2 and (y_mins[0] + y_maxs[0]) > (y_mins[-1] + y_maxs[-1]):
        # Ascending slot number (e.g. L1 -> L10): start is max SVG y, end is min SVG y
        span_start = max(y_maxs)
        span_end = min(y_mins)
        total_span = max(span_start - span_end, 1e-6)
        intervals = [
            ((span_start - b[3]) / total_span, (span_start - b[1]) / total_span)
            for b in bboxes
        ]
    else:
        # Descending slot number (e.g. L10 -> L1): start is min SVG y, end is max SVG y
        span_start = min(y_mins)
        span_end = max(y_maxs)
        total_span = max(span_end - span_start, 1e-6)
        intervals = [
            ((b[1] - span_start) / total_span, (b[3] - span_start) / total_span)
            for b in bboxes
        ]

    # Unit square [u in 0..1 along row, v in 0..1 front->back] -> quad_px via exact homography
    unit_src = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    cam_dst = np.array(quad_px, dtype=np.float32)
    H_u2c = cv2.getPerspectiveTransform(unit_src, cam_dst)

    out_polys: list[list[list[float]]] = []
    for u0_raw, u1_raw in intervals:
        du = max(u1_raw - u0_raw, 1e-4)
        u0 = max(0.0, min(1.0, u0_raw + inset_frac * du))
        u1 = max(0.0, min(1.0, u1_raw - inset_frac * du))
        # Apply gentle perspective depth_gamma curve for fisheye radial compression along row
        u0_g = float(u0 ** depth_gamma)
        u1_g = float(u1 ** depth_gamma)
        uv_pts = np.array([[[u0_g, 0.0], [u0_g, 1.0], [u1_g, 1.0], [u1_g, 0.0]]], dtype=np.float64)
        proj = cv2.perspectiveTransform(uv_pts, H_u2c)[0]
        out_polys.append([[round(float(x), 1), round(float(y), 1)] for x, y in proj])
    return out_polys


def build_camera_specs() -> list[dict[str, Any]]:
    """
    True SVG-referenced, physically verified geometry definitions for all 10 BatSU CCTV cameras.
    Every Left (`L`), Middle (`M`), Right (`R`), and Moto (`M`) corridor matches `1..4.svg` 1-to-1.
    Row corridors use `quad = [start_front, start_back, end_back, end_front]` in native CCTV pixels.
    """
    return [
        # =====================================================================
        # LOT B1 — COLLEGE OF ENGINEERING TECHNOLOGY (4 cameras, 50 SVG slots)
        # 4.svg: L1..L5 (left wall), L6..L13 | L14..L21 (left-center island),
        #        R1..R6 | R7..R12 (right-center island), R13..R19 (right wall), M1..M10 (top-right moto)
        # =====================================================================
        {
            "dataset_name": "B1_CAMERA1",
            "camera_id": "cam-area-b1-01",
            "producer_id": "occupancy-area-b1-01",
            "lot_level_producer_id": "occupancy-area-b1-01",
            "lot_code": "B1",
            "resolution": [1920, 1200],
            "calibration_version": "cctv-b1-cam01-v2",
            "token_env_primary": "SENTRY_DEVICE_TOKEN_B1_01",
            "token_env_fallback": "SENTRY_DEVICE_TOKEN_B1",
            "osd_reported_capacity": 8,
            "osd_label": "Camera 01",
            "k1": -0.15,
            "k2": 0.02,
            "valid_mask": VALID_MASK_STD_1200,
            "osd_masks": OSD_STD_1200,
            "vegetation_masks": [
                {"id": "right_foliage", "polygon_px": [[1620, 650], [1890, 650], [1790, 1180], [1480, 1180]]}
            ],
            "qa_privacy_blurs": {
                "with-vehicle": [[45, 580, 350, 960], [790, 480, 1120, 640]]
            },
            "corridors": [
                # Center-right island front face: 6 exact wheel-stop bays R1..R6 (Innova, black Wigo, yellow Wigo, black Xpander, yellow Hyundai, orange car)
                {"slots": ["R1", "R2", "R3", "R4", "R5", "R6"], "role": "primary", "vis": 0.93,
                 "quad": [[460, 560], [610, 355], [1540, 260], [1465, 435]], "gamma": 1.18},
                # Center-right island back face: R7..R12 (white Fortuner, silver car, dark SUVs behind wheel-stops)
                {"slots": ["R7", "R8", "R9", "R10", "R11", "R12"], "role": "primary", "vis": 0.86,
                 "quad": [[565, 315], [645, 200], [1415, 195], [1365, 265]], "gamma": 1.08},
            ],
            "explicit_slots": [],
        },
        {
            "dataset_name": "B1_CAMERA2",
            "camera_id": "cam-area-b1-02",
            "producer_id": "occupancy-area-b1-02",
            "lot_level_producer_id": "occupancy-area-b1-01",
            "lot_code": "B1",
            "resolution": [1920, 1200],
            "calibration_version": "cctv-b1-cam02-v2",
            "token_env_primary": "SENTRY_DEVICE_TOKEN_B1_02",
            "token_env_fallback": "SENTRY_DEVICE_TOKEN_B1",
            "osd_reported_capacity": 5,
            "osd_label": "Camera 01",
            "k1": -0.16,
            "k2": 0.02,
            "valid_mask": VALID_MASK_STD_1200,
            "osd_masks": OSD_STD_1200,
            "vegetation_masks": [],
            "qa_privacy_blurs": {
                "with-vehicle": [[1150, 380, 1340, 495], [560, 180, 740, 290]]
            },
            "corridors": [
                # Exact 5 foreground painted bays along left wall = L1..L5 (matches parkingNum: 5 on OSD!)
                {"slots": ["L1", "L2", "L3", "L4", "L5"], "role": "primary", "vis": 0.95,
                 "quad": [[45, 765], [325, 445], [1745, 785], [1565, 1055]], "gamma": 0.86},
                # Opposite left-center island bays L6..L10 (black Wigo, yellow Wigo, black Xpander, silver Innova, white car)
                {"slots": ["L6", "L7", "L8", "L9", "L10"], "role": "primary", "vis": 0.88,
                 "quad": [[400, 345], [475, 165], [1165, 125], [1105, 325]], "gamma": 1.05},
                # Right side bays L11..L13 (yellow Hyundai, grey car, orange/blue cars on right)
                {"slots": ["L11", "L12", "L13"], "role": "primary", "vis": 0.86,
                 "quad": [[1145, 455], [1235, 205], [1795, 365], [1745, 725]], "gamma": 0.95},
            ],
            "explicit_slots": [],
        },
        {
            "dataset_name": "B1_CAMERA3",
            "camera_id": "cam-area-b1-03",
            "producer_id": "occupancy-area-b1-03",
            "lot_level_producer_id": "occupancy-area-b1-01",
            "lot_code": "B1",
            "resolution": [1920, 1200],
            "calibration_version": "cctv-b1-cam03-v2",
            "token_env_primary": "SENTRY_DEVICE_TOKEN_B1_03",
            "token_env_fallback": "SENTRY_DEVICE_TOKEN_B1",
            "osd_reported_capacity": 11,
            "osd_label": "Camera 01",
            "k1": -0.15,
            "k2": 0.02,
            "valid_mask": VALID_MASK_STD_1200,
            "osd_masks": OSD_STD_1200,
            "vegetation_masks": [],
            "qa_privacy_blurs": {},
            "corridors": [
                # Left wheel-stop front row (6 painted bays, wheelchair at L14 -> far end L19 where night car D1 sits)
                {"slots": ["L14", "L15", "L16", "L17", "L18", "L19"], "role": "primary", "vis": 0.93,
                 "quad": [[175, 815], [75, 555], [1025, 175], [1205, 295]], "gamma": 1.25},
                # Back side of island behind wheel-stops L20..L21 (where night car D2 sits at x=375..500, y=185..275)
                {"slots": ["L20", "L21"], "role": "primary", "vis": 0.85,
                 "quad": [[135, 365], [65, 265], [635, 145], [755, 215]], "gamma": 1.05},
                # Opposite side across drain grate: R1..R4 secondary (matches 4 right painted stalls; 6+2+3=11)
                {"slots": ["R1", "R2", "R3", "R4"], "role": "secondary", "vis": 0.78,
                 "quad": [[1215, 925], [1825, 1025], [1875, 435], [1495, 385]], "gamma": 1.12},
            ],
            "explicit_slots": [],
        },
        {
            "dataset_name": "B1_CAMERA4",
            "camera_id": "cam-area-b1-04",
            "producer_id": "occupancy-area-b1-04",
            "lot_level_producer_id": "occupancy-area-b1-01",
            "lot_code": "B1",
            "resolution": [1920, 1200],
            "calibration_version": "cctv-b1-cam04-v2",
            "token_env_primary": "SENTRY_DEVICE_TOKEN_B1_04",
            "token_env_fallback": "SENTRY_DEVICE_TOKEN_B1",
            "osd_reported_capacity": 12,
            "osd_label": "Camera 01",
            "k1": -0.17,
            "k2": 0.025,
            "valid_mask": VALID_MASK_STD_1200,
            "osd_masks": OSD_STD_1200,
            "vegetation_masks": [],
            "qa_privacy_blurs": {
                "empty-parking": [[620, 195, 760, 265], [1160, 185, 1650, 285]],
                "with-vehicle": [[630, 165, 1720, 315]],
            },
            "corridors": [
                # Foreground 5 painted perpendicular car bays across drain grate (secondary overlap with R7..R11)
                {"slots": ["R7", "R8", "R9", "R10", "R11"], "role": "secondary", "vis": 0.82,
                 "quad": [[35, 1055], [195, 535], [1815, 485], [1885, 1055]], "gamma": 0.98},
                # Upper-center/right wall row R13..R17 (white sedan, white Vios, grey Wigo, black van, white HiAce)
                {"slots": ["R13", "R14", "R15", "R16", "R17"], "role": "primary", "vis": 0.91,
                 "quad": [[615, 255], [635, 75], [1515, 35], [1505, 245]], "gamma": 1.00},
                # Far-right angled wall bays R18..R19 (white HiAce + corner stall)
                {"slots": ["R18", "R19"], "role": "primary", "vis": 0.87,
                 "quad": [[1535, 345], [1565, 115], [1870, 185], [1845, 375]], "gamma": 0.96},
                # Upper-left diagonal curb: M1..M8 visible motorcycle bays (M9..M10 beyond left fisheye cutoff)
                {"slots": ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"], "role": "primary", "vis": 0.86,
                 "quad": [[75, 465], [55, 325], [755, 165], [775, 305]], "gamma": 0.95},
            ],
            "explicit_slots": [],
        },

        # =====================================================================
        # LOT B2 — STEER HUB PARKING AREA (2 cameras, 27 SVG slots — 1.svg)
        # 1.svg: LEFT = building black/yellow curb (L1..L11),
        #        MIDDLE = center parallel aisle (M1..M5),
        #        RIGHT = green hedge wall (R1..R11).
        # =====================================================================
        {
            "dataset_name": "B2_CAMERA1",
            "camera_id": "cam-area-b2-01",
            "producer_id": "occupancy-area-b2-01",
            "lot_level_producer_id": "occupancy-area-b2-01",
            "lot_code": "B2",
            "resolution": [1920, 1200],
            "calibration_version": "cctv-b2-cam01-v2",
            "token_env_primary": "SENTRY_DEVICE_TOKEN_B2_01",
            "token_env_fallback": "SENTRY_DEVICE_TOKEN_B2",
            "osd_reported_capacity": 12,
            "osd_label": "Camera 01",
            "k1": -0.16,
            "k2": 0.02,
            "valid_mask": VALID_MASK_STD_1200,
            "osd_masks": OSD_STD_1200,
            "vegetation_masks": [],
            "qa_privacy_blurs": {
                "with-vehicle": [[480, 125, 620, 240], [690, 95, 1180, 195]]
            },
            "corridors": [
                # ENTIRE TOP BLACK-AND-YELLOW CURB = ALL LEFT BAYS L1..L10 (NEVER mixed with R!)
                # L1 (grey boxy), L2 (red MPV), L3 (EMPTY), L4 (black City), L5 (maroon), L6 (black), L7 (white Brio), L8 (silver Vios), L9 (black), L10 (dark/visor)
                {"slots": ["L1", "L2", "L3", "L4", "L5"], "role": "primary", "vis": 0.92,
                 "quad": [[315, 340], [285, 195], [1000, 38], [1015, 165]], "gamma": 1.10},
                {"slots": ["L6", "L7", "L8", "L9", "L10"], "role": "secondary", "vis": 0.78,
                 "quad": [[1020, 155], [1010, 32], [1415, 18], [1425, 102]], "gamma": 1.05},
            ],
            "explicit_slots": [
                # CENTER PARALLEL AISLE = M1..M4 (exact YOLO-aligned parallel vehicles in middle courtyard!)
                {"slot_id": "M1", "role": "primary", "vis": 0.95,
                 "polygon_px": [[600, 255], [995, 225], [1005, 465], [605, 480]]},
                {"slot_id": "M2", "role": "primary", "vis": 0.93,
                 "polygon_px": [[1135, 165], [1425, 155], [1425, 335], [1135, 340]]},
                {"slot_id": "M3", "role": "secondary", "vis": 0.80,
                 "polygon_px": [[1435, 120], [1605, 115], [1605, 255], [1435, 255]]},
                {"slot_id": "M4", "role": "secondary", "vis": 0.74,
                 "polygon_px": [[1580, 120], [1705, 120], [1705, 220], [1580, 220]]},

                # ENTIRE BOTTOM/RIGHT GREEN-HEDGE WALL = ALL RIGHT BAYS R1..R7 (exact 1:1 with cars & painted stalls!)
                # R1 (yellow hatch), R2 (EMPTY gap), R3 (orange hatch), R4 (dark grey hatch), R5 (ONE whole bay for silver HiAce van!), R6 (orange sedan), R7 (silver MPV)
                {"slot_id": "R1", "role": "primary", "vis": 0.91,
                 "polygon_px": [[345, 845], [645, 815], [695, 1060], [365, 1060]]},
                {"slot_id": "R2", "role": "primary", "vis": 0.90,
                 "polygon_px": [[655, 805], [875, 765], [965, 1055], [715, 1060]]},
                {"slot_id": "R3", "role": "primary", "vis": 0.94,
                 "polygon_px": [[870, 755], [1155, 685], [1375, 1055], [1010, 1060]]},
                {"slot_id": "R4", "role": "primary", "vis": 0.95,
                 "polygon_px": [[1125, 645], [1355, 535], [1655, 875], [1420, 1045]]},
                {"slot_id": "R5", "role": "primary", "vis": 0.95,
                 "polygon_px": [[1365, 505], [1565, 370], [1875, 645], [1705, 865]]},
                {"slot_id": "R6", "role": "secondary", "vis": 0.76,
                 "polygon_px": [[1605, 365], [1755, 325], [1890, 495], [1780, 565]]},
                {"slot_id": "R7", "role": "secondary", "vis": 0.72,
                 "polygon_px": [[1655, 295], [1805, 275], [1900, 395], [1815, 445]]},
            ],
        },
        {
            "dataset_name": "B2_CAMERA2",
            "camera_id": "cam-area-b2-02",
            "producer_id": "occupancy-area-b2-02",
            "lot_level_producer_id": "occupancy-area-b2-01",
            "lot_code": "B2",
            "resolution": [1920, 1080],
            "calibration_version": "cctv-b2-cam02-v2",
            "token_env_primary": "SENTRY_DEVICE_TOKEN_B2_02",
            "token_env_fallback": "SENTRY_DEVICE_TOKEN_B2",
            "osd_reported_capacity": 9,
            "osd_label": "Steer Hub 1",
            "k1": -0.15,
            "k2": 0.02,
            "valid_mask": VALID_MASK_B2_CAM2_1080,
            "osd_masks": OSD_B2_CAM2_1080,
            "vegetation_masks": [],
            "qa_privacy_blurs": {
                "with-vehicle": [[1180, 155, 1690, 315], [1720, 230, 1860, 360]]
            },
            "corridors": [
                # ENTIRE TOP BLACK-AND-YELLOW BUILDING CURB = ALL LEFT BAYS L1..L11!
                {"slots": ["L1", "L2", "L3", "L4", "L5"], "role": "secondary", "vis": 0.74,
                 "quad": [[615, 82], [600, 18], [1125, 48], [1085, 145]], "gamma": 1.00},
                {"slots": ["L6", "L7", "L8", "L9", "L10", "L11"], "role": "primary", "vis": 0.92,
                 "quad": [[1095, 155], [1135, 52], [1845, 265], [1725, 405]], "gamma": 0.96},
            ],
            "explicit_slots": [
                # CENTER PARALLEL AISLE = M1..M5 (exact same 4 cars + M5 bottom-right dark car!)
                {"slot_id": "M1", "role": "secondary", "vis": 0.76,
                 "polygon_px": [[505, 78], [675, 82], [665, 195], [495, 185]]},
                {"slot_id": "M2", "role": "secondary", "vis": 0.85,
                 "polygon_px": [[685, 125], [965, 155], [935, 295], [665, 260]]},
                {"slot_id": "M3", "role": "primary", "vis": 0.95,
                 "polygon_px": [[1065, 215], [1445, 275], [1395, 470], [1035, 400]]},
                {"slot_id": "M4", "role": "primary", "vis": 0.95,
                 "polygon_px": [[1495, 375], [1825, 455], [1790, 655], [1470, 565]]},
                {"slot_id": "M5", "role": "primary", "vis": 0.88,
                 "polygon_px": [[1555, 895], [1805, 895], [1815, 1055], [1545, 1055]]},

                # ENTIRE LEFT GREEN-HEDGE WALL = ALL RIGHT BAYS R5..R10 (R11 cone dead-zone explicitly uncovered/unknown!)
                {"slot_id": "R5", "role": "secondary", "vis": 0.80,
                 "polygon_px": [[105, 245], [440, 205], [465, 355], [125, 425]]},
                {"slot_id": "R6", "role": "primary", "vis": 0.90,
                 "polygon_px": [[175, 355], [515, 295], [545, 435], [205, 515]]},
                {"slot_id": "R7", "role": "primary", "vis": 0.94,
                 "polygon_px": [[225, 435], [675, 350], [715, 555], [265, 695]]},
                {"slot_id": "R8", "role": "primary", "vis": 0.95,
                 "polygon_px": [[345, 585], [855, 460], [905, 715], [395, 885]]},
                {"slot_id": "R9", "role": "primary", "vis": 0.94,
                 "polygon_px": [[585, 735], [1195, 625], [1255, 935], [645, 945]]},
                {"slot_id": "R10", "role": "primary", "vis": 0.89,
                 "polygon_px": [[1195, 745], [1425, 745], [1465, 945], [1235, 945]]},
            ],
        },

        # =====================================================================
        # LOT B3 — SPARTA GYM PARKING AREA (2 cameras, 23 SVG slots — 2.svg)
        # 2.svg: LEFT = covered walkway (L1..L10, L10 PWD at Sparta Gym end),
        #        MIDDLE = center parallel (M1..M4),
        #        RIGHT = drain grate wheel-stops (R1..R9, R9 at Sparta Gym end).
        # =====================================================================
        {
            "dataset_name": "B3_CAMERA1",
            "camera_id": "cam-area-b3-01",
            "producer_id": "occupancy-area-b3-01",
            "lot_level_producer_id": "occupancy-area-b3-01",
            "lot_code": "B3",
            "resolution": [1920, 1200],
            "calibration_version": "cctv-b3-cam01-v2",
            "token_env_primary": "SENTRY_DEVICE_TOKEN_B3_01",
            "token_env_fallback": "SENTRY_DEVICE_TOKEN_B3",
            "osd_reported_capacity": 13,
            "osd_label": "Camera 01",
            "k1": -0.16,
            "k2": 0.02,
            "valid_mask": VALID_MASK_STD_1200,
            "osd_masks": OSD_STD_1200,
            "vegetation_masks": [],
            "qa_privacy_blurs": {
                "with-vehicle": [[65, 320, 310, 470], [490, 95, 790, 200], [1160, 760, 1450, 920]]
            },
            "corridors": [
                # Left covered walkway: L9..L4 (white SUV, maroon SUV, silver sedan, white hatch, red car, silver SUV)
                {"slots": ["L9", "L8", "L7", "L6", "L5", "L4"], "role": "primary", "vis": 0.90,
                 "quad": [[225, 385], [215, 205], [1145, 22], [1165, 145]], "gamma": 1.15},
                # Foreground right drain-grate wheel-stops: R9..R6 (pickup, orange hatch, red Wigo, white Fortuner)
                {"slots": ["R9", "R8", "R7", "R6"], "role": "primary", "vis": 0.95,
                 "quad": [[75, 1055], [75, 625], [1465, 285], [1765, 745]], "gamma": 1.15},
                # Far-right drain-grate overlap: R5..R3
                {"slots": ["R5", "R4", "R3"], "role": "secondary", "vis": 0.74,
                 "quad": [[1775, 565], [1515, 285], [1725, 195], [1865, 365]], "gamma": 1.00},
            ],
            "explicit_slots": [
                # Accessible PWD bay L10 (Sparta Gym end of covered walkway)
                {"slot_id": "L10", "role": "primary", "vis": 0.93,
                 "polygon_px": [[95, 305], [210, 275], [215, 455], [100, 465]]},
                # Middle parallel bays M4 (white Camry), M3 (cyan Civic), M2 (dark Mirage), M1 (brown Vios)
                {"slot_id": "M4", "role": "primary", "vis": 0.95,
                 "polygon_px": [[255, 325], [695, 255], [725, 475], [265, 555]]},
                {"slot_id": "M3", "role": "primary", "vis": 0.94,
                 "polygon_px": [[785, 185], [1115, 145], [1135, 320], [790, 340]]},
                {"slot_id": "M2", "role": "secondary", "vis": 0.85,
                 "polygon_px": [[1145, 105], [1345, 90], [1355, 225], [1155, 235]]},
                {"slot_id": "M1", "role": "secondary", "vis": 0.76,
                 "polygon_px": [[1355, 88], [1505, 82], [1510, 195], [1365, 200]]},
            ],
        },
        {
            "dataset_name": "B3_CAMERA2",
            "camera_id": "cam-area-b3-02",
            "producer_id": "occupancy-area-b3-02",
            "lot_level_producer_id": "occupancy-area-b3-01",
            "lot_code": "B3",
            "resolution": [1920, 1200],
            "calibration_version": "cctv-b3-cam02-v2",
            "token_env_primary": "SENTRY_DEVICE_TOKEN_B3_02",
            "token_env_fallback": "SENTRY_DEVICE_TOKEN_B3",
            "osd_reported_capacity": 10,
            "osd_label": "Camera 01",
            "k1": -0.16,
            "k2": 0.02,
            "valid_mask": VALID_MASK_STD_1200,
            "osd_masks": OSD_STD_1200,
            "vegetation_masks": [
                {"id": "palm_fronds_zone", "polygon_px": [[180, 20], [1180, 20], [1120, 820], [220, 820]]}
            ],
            "qa_privacy_blurs": {
                "with-vehicle": [[1440, 145, 1735, 255], [820, 840, 1080, 1040]]
            },
            "corridors": [
                # Covered walkway (LEFT): L9..L4 secondary overlap + L3..L1 primary!
                {"slots": ["L9", "L8", "L7", "L6", "L5", "L4"], "role": "secondary", "vis": 0.76,
                 "quad": [[525, 195], [520, 95], [1165, 85], [1175, 220]], "gamma": 1.00},
                {"slots": ["L3", "L2", "L1"], "role": "primary", "vis": 0.91,
                 "quad": [[1185, 225], [1195, 105], [1585, 165], [1565, 315]], "gamma": 0.96},
                # Foreground drain-grate lined bays (RIGHT): R2..R5 primary (black MPV, silver Avanza, grey sedan, orange car)
                {"slots": ["R2", "R3", "R4", "R5"], "role": "primary", "vis": 0.94,
                 "quad": [[705, 1055], [1165, 575], [225, 365], [145, 655]], "gamma": 1.32},
            ],
            "explicit_slots": [
                # R1 foreground right white car
                {"slot_id": "R1", "role": "primary", "vis": 0.92,
                 "polygon_px": [[1375, 735], [1815, 735], [1815, 1170], [1375, 1170]]},
                # Middle parallel bays M1 (brown Vios), M2 (dark Mirage), M3 (cyan Civic), M4 (white Camry)
                {"slot_id": "M1", "role": "primary", "vis": 0.95,
                 "polygon_px": [[1215, 275], [1615, 295], [1605, 475], [1215, 455]]},
                {"slot_id": "M2", "role": "primary", "vis": 0.93,
                 "polygon_px": [[835, 215], [1145, 215], [1155, 385], [835, 385]]},
                {"slot_id": "M3", "role": "secondary", "vis": 0.80,
                 "polygon_px": [[555, 205], [785, 195], [795, 325], [555, 335]]},
                {"slot_id": "M4", "role": "secondary", "vis": 0.76,
                 "polygon_px": [[385, 195], [545, 185], [555, 295], [385, 305]]},
            ],
        },

        # =====================================================================
        # LOT B4 — ALBERT EINSTEIN BUILDING (2 cameras, 27 SVG slots — 3.svg)
        # 3.svg: FAR-LEFT = M1..M9 moto curb, LEFT = L1..L8 brick walkway, RIGHT = R1..R10 concrete planter wall.
        # =====================================================================
        {
            "dataset_name": "B4_CAMERA1",
            "camera_id": "cam-area-b4-01",
            "producer_id": "occupancy-area-b4-01",
            "lot_level_producer_id": "occupancy-area-b4-01",
            "lot_code": "B4",
            "resolution": [1920, 1200],
            "calibration_version": "cctv-b4-cam01-v2",
            "token_env_primary": "SENTRY_DEVICE_TOKEN_B4_01",
            "token_env_fallback": "SENTRY_DEVICE_TOKEN_B4",
            "osd_reported_capacity": 9,
            "osd_label": "Camera 01",
            "k1": -0.16,
            "k2": 0.02,
            "valid_mask": VALID_MASK_STD_1200,
            "osd_masks": OSD_B4_CAM1_1200,
            "vegetation_masks": [],
            "qa_privacy_blurs": {
                "with-vehicle": [[570, 845, 760, 1060], [1005, 165, 1390, 285]]
            },
            "corridors": [
                # Foreground left brick walkway bays L2..L4 (red Raize, dark blue SUV, white SUV)
                {"slots": ["L2", "L3", "L4"], "role": "primary", "vis": 0.95,
                 "quad": [[565, 1055], [1285, 520], [725, 295], [255, 600]], "gamma": 1.25},
                # Secondary far-left walkway bays L5..L8
                {"slots": ["L5", "L6", "L7", "L8"], "role": "secondary", "vis": 0.74,
                 "quad": [[245, 535], [645, 285], [315, 145], [115, 255]], "gamma": 1.15},
                # Opposite right concrete planter wall: R1..R8 (R1=maroon Mirage near FULL PARKING ramp -> R8=white Wigo)
                {"slots": ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"], "role": "primary", "vis": 0.90,
                 "quad": [[1205, 315], [1395, 165], [560, 42], [510, 125]], "gamma": 1.20},
            ],
            "explicit_slots": [
                # L1 foreground right wheelchair bay (maroon sedan D12)
                {"slot_id": "L1", "role": "primary", "vis": 0.94,
                 "polygon_px": [[1075, 1175], [1695, 1175], [1695, 705], [1075, 705]]},
            ],
        },
        {
            "dataset_name": "B4_CAMERA2",
            "camera_id": "cam-area-b4-02",
            "producer_id": "occupancy-area-b4-02",
            "lot_level_producer_id": "occupancy-area-b4-01",
            "lot_code": "B4",
            "resolution": [1920, 1200],
            "calibration_version": "cctv-b4-cam02-v2",
            "token_env_primary": "SENTRY_DEVICE_TOKEN_B4_02",
            "token_env_fallback": "SENTRY_DEVICE_TOKEN_B4",
            "osd_reported_capacity": 10,
            "osd_label": "Camera 01",
            "k1": -0.16,
            "k2": 0.02,
            "valid_mask": VALID_MASK_STD_1200,
            "osd_masks": OSD_STD_1200,
            "vegetation_masks": [
                {"id": "left_palm_frond", "polygon_px": [[195, 20], [455, 20], [385, 520], [215, 520]]},
                {"id": "right_palm_frond", "polygon_px": [[1385, 20], [1865, 20], [1895, 860], [1340, 740]]},
            ],
            "qa_privacy_blurs": {
                "with-vehicle": [[615, 85, 1690, 215], [700, 995, 1020, 1125]]
            },
            "corridors": [
                # Foreground painted white-lined bays L8..L5 (left->right matching exact white lines on B4_CAMERA2 empty!)
                {"slots": ["L8", "L7", "L6", "L5"], "role": "primary", "vis": 0.95,
                 "quad": [[125, 1055], [335, 425], [1765, 415], [1865, 1055]], "gamma": 1.00},
                # Top-row far-left R10, R9 (primary, below top-left timestamp OSD) + R8..R1 (secondary overlap with B4_CAMERA1)
                {"slots": ["R10", "R9"], "role": "primary", "vis": 0.88,
                 "quad": [[525, 185], [535, 98], [655, 98], [645, 185]], "gamma": 1.00},
                {"slots": ["R8", "R7", "R6", "R5", "R4", "R3", "R2", "R1"], "role": "secondary", "vis": 0.82,
                 "quad": [[660, 185], [670, 50], [1845, 75], [1785, 235]], "gamma": 0.96},
                # Left-curb 9 motorcycle bays M1..M9
                {"slots": ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"], "role": "primary", "vis": 0.88,
                 "quad": [[195, 405], [145, 325], [445, 108], [505, 178]], "gamma": 1.08},
            ],
            "explicit_slots": [],
        },
    ]


UNCOVERED_REASONS: dict[tuple[str, str], str] = {
    ("B1", "M9"): "Outside B1_CAMERA4 left fisheye field-of-view (beyond x=55 vignette cutoff); unmonitored by B1_CAMERA1..3.",
    ("B1", "M10"): "Outside B1_CAMERA4 left fisheye field-of-view (beyond x=55 vignette cutoff); unmonitored by B1_CAMERA1..3.",
    ("B2", "R11"): "Directly beneath B2_CAMERA2 East mounting pole (cone-cordoned dead zone outside usable frustum).",
}


def main() -> int:
    svg_dir = REPO_ROOT.parent.parent / "CCTV CAMERAS" / "PARKING SLOTS"
    if not svg_dir.is_dir():
        svg_dir = REPO_ROOT / "ui" / "samples"

    # 1. Parse canonical SVGs (50 + 27 + 23 + 27 = 127 slots)
    svg_by_lot: dict[str, dict[str, SchematicSlot]] = {}
    for lot_code, svg_name in LOT_TO_SVG_FILE.items():
        slots = parse_sentry_svg(svg_dir / svg_name, lot_code=lot_code)
        svg_by_lot[lot_code] = {s.slot_id: s for s in slots}

    cam_specs = build_camera_specs()

    # Directories
    site_dir = REPO_ROOT / "configs" / "site"
    lots_dir = site_dir / "lots"
    cam_yaml_dir = REPO_ROOT / "configs" / "cameras" / "cctv"
    poly_json_dir = REPO_ROOT / "configs" / "polygons" / "cctv"
    for d in (site_dir, lots_dir, cam_yaml_dir, poly_json_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Track slot -> camera visibility & roles across all 10 cameras
    slot_cam_roles: dict[tuple[str, str], list[tuple[str, str, float]]] = {}
    registry_entries: list[dict[str, Any]] = []

    for spec in cam_specs:
        ds = spec["dataset_name"]
        cid = spec["camera_id"]
        lot = spec["lot_code"]
        w, h = spec["resolution"]
        k1, k2 = float(spec["k1"]), float(spec["k2"])
        valid_poly = ShapelyPolygon([tuple(p) for p in spec["valid_mask"]])

        # Scale SVG viewBox [0..3750, 0..3750] -> BEV canvas [1200, 1200]
        bev_w, bev_h = 1200, 1200

        def svg_to_bev(bbox: tuple[float, float, float, float]) -> list[list[float]]:
            x0, y0, x1, y1 = bbox
            s = 1200.0 / 3750.0
            return [
                [round(x0 * s, 2), round(y0 * s, 2)],
                [round(x1 * s, 2), round(y0 * s, 2)],
                [round(x1 * s, 2), round(y1 * s, 2)],
                [round(x0 * s, 2), round(y1 * s, 2)],
            ]

        slot_polys_px: list[tuple[str, str, float, list[list[float]]]] = []
        for corr in spec["corridors"]:
            sids = corr["slots"]
            sub_polys = project_svg_corridor_to_camera(
                svg_by_lot[lot],
                sids,
                corr["quad"],
                depth_gamma=float(corr.get("gamma", 1.0)),
            )
            for sid, p_px in zip(sids, sub_polys):
                safe_px = _fit_safe_polygon(p_px, valid_poly, w, h)
                slot_polys_px.append((sid, corr["role"], float(corr["vis"]), safe_px))

        for exp in spec["explicit_slots"]:
            safe_px = _fit_safe_polygon(exp["polygon_px"], valid_poly, w, h)
            slot_polys_px.append((exp["slot_id"], exp["role"], float(exp["vis"]), safe_px))

        # Fit 4+ control-point homography from slot image centroids -> schematic BEV centroids
        src_pts: list[list[float]] = []
        dst_pts: list[list[float]] = []
        spaces_json: list[dict[str, Any]] = []

        for sid, role, vis_sc, poly_px in slot_polys_px:
            sdef = svg_by_lot[lot][sid]
            bev_poly = svg_to_bev(sdef.svg_bbox)
            img_arr = np.array(poly_px, dtype=np.float64)
            bev_arr = np.array(bev_poly, dtype=np.float64)
            for vi in range(min(4, len(img_arr))):
                src_pts.append([round(float(img_arr[vi, 0]), 2), round(float(img_arr[vi, 1]), 2)])
                dst_pts.append([round(float(bev_arr[vi, 0]), 2), round(float(bev_arr[vi, 1]), 2)])

            spaces_json.append({
                "space_id": sdef.space_id,
                "slot_number": sid,
                "lot_code": lot,
                "zone": sdef.zone,
                "compatibility": sdef.compatibility.value,
                "orientation": sdef.orientation,
                "is_pwd": sdef.is_pwd,
                "ownership_role": role,
                "visibility_score": round(vis_sc, 3),
                "svg_box": list(sdef.svg_bbox),
                "polygon_bev": bev_poly,
                "polygon_px": poly_px,
            })
            slot_cam_roles.setdefault((lot, sid), []).append((cid, role, round(vis_sc, 3)))

        H_mat, _ = cv2.findHomography(
            np.array(src_pts, dtype=np.float64),
            np.array(dst_pts, dtype=np.float64),
            cv2.RANSAC,
            12.0,
        )
        if H_mat is None:
            H_mat = np.eye(3, dtype=np.float64)

        # Pick 4 well-separated ground anchors outside parking bays/OSD for drift monitoring
        anchor_pts_img = [[320.0, 420.0], [1520.0, 420.0], [1480.0, 820.0], [360.0, 820.0]]
        anchor_bev = cv2.perspectiveTransform(
            np.array([anchor_pts_img], dtype=np.float64), H_mat
        )[0]
        ground_anchors = [
            {
                "id": f"anchor_{i+1}",
                "image_xy": anchor_pts_img[i],
                "bev_xy": [round(float(anchor_bev[i, 0]), 2), round(float(anchor_bev[i, 1]), 2)],
            }
            for i in range(4)
        ]

        yaml_rel = f"configs/cameras/cctv/{cid.replace('-', '_')}.yaml"
        poly_rel = f"configs/polygons/cctv/{cid.replace('-', '_')}.json"

        poly_doc = {
            "_comment": f"Phase 2 calibrated CCTV geometry for {ds} ({cid}) in Lot {lot}.",
            "camera_id": cid,
            "dataset_camera": ds,
            "lot_code": lot,
            "calibration_version": spec["calibration_version"],
            "camera_angle_type": "cctv_oblique",
            "reference_resolution": [w, h],
            "bev_canvas_size": [bev_w, bev_h],
            "lens_distortion": {
                "model": "radial_brown_conrady",
                "k1": k1,
                "k2": k2,
                "focal_scale": 0.82,
            },
            "valid_mask_polygon": spec["valid_mask"],
            "osd_mask_boxes": spec["osd_masks"],
            "vegetation_ignore_polygons": spec["vegetation_masks"],
            "qa_privacy_blurs": spec["qa_privacy_blurs"],
            "homography_matrix": [[round(float(v), 8) for v in row] for row in H_mat],
            "src_points": src_pts[:8],
            "dst_points": dst_pts[:8],
            "ground_anchors": ground_anchors,
            "spaces": spaces_json,
        }
        (REPO_ROOT / poly_rel).write_text(json.dumps(poly_doc, indent=2) + "\n", encoding="utf-8")

        cam_yaml_doc = (
            f"# {ds} Camera Configuration (Lot {lot} — {len(spaces_json)} visible bays)\n"
            f"# Additive multi-camera config; does not modify configs/cameras/area_{lot.lower()}.yaml\n\n"
            f"camera_id: {cid}\n"
            f"lot_code: {lot}\n"
            f"device_id: {spec['producer_id']}\n"
            f"model_version: sentry-4model-yolo-priority-v2\n\n"
            f"source: \"\"\n"
            f"reference_resolution: [{w}, {h}]\n"
            f"polygon_config: {poly_rel}\n"
            f"model_path: \"\"\n\n"
            f"smoothing_consecutive_frames: 2\n"
            f"freshness_threshold_s: 30.0\n"
            f"heartbeat_interval_s: 60.0\n"
        )
        (REPO_ROOT / yaml_rel).write_text(cam_yaml_doc, encoding="utf-8")

        registry_entries.append({
            "dataset_name": ds,
            "camera_id": cid,
            "producer_id": spec["producer_id"],
            "lot_level_producer_id": spec["lot_level_producer_id"],
            "lot_code": lot,
            "resolution": [w, h],
            "yaml_config": yaml_rel,
            "polygon_config": poly_rel,
            "calibration_version": spec["calibration_version"],
            "token_env_primary": spec["token_env_primary"],
            "token_env_fallback": spec["token_env_fallback"],
            "osd_reported_capacity": spec["osd_reported_capacity"],
            "osd_label": spec["osd_label"],
            "dataset_frames": {
                "empty_parking": f"BatSU-Parking CCTV/empty-parking/{ds}.jpeg",
                "with_vehicle": f"BatSU-Parking CCTV/with-vehicle/{ds}.jpeg",
            },
        })

    # 2. Write configs/site/camera_registry.yaml
    registry_doc = {
        "schema_version": "1.0.0",
        "contract_reference": "CANDIDATE-2026-10-30.2",
        "feature_flags": {
            "multi_camera_enabled": False,
            "emit_per_camera_producer_id": False,
            "emit_unknown_on_sustained_unreadable": False,
            "report_cone_blocked_status": False,
            "emit_occupant_type": False,
        },
        "cameras": registry_entries,
    }
    (site_dir / "camera_registry.yaml").write_text(
        yaml.safe_dump(registry_doc, sort_keys=False), encoding="utf-8"
    )

    # 3. Build per-lot YAML inventories + unified 127-slot coverage_matrix.json
    coverage_rows: list[dict[str, Any]] = []
    lot_summaries: dict[str, Any] = {}

    for lot_code in ("B1", "B2", "B3", "B4"):
        smap = svg_by_lot[lot_code]
        lot_cams = [c["camera_id"] for c in registry_entries if c["lot_code"] == lot_code]
        osd_sum = sum(c["osd_reported_capacity"] for c in registry_entries if c["lot_code"] == lot_code)
        lot_slot_entries: list[dict[str, Any]] = []
        covered_cnt = 0
        uncovered_cnt = 0
        multi_cam_cnt = 0

        for sid, sdef in smap.items():
            assigned = slot_cam_roles.get((lot_code, sid), [])
            primaries = [c for c in assigned if c[1] == "primary"]
            secondaries = sorted(
                [c for c in assigned if c[1] != "primary"],
                key=lambda x: -x[2],
            )
            if not primaries:
                reason = UNCOVERED_REASONS.get(
                    (lot_code, sid),
                    f"Outside usable non-vignette field-of-view of {lot_code} cameras.",
                )
                rec = {
                    "lot_code": lot_code,
                    "slot_id": sid,
                    "space_id": sdef.space_id,
                    "zone": sdef.zone,
                    "compatibility": sdef.compatibility.value,
                    "orientation": sdef.orientation,
                    "is_pwd": sdef.is_pwd,
                    "status": "uncovered_unknown",
                    "owner_camera_id": None,
                    "secondary_camera_ids": [],
                    "visibility_by_camera": {},
                    "uncovered_reason": reason,
                }
                uncovered_cnt += 1
            else:
                if len(primaries) > 1:
                    raise RuntimeError(f"Duplicate primary owners for ({lot_code}, {sid}): {primaries}")
                owner_cid, _, owner_vis = primaries[0]
                vis_map = {owner_cid: owner_vis}
                sec_ids: list[str] = []
                for scid, _, svis in secondaries:
                    vis_map[scid] = svis
                    sec_ids.append(scid)
                if sec_ids:
                    multi_cam_cnt += 1
                rec = {
                    "lot_code": lot_code,
                    "slot_id": sid,
                    "space_id": sdef.space_id,
                    "zone": sdef.zone,
                    "compatibility": sdef.compatibility.value,
                    "orientation": sdef.orientation,
                    "is_pwd": sdef.is_pwd,
                    "status": "covered",
                    "owner_camera_id": owner_cid,
                    "secondary_camera_ids": sec_ids,
                    "visibility_by_camera": vis_map,
                    "uncovered_reason": None,
                }
                covered_cnt += 1

            coverage_rows.append(rec)
            lot_slot_entries.append(rec)

        lot_summaries[lot_code] = {
            "schematic_slots": len(smap),
            "covered_slots": covered_cnt,
            "uncovered_unknown_slots": uncovered_cnt,
            "multi_camera_overlap_slots": multi_cam_cnt,
            "osd_parkingNum_sum": osd_sum,
            "cameras": lot_cams,
        }

        lot_yaml_doc = {
            "lot_code": lot_code,
            "svg_source": LOT_TO_SVG_FILE[lot_code],
            "total_slots": len(smap),
            "covered_slots": covered_cnt,
            "uncovered_slots": uncovered_cnt,
            "osd_parking_num_sum": osd_sum,
            "cameras": lot_cams,
            "slots": lot_slot_entries,
        }
        (lots_dir / f"lot_{lot_code.lower()}.yaml").write_text(
            yaml.safe_dump(lot_yaml_doc, sort_keys=False), encoding="utf-8"
        )

    cov_doc = {
        "schema_version": "1.0.0",
        "total_schematic_slots": len(coverage_rows),
        "total_covered_slots": sum(1 for r in coverage_rows if r["status"] == "covered"),
        "total_uncovered_unknown_slots": sum(1 for r in coverage_rows if r["status"] == "uncovered_unknown"),
        "lot_summaries": lot_summaries,
        "slots": coverage_rows,
    }
    (site_dir / "coverage_matrix.json").write_text(
        json.dumps(cov_doc, indent=2) + "\n", encoding="utf-8"
    )

    print("Generated Phase 1 & Phase 2 site configs:")
    for lk, ls in lot_summaries.items():
        print(
            f"  Lot {lk}: {ls['covered_slots']}/{ls['schematic_slots']} covered "
            f"({ls['uncovered_unknown_slots']} uncovered->unknown, {ls['multi_camera_overlap_slots']} overlap, "
            f"OSD sum={ls['osd_parkingNum_sum']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
