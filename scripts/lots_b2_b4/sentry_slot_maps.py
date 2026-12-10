#!/usr/bin/env python3
"""
scripts/lots_b2_b4/sentry_slot_maps.py
======================================
Official SENTRY Parking Slots canonical definitions (from SENTRY PARKING SLOTS/*.svg)
for Campus Lot B sub-areas B1 (50), B2 (27), B3 (23), and B4 (27) = 127 total bays,
plus the SENTRY 2D slot map renderer and polygon config synchronizer.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


LOT_META: dict[str, dict[str, Any]] = {
    "B1": {
        "area": "B1",
        "building": "COLLEGE OF ENGINEERING TECHNOLOGY PARKING AREA",
        "svg_file": "sentry_b1_slots.svg",
        "camera_id": "cam-area-b1-01",
        "producer_id": "occupancy-area-b1-01",
        "calibration_version": "sentry-b1-slots-v2",
        "total_slots": 50,
        "boundary_svg": [
            [285.0, 828.0],
            [3210.0, 828.0],
            [3210.0, 1595.0],
            [3568.0, 1595.0],
            [3568.0, 2695.0],
            [285.0, 2695.0],
        ],
    },
    "B2": {
        "area": "B2",
        "building": "STEER HUB PARKING AREA",
        "svg_file": "sentry_b2_slots.svg",
        "camera_id": "cam-area-b2-01",
        "producer_id": "occupancy-area-b2-01",
        "calibration_version": "sentry-b2-slots-v2",
        "total_slots": 27,
        "boundary_svg": [
            [630.0, 680.0],
            [3120.0, 680.0],
            [3120.0, 3580.0],
            [630.0, 3580.0],
        ],
    },
    "B3": {
        "area": "B3",
        "building": "SPARTA GYM PARKING AREA",
        "svg_file": "sentry_b3_slots.svg",
        "camera_id": "cam-area-b3-01",
        "producer_id": "occupancy-area-b3-01",
        "calibration_version": "sentry-b3-slots-v2",
        "total_slots": 23,
        "boundary_svg": [
            [630.0, 680.0],
            [3120.0, 680.0],
            [3120.0, 3580.0],
            [630.0, 3580.0],
        ],
    },
    "B4": {
        "area": "B4",
        "building": "ALBERT EINSTEIN BUILDING PARKING AREA",
        "svg_file": "sentry_b4_slots.svg",
        "camera_id": "cam-area-b4-01",
        "producer_id": "occupancy-area-b4-01",
        "calibration_version": "sentry-b4-slots-v2",
        "total_slots": 27,
        "boundary_svg": [
            [630.0, 2055.0],
            [1260.0, 2055.0],
            [1260.0, 1405.0],
            [1830.0, 875.0],
            [3120.0, 875.0],
            [3120.0, 3565.0],
            [630.0, 3565.0],
        ],
    },
}

# Zone accent colors (BGR) matching SENTRY SVG fills (#73aded, #cee6ce, #f2a772, #cb6ce6)
ZONE_ACCENT_BGR: dict[str, tuple[int, int, int]] = {
    "left": (237, 173, 115),
    "middle": (206, 230, 206),
    "right": (114, 167, 242),
    "moto": (230, 108, 203),
}


def _rect_poly(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [
        [round(x0, 2), round(y0, 2)],
        [round(x1, 2), round(y0, 2)],
        [round(x1, 2), round(y1, 2)],
        [round(x0, 2), round(y1, 2)],
    ]


def build_sentry_slots(area_code: str) -> list[dict[str, Any]]:
    """Return canonical SENTRY slot definitions in exact SENTRY SVG layout coordinates (3750x3750)."""
    area = area_code.upper()
    out: list[dict[str, Any]] = []

    if area == "B2":
        # 1.svg: L1..L11 (left, bottom->top), M1..M5 (middle, bottom->top), R1..R11 (right, bottom->top)
        for k in range(11):
            y1 = 3375.0 - k * 239.12
            y0 = y1 - 247.0
            out.append({
                "area": "B2",
                "slot_id": f"L{k + 1}",
                "zone": "left",
                "compatibility": "car_only",
                "space_id": f"30000000-0000-4000-8000-000000000{101 + k:03d}",
                "svg_box": [687.4, round(y0, 1), 1185.3, round(y1, 1)],
                "is_pwd": False,
            })
        for k in range(5):
            y1 = 3375.0 - k * 490.75
            y0 = y1 - 497.9
            out.append({
                "area": "B2",
                "slot_id": f"M{k + 1}",
                "zone": "middle",
                "compatibility": "car_only",
                "space_id": f"30000000-0000-4000-8000-000000000{123 + k:03d}",
                "svg_box": [1751.5, round(y0, 1), 1998.5, round(y1, 1)],
                "is_pwd": False,
            })
        for k in range(11):
            y1 = 3375.0 - k * 239.12
            y0 = y1 - 247.0
            out.append({
                "area": "B2",
                "slot_id": f"R{k + 1}",
                "zone": "right",
                "compatibility": "car_only",
                "space_id": f"30000000-0000-4000-8000-000000000{112 + k:03d}",
                "svg_box": [2564.3, round(y0, 1), 3062.2, round(y1, 1)],
                "is_pwd": False,
            })
        return out

    if area == "B3":
        # 2.svg: L1..L10 (L10 = PWD accessible), M1..M4 (middle), R1..R9 (right)
        for k in range(10):
            y1 = 3375.0 - k * 239.11
            y0 = y1 - 247.0
            out.append({
                "area": "B3",
                "slot_id": f"L{k + 1}",
                "zone": "left",
                "compatibility": "car_only",
                "space_id": f"30000000-0000-4000-8000-000000000{301 + k:03d}",
                "svg_box": [687.4, round(y0, 1), 1185.3, round(y1, 1)],
                "is_pwd": (k + 1 == 10),
            })
        for k in range(4):
            y1 = 3135.9 - k * 490.77
            y0 = y1 - 497.9
            out.append({
                "area": "B3",
                "slot_id": f"M{k + 1}",
                "zone": "middle",
                "compatibility": "car_only",
                "space_id": f"30000000-0000-4000-8000-000000000{311 + k:03d}",
                "svg_box": [1751.5, round(y0, 1), 1998.5, round(y1, 1)],
                "is_pwd": False,
            })
        for k in range(9):
            y1 = 3143.8 - k * 239.11
            y0 = y1 - 247.0
            out.append({
                "area": "B3",
                "slot_id": f"R{k + 1}",
                "zone": "right",
                "compatibility": "car_only",
                "space_id": f"30000000-0000-4000-8000-000000000{315 + k:03d}",
                "svg_box": [2564.0, round(y0, 1), 3061.9, round(y1, 1)],
                "is_pwd": False,
            })
        return out

    if area == "B4":
        # 3.svg: L1..L8 (left cars), R1..R10 (right cars), M1..M9 (purple motorcycles)
        for k in range(8):
            y1 = 3371.0 - k * 239.11
            y0 = y1 - 247.0
            out.append({
                "area": "B4",
                "slot_id": f"L{k + 1}",
                "zone": "left",
                "compatibility": "car_only",
                "space_id": f"30000000-0000-4000-8000-000000000{201 + k:03d}",
                "svg_box": [1349.3, round(y0, 1), 1847.2, round(y1, 1)],
                "is_pwd": False,
            })
        for k in range(10):
            y1 = 3375.0 - k * 239.11
            y0 = y1 - 247.0
            out.append({
                "area": "B4",
                "slot_id": f"R{k + 1}",
                "zone": "right",
                "compatibility": "car_only",
                "space_id": f"30000000-0000-4000-8000-000000000{209 + k:03d}",
                "svg_box": [2564.3, round(y0, 1), 3062.2, round(y1, 1)],
                "is_pwd": False,
            })
        for k in range(9):
            y1 = 3371.0 - k * 135.0
            y0 = y1 - 139.5
            out.append({
                "area": "B4",
                "slot_id": f"M{k + 1}",
                "zone": "moto",
                "compatibility": "motorcycle_only",
                "space_id": f"30000000-0000-4000-8000-000000000{219 + k:03d}",
                "svg_box": [931.4, round(y0, 1), 1212.5, round(y1, 1)],
                "is_pwd": False,
            })
        return out

    if area == "B1":
        # 4.svg: L1..L21 (21 cars), R1..R19 (19 cars), M1..M10 (10 motorcycles) = 50 bays
        idx = 1
        # L1..L5 far-left column
        for k in range(5):
            y1 = 2439.8 - k * 144.0
            y0 = y1 - 148.8
            out.append({
                "area": "B1",
                "slot_id": f"L{k + 1}",
                "zone": "left",
                "compatibility": "car_only",
                "space_id": f"30000000-0000-4000-8000-000000000{idx:03d}",
                "svg_box": [375.0, round(y0, 1), 674.9, round(y1, 1)],
                "is_pwd": False,
            })
            idx += 1
        # L6..L13 inner-left column A
        for k in range(8):
            y1 = 2646.6 - k * 143.0
            y0 = y1 - 148.8
            out.append({
                "area": "B1",
                "slot_id": f"L{6 + k}",
                "zone": "left",
                "compatibility": "car_only",
                "space_id": f"30000000-0000-4000-8000-000000000{idx:03d}",
                "svg_box": [1074.2, round(y0, 1), 1374.1, round(y1, 1)],
                "is_pwd": False,
            })
            idx += 1
        # L14..L21 inner-left column B
        for k in range(8):
            y1 = 2646.6 - k * 143.0
            y0 = y1 - 148.8
            out.append({
                "area": "B1",
                "slot_id": f"L{14 + k}",
                "zone": "left",
                "compatibility": "car_only",
                "space_id": f"30000000-0000-4000-8000-000000000{idx:03d}",
                "svg_box": [1435.8, round(y0, 1), 1735.6, round(y1, 1)],
                "is_pwd": False,
            })
            idx += 1
        # R1..R6 inner-right column A
        for k in range(6):
            y1 = 2365.4 - k * 144.0
            y0 = y1 - 148.8
            out.append({
                "area": "B1",
                "slot_id": f"R{1 + k}",
                "zone": "right",
                "compatibility": "car_only",
                "space_id": f"30000000-0000-4000-8000-000000000{idx:03d}",
                "svg_box": [2021.8, round(y0, 1), 2321.7, round(y1, 1)],
                "is_pwd": False,
            })
            idx += 1
        # R7..R12 inner-right column B
        for k in range(6):
            y1 = 2365.4 - k * 144.0
            y0 = y1 - 148.8
            out.append({
                "area": "B1",
                "slot_id": f"R{7 + k}",
                "zone": "right",
                "compatibility": "car_only",
                "space_id": f"30000000-0000-4000-8000-000000000{idx:03d}",
                "svg_box": [2375.6, round(y0, 1), 2675.5, round(y1, 1)],
                "is_pwd": False,
            })
            idx += 1
        # R13..R19 far-right column
        for k in range(7):
            y1 = 2652.4 - k * 144.0
            y0 = y1 - 148.8
            out.append({
                "area": "B1",
                "slot_id": f"R{13 + k}",
                "zone": "right",
                "compatibility": "car_only",
                "space_id": f"30000000-0000-4000-8000-000000000{idx:03d}",
                "svg_box": [3209.8, round(y0, 1), 3509.7, round(y1, 1)],
                "is_pwd": False,
            })
            idx += 1
        # M1..M10 top-right motorcycle column
        for k in range(10):
            y1 = 1562.6 - k * 69.8
            y0 = y1 - 72.2
            out.append({
                "area": "B1",
                "slot_id": f"M{1 + k}",
                "zone": "moto",
                "compatibility": "motorcycle_only",
                "space_id": f"30000000-0000-4000-8000-000000000{idx:03d}",
                "svg_box": [2999.7, round(y0, 1), 3145.3, round(y1, 1)],
                "is_pwd": False,
            })
            idx += 1
        return out

    raise ValueError(f"Unsupported SENTRY area '{area_code}'")


def build_b1_camera_polygons() -> tuple[list[dict[str, Any]], np.ndarray, list[list[float]], list[list[float]]]:
    """
    Build calibrated camera-space polygons (2048x1536) and BEV polygons (1500x1100)
    for Lot B1 (College of Engineering Technology Parking Area, 50 bays).
    Aligns L6..L13 and R1..R6 directly onto the active parked car rows in area_b1_raw.jpg,
    and projects L1..L5, L14..L21, R7..R19, and M1..M10 across the CET courtyard plane.
    """
    sentry_b1 = build_sentry_slots("B1")
    # Map SVG [250..3600, 800..2720] -> BEV [0..1500, 0..1100]
    def svg_to_bev(box: list[float]) -> list[list[float]]:
        x0, y0, x1, y1 = box
        bx0 = (x0 - 250.0) / 3350.0 * 1440.0 + 30.0
        bx1 = (x1 - 250.0) / 3350.0 * 1440.0 + 30.0
        by0 = (y0 - 800.0) / 1920.0 * 1020.0 + 40.0
        by1 = (y1 - 800.0) / 1920.0 * 1020.0 + 40.0
        return _rect_poly(bx0, by0, bx1, by1)

    # Calibrated 4-point ground plane correspondence between 2048x1536 CET photo and BEV
    # Near walkway row (L6: [1250,1170], L13: [580,835]) and inner right row (R1: [1495,935], R6: [1135,825])
    src_pts = np.array([
        [560.0, 825.0],    # L13 far walkway
        [1140.0, 815.0],   # R6 far inner-right
        [1525.0, 945.0],   # R1 near inner-right
        [1285.0, 1185.0],  # L6 near walkway
    ], dtype=np.float64)
    dst_pts = np.array([
        [450.0, 415.0],
        [860.0, 415.0],
        [860.0, 875.0],
        [450.0, 995.0],
    ], dtype=np.float64)
    H_img_to_bev, _ = cv2.findHomography(src_pts, dst_pts)

    # Explicit oblique camera polygons tailored to CET camera perspective (2048x1536)
    cam_polys: dict[str, list[list[float]]] = {}

    # L6..L13: 8 bays along brick walkway (near L6 -> far L13)
    walkway_Anchors = [
        (1185, 1075, 1485, 1235),  # L6 (white SUV foreground)
        (1055, 1030, 1325, 1165),  # L7 (second bay)
        (965,  995,  1220, 1115),  # L8 (red sedan)
        (865,  955,  1115, 1075),  # L9 (blue hatch)
        (785,  920,  1015, 1030),  # L10 (grey sedan)
        (725,  892,  910,  990),   # L11 (dark SUV)
        (660,  862,  875,  955),   # L12 (silver sedan)
        (555,  812,  825,  918),   # L13 (box truck / white van)
    ]
    for k, (x0, y0, x1, y1) in enumerate(walkway_Anchors):
        cam_polys[f"L{6 + k}"] = [
            [float(x0), float(y0)],
            [float(x1), float(y0 + 14)],
            [float(x1 - 24), float(y1)],
            [float(x0 - 24), float(y1 - 14)],
        ]

    # L14..L21: adjacent double-parked inner-left lane right beside L6..L13
    for k, (x0, y0, x1, y1) in enumerate(walkway_Anchors):
        dx, dy = 115 - k * 6, -34 + k * 2
        cam_polys[f"L{14 + k}"] = [
            [float(x0 + dx), float(y0 + dy)],
            [float(x0 + dx + 135), float(y0 + dy + 10)],
            [float(x0 + dx + 115), float(y0 + dy + 68)],
            [float(x0 + dx - 18), float(y0 + dy + 58)],
        ]

    # R1..R6: 6 bays along inner-right island (near R1 -> far R6)
    island_Anchors = [
        (1400, 868, 1608, 992),  # R1 (black MPV near cone)
        (1300, 842, 1502, 956),  # R2 (dark SUV)
        (1228, 832, 1388, 926),  # R3 (maroon sedan)
        (1150, 814, 1318, 908),  # R4 (silver sedan)
        (1092, 795, 1248, 886),  # R5 (white MPV)
        (1035, 780, 1185, 862),  # R6 (far island car/van)
    ]
    for k, (x0, y0, x1, y1) in enumerate(island_Anchors):
        cam_polys[f"R{1 + k}"] = [
            [float(x0), float(y0)],
            [float(x1), float(y0 + 8)],
            [float(x1 - 14), float(y1)],
            [float(x0 - 14), float(y1 - 8)],
        ]

    # R7..R12: outer side of right island (clear asphalt driveway side in photo)
    for k in range(6):
        bx = 1615 - k * 64
        by = 885 - k * 22
        cam_polys[f"R{7 + k}"] = _rect_poly(bx, by, bx + 115, by + 54)

    # R13..R19: far-right perimeter row along curved road curb (empty in photo)
    for k in range(7):
        bx = 1815 - k * 34
        by = 980 - k * 36
        cam_polys[f"R{13 + k}"] = _rect_poly(bx, by, bx + 125, by + 48)

    # L1..L5: far-left grass/fountain side bays (outside active cars in photo)
    for k in range(5):
        bx = 380 + k * 22
        by = 980 - k * 36
        cam_polys[f"L{1 + k}"] = _rect_poly(bx, by, bx + 105, by + 46)

    # M1..M10: upper-right motorcycle row (empty asphalt beyond island)
    for k in range(10):
        bx = 1520 - k * 18
        by = 760 - k * 14
        cam_polys[f"M{1 + k}"] = _rect_poly(bx, by, bx + 58, by + 22)

    enriched: list[dict[str, Any]] = []
    for sp in sentry_b1:
        sid = sp["slot_id"]
        bev_poly = svg_to_bev(sp["svg_box"])
        c_poly = cam_polys[sid]
        enriched.append({
            **sp,
            "polygon_bev": bev_poly,
            "polygon_px": c_poly,
        })
    return enriched, H_img_to_bev, src_pts.tolist(), dst_pts.tolist()


def _draw_dashed_poly(img: np.ndarray, pts: np.ndarray, color: tuple[int, int, int], thickness: int = 2, dash: int = 12, gap: int = 6) -> None:
    n = len(pts)
    for i in range(n):
        p0 = pts[i].astype(np.float64)
        p1 = pts[(i + 1) % n].astype(np.float64)
        vec = p1 - p0
        dist = float(np.linalg.norm(vec))
        if dist < 1e-3:
            continue
        u = vec / dist
        d = 0.0
        while d < dist:
            e = min(dist, d + dash)
            a = tuple(np.int32(np.round(p0 + u * d)))
            b = tuple(np.int32(np.round(p0 + u * e)))
            cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
            d += dash + gap


def render_sentry_2d_map(
    area_code: str,
    scored_rows: list[dict[str, Any]],
    yolo_summary: dict[str, Any] | None = None,
    weights: dict[str, float] | None = None,
    canvas_w: int = 940,
) -> np.ndarray:
    """
    Render the official SENTRY Parking Slots 2D layout (matching 1.svg..4.svg)
    with live occupancy states, confidence percentages, PWD icon, and YOLO count telemetry.
    """
    area = area_code.upper()
    meta = LOT_META[area]
    sentry_defs = {d["slot_id"]: d for d in build_sentry_slots(area)}
    row_by_id = {r["slot_id"]: r for r in scored_rows}

    bnd = np.array(meta["boundary_svg"], dtype=np.float64)
    min_x, min_y = float(bnd[:, 0].min()), float(bnd[:, 1].min())
    max_x, max_y = float(bnd[:, 0].max()), float(bnd[:, 1].max())

    pad_top = 162
    pad_side = 48
    pad_bot = 62
    scale = (canvas_w - 2 * pad_side) / max(max_x - min_x, 1.0)
    canvas_h = int(round((max_y - min_y) * scale)) + pad_top + pad_bot

    img = np.full((canvas_h, canvas_w, 3), 252, dtype=np.uint8)

    def to_px(pts_svg) -> np.ndarray:
        arr = np.asarray(pts_svg, dtype=np.float64).reshape(-1, 2)
        return np.column_stack((
            (arr[:, 0] - min_x) * scale + pad_side,
            (arr[:, 1] - min_y) * scale + pad_top,
        ))

    # Subtle background card inside lot boundary
    bnd_px = np.int32(np.round(to_px(bnd)))
    cv2.fillPoly(img, [bnd_px], (245, 247, 250))
    _draw_dashed_poly(img, bnd_px, (35, 40, 48), thickness=2, dash=12, gap=5)

    # Top Title Banner (SENTRY style + telemetry bar)
    cv2.rectangle(img, (16, 12), (canvas_w - 16, 138), (20, 27, 42), -1)
    cv2.rectangle(img, (16, 12), (canvas_w - 16, 138), (56, 189, 248), 2)

    occ_cnt = sum(r.get("final_id", 0) == 1 for r in scored_rows)
    tot_cnt = len(scored_rows)
    avail_cnt = tot_cnt - occ_cnt
    rate = (occ_cnt / tot_cnt * 100.0) if tot_cnt else 0.0

    cv2.putText(
        img,
        f"SENTRY {area} PARKING — {meta['building']}",
        (30, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (245, 249, 255),
        2,
        cv2.LINE_AA,
    )

    yolo_raw = yolo_summary.get("yolo_raw_count", occ_cnt) if yolo_summary else occ_cnt
    yolo_eff = yolo_summary.get("effective_vehicle_count", yolo_raw) if yolo_summary else yolo_raw
    rec_adj = len(yolo_summary.get("reconciled_slots", [])) if yolo_summary else 0
    cv2.putText(
        img,
        f"Occupied [1]: {occ_cnt}/{tot_cnt} ({rate:.1f}%)  |  Available [0]: {avail_cnt}  |  YOLO Priority Vehicles: {yolo_eff} (raw={yolo_raw}, reconciled={rec_adj})",
        (30, 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (110, 231, 183),
        1,
        cv2.LINE_AA,
    )

    w = weights or {"model_1": 0.15, "model_2": 0.10, "model_3": 0.35, "model_4": 0.40}
    cv2.putText(
        img,
        f"Weights: M3_YOLO={w['model_3']:.2f} + M4_TopDown={w['model_4']:.2f} (75% Priority) + M1_Geom={w['model_1']:.2f} + M2_Ctx={w['model_2']:.2f}",
        (30, 102),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (148, 212, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        "SENTRY Canonical Slot Layout  |  Red = Occupied [1]   Green = Available [0]   Zone Strip = Left / Middle / Right / Moto",
        (30, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (185, 198, 218),
        1,
        cv2.LINE_AA,
    )

    # Draw each SENTRY slot rectangle
    for sid, sdef in sentry_defs.items():
        r = row_by_id.get(sid, {"final_id": 0, "final_state": "available", "mean": 0.0, "zone": sdef["zone"]})
        x0, y0, x1, y1 = sdef["svg_box"]
        pts = np.int32(np.round(to_px([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])))
        px0, py0 = int(pts[0][0]), int(pts[0][1])
        px1, py1 = int(pts[2][0]), int(pts[2][1])

        is_occ = int(r.get("final_id", 0)) == 1
        is_unk = r.get("final_state") == "unknown"
        fill_col = (72, 76, 228) if is_occ else ((150, 155, 165) if is_unk else (88, 196, 98))
        border_col = (25, 28, 34)

        ov = img.copy()
        cv2.fillPoly(ov, [pts], fill_col)
        img[:] = cv2.addWeighted(ov, 0.34, img, 0.66, 0)

        # Zone color indicator tab on left edge of bay (matching original SENTRY SVG color coding)
        z_col = ZONE_ACCENT_BGR.get(sdef["zone"], (200, 200, 200))
        strip_w = max(5, int(round((px1 - px0) * 0.09)))
        cv2.rectangle(img, (px0, py0), (min(px1, px0 + strip_w), py1), z_col, -1)

        cv2.rectangle(img, (px0, py0), (px1, py1), border_col, 2, cv2.LINE_AA)

        # Label inside bay
        bw, bh = px1 - px0, py1 - py0
        cx, cy = (px0 + px1) // 2, (py0 + py1) // 2
        mean_pct = int(round(float(r.get("mean", 0.0)) * 100))
        pwd_tag = " PWD" if sdef.get("is_pwd") else ""
        if bh >= 28 and bw >= 75:
            lbl = f"{sid}{pwd_tag} {mean_pct}% [{r.get('final_id', 0)}]"
            f_scale = 0.42 if bw >= 115 else 0.34
        else:
            lbl = f"{sid}[{r.get('final_id', 0)}]"
            f_scale = 0.30

        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, f_scale, 1)
        tx = max(px0 + strip_w + 2, cx - tw // 2 + strip_w // 3)
        ty = cy + th // 2
        cv2.rectangle(img, (tx - 3, ty - th - 3), (tx + tw + 3, ty + 3), (255, 255, 255), -1)
        fg = (155, 22, 22) if is_occ else (18, 110, 42)
        cv2.putText(img, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, f_scale, fg, 1, cv2.LINE_AA)

    # Bottom legend
    ly = canvas_h - 22
    cv2.putText(
        img,
        f"Official SENTRY Map ({meta['svg_file']})  |  Total Bays: {tot_cnt}  |  Truth-Check Calibrated",
        (pad_side, ly),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (50, 58, 72),
        1,
        cv2.LINE_AA,
    )
    return img


def render_combined_sentry_map(maps: list[np.ndarray], summary_text: str) -> np.ndarray:
    """Arrange 2, 3, or 4 SENTRY 2D lot maps into a crisp 2x2 (or 1xN) overview grid."""
    valid = [m for m in maps if m is not None]
    if not valid:
        return np.full((400, 800, 3), 245, dtype=np.uint8)

    if len(valid) == 4:
        # 2x2 grid for B1, B2, B3, B4
        cell_w = 820
        cell_h = 860

        def fit_cell(im: np.ndarray) -> np.ndarray:
            sc = min(cell_w / im.shape[1], cell_h / im.shape[0])
            nw, nh = int(round(im.shape[1] * sc)), int(round(im.shape[0] * sc))
            rs = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
            cell = np.full((cell_h, cell_w, 3), 246, dtype=np.uint8)
            ox, oy = (cell_w - nw) // 2, (cell_h - nh) // 2
            cell[oy:oy + nh, ox:ox + nw] = rs
            return cell

        c0, c1, c2, c3 = [fit_cell(m) for m in valid]
        gap = 18
        banner_h = 72
        W = cell_w * 2 + gap * 3
        H = banner_h + cell_h * 2 + gap * 3
        canvas = np.full((H, W, 3), 236, dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (W, banner_h), (15, 23, 42), -1)
        cv2.putText(canvas, summary_text, (24, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 248, 255), 2, cv2.LINE_AA)
        canvas[banner_h + gap:banner_h + gap + cell_h, gap:gap + cell_w] = c0
        canvas[banner_h + gap:banner_h + gap + cell_h, gap * 2 + cell_w:gap * 2 + cell_w * 2] = c1
        canvas[banner_h + gap * 2 + cell_h:banner_h + gap * 2 + cell_h * 2, gap:gap + cell_w] = c2
        canvas[banner_h + gap * 2 + cell_h:banner_h + gap * 2 + cell_h * 2, gap * 2 + cell_w:gap * 2 + cell_w * 2] = c3
        return canvas

    target_h = max(im.shape[0] for im in valid)
    resized = [
        im if im.shape[0] == target_h else cv2.resize(im, (int(round(im.shape[1] * (target_h / im.shape[0]))), target_h), interpolation=cv2.INTER_AREA)
        for im in valid
    ]
    gap = 18
    banner_h = 66
    W = sum(im.shape[1] for im in resized) + gap * (len(resized) - 1)
    canvas = np.full((target_h + banner_h, W, 3), 240, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (W, banner_h), (15, 23, 42), -1)
    cv2.putText(canvas, summary_text, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (240, 248, 255), 2, cv2.LINE_AA)
    x_cur = 0
    for im in resized:
        canvas[banner_h:banner_h + target_h, x_cur:x_cur + im.shape[1]] = im
        x_cur += im.shape[1] + gap
    return canvas
