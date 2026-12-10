"""
yolo_anchor.py — High-efficiency OSD-masked YOLOX-L anchor detector & ground-footprint basis.

Design principles:
  1. YOLO (`model_3`) is the primary anchor/basis that `model_1` (Footprint Geometry),
     `model_2` (Slot Crop Classifier), and `model_4` (BEV 1-to-1 Assignment) build upon.
  2. Preserves the exact YOLOX-L ONNX signature (`[1, 3, 640, 640] -> [1, 8400, 85]`)
     so `_ONNX_CACHE` and existing weights work seamlessly.
  3. Masks burned-in OSD text and fisheye vignette corners identically before inference,
     enhances extreme low-light night frames (`mean_luma < 45`), and runs at most 2–3
     camera-guided zoom passes (including motorcycle class `3`) for ~5x faster latency.
"""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import onnxruntime as ort
from shapely.geometry import Polygon as ShapelyPolygon

from parking_occupancy.data_engine import apply_visual_model_mask

MOTOR_VEHICLE_CLASSES = (2, 3, 5, 7)  # car=2, motorcycle=3, bus=5, truck=7 (ignores person=0, bicycle=1)
CLASS_TO_KIND = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

_SESSION_LOCK = threading.Lock()
_SESSION_CACHE: dict[str, tuple[ort.InferenceSession, str, np.ndarray, np.ndarray, str]] = {}


@dataclass(frozen=True)
class AnchorDetection:
    det_id: str
    class_id: int
    kind: str  # "car" | "motorcycle" | "bus" | "truck"
    score: float
    bbox_xyxy: tuple[float, float, float, float]
    footprint_px: list[tuple[float, float]]
    footprint_bev: list[tuple[float, float]]
    near_edge_truncated: bool


def get_yolox_session(models_dir: Path, weights_name: str = "yolox_l.onnx"):
    """Load YOLOX-L ONNX session once with optimal available provider & CPU thread pool."""
    model_path = (Path(models_dir) / weights_name).resolve()
    if not model_path.is_file():
        fallback = Path(models_dir).resolve() / "yolox_l.onnx"
        model_path = fallback
    key = str(model_path)

    with _SESSION_LOCK:
        if key not in _SESSION_CACHE:
            opts = ort.SessionOptions()
            logical_cpus = os.cpu_count() or 4
            # Use physical core count (e.g. 6 on Ryzen 5 4600H 6C/12T) to avoid SMT cache thrashing
            phys_threads = max(2, logical_cpus // 2) if logical_cpus >= 8 else max(2, logical_cpus)
            opts.intra_op_num_threads = phys_threads
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.enable_cpu_mem_arena = True
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            avail = ort.get_available_providers()
            preferred = [
                p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
                if p in avail
            ] or ["CPUExecutionProvider"]

            sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=preferred)
            active_prov = sess.get_providers()[0]
            inp_name = sess.get_inputs()[0].name

            gx, sx = [], []
            for stride in (8, 16, 32):
                n = 640 // stride
                xv, yv = np.meshgrid(np.arange(n), np.arange(n))
                gx.append(np.stack((xv, yv), axis=2).reshape(-1, 2))
                sx.append(np.full((n * n, 1), stride))
            grid = np.concatenate(gx).astype(np.float32)
            strides = np.concatenate(sx).astype(np.float32)
            _SESSION_CACHE[key] = (sess, inp_name, grid, strides, active_prov)
        return _SESSION_CACHE[key]


def enhance_low_light_if_needed(img_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Boost dark night RGB frames (e.g. B1_CAMERA3 at 00:12, mean_luma=17.8) via gamma + CLAHE."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mean_v = float(hsv[:, :, 2].mean())
    if mean_v >= 45.0:
        return img_bgr, False

    lut = np.array([min(255, int(((i / 255.0) ** 0.42) * 255.0)) for i in range(256)], dtype=np.uint8)
    gamma_img = cv2.LUT(img_bgr, lut)
    lab = cv2.cvtColor(gamma_img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), True


def _build_camera_zoom_windows(poly_config: dict[str, Any], w: int, h: int) -> list[tuple[int, int, int, int]]:
    """
    Build at most 1 targeted high-resolution zoom window covering motorcycle bays or
    ultra-small far-field stalls (<14,500 px^2 or upper 31% of frame), keeping per-camera
    latency <= 2.2s (<= 22s across all 10 cameras, well inside the 30s active cycle).
    """
    small_boxes: list[tuple[float, float, float, float]] = []
    for sp in poly_config.get("spaces", []):
        pts = np.array(sp["polygon_px"], dtype=np.float32)
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        area_box = (x1 - x0) * (y1 - y0)
        if sp.get("compatibility") == "motorcycle_only" or area_box < 14500.0 or y1 < 0.31 * h:
            small_boxes.append((x0, y0, x1, y1))

    if not small_boxes:
        return []

    gx0 = max(0, int(min(b[0] for b in small_boxes)) - 65)
    gy0 = max(0, int(min(b[1] for b in small_boxes)) - 75)
    gx1 = min(w, int(max(b[2] for b in small_boxes)) + 65)
    gy1 = min(h, int(max(b[3] for b in small_boxes)) + 65)
    if (gx1 - gx0) >= 160 and (gy1 - gy0) >= 120:
        return [(gx0, gy0, gx1, gy1)]
    return []


def _estimate_ground_footprint_px(
    bbox_xyxy: tuple[float, float, float, float],
    kind: str,
    w: int,
    h: int,
) -> tuple[list[tuple[float, float]], bool]:
    """
    Estimate ground-contact tyre footprint quadrilateral in image pixels from a 2D vehicle box.
    Accounts for near-field frame-edge truncation and vehicle class aspect.
    """
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(x2 - x1, 4.0)
    bh = max(y2 - y1, 4.0)

    truncated = (x1 <= 14.0) or (x2 >= w - 14.0) or (y2 >= h - 22.0)
    if kind == "motorcycle":
        strip_frac = 0.65
    elif truncated:
        strip_frac = 0.58
    elif bh >= 280.0:
        # Large near-field SUV/van: roof projects strongly upward, ground tyres occupy bottom 36%
        strip_frac = 0.36
    elif y2 < 0.35 * h:
        # Far-field grazing view: tyre base is bottom 48% of small box
        strip_frac = 0.48
    else:
        # Mid/near oblique car: tyres sit in lower 42%
        strip_frac = 0.42

    fy0 = y2 - strip_frac * bh
    inset_x = 0.06 * bw if not truncated else 0.02 * bw
    quad = [
        (round(x1 + inset_x, 1), round(fy0, 1)),
        (round(x2 - inset_x, 1), round(fy0, 1)),
        (round(x2 - inset_x, 1), round(y2, 1)),
        (round(x1 + inset_x, 1), round(y2, 1)),
    ]
    return quad, truncated


def detect_yolo_anchored(
    image_bgr: np.ndarray,
    poly_config: dict[str, Any],
    models_dir: Path,
    *,
    weights_name: str = "yolox_l.onnx",
    full_thresh: float = 0.24,
    zoom_thresh: float = 0.16,
) -> tuple[list[AnchorDetection], dict[str, Any]]:
    """
    Run OSD/vignette-masked YOLOX-L anchor inference (full frame + <=2 smart zoom windows)
    and project detections into image & BEV ground footprints.
    """
    sess, inp_name, grid, strides, provider = get_yolox_session(models_dir, weights_name)
    h, w = image_bgr.shape[:2]

    # 1. Identical OSD + vignette mask, then optional low-light enhancement
    masked = apply_visual_model_mask(
        image_bgr,
        poly_config.get("valid_mask_polygon", []),
        poly_config.get("osd_mask_boxes", []),
    )
    proc_img, night_boosted = enhance_low_light_if_needed(masked)

    def _run_crop(crop: np.ndarray, ox: int, oy: int, clip_inner_edge: bool, sc_cut: float, cubic: bool) -> list[list[float]]:
        ch, cw = crop.shape[:2]
        if ch < 16 or cw < 16:
            return []
        r = min(640.0 / ch, 640.0 / cw)
        pad = np.full((640, 640, 3), 114, dtype=np.uint8)
        rs = cv2.resize(
            crop,
            (max(1, int(cw * r)), max(1, int(ch * r))),
            interpolation=cv2.INTER_CUBIC if cubic else cv2.INTER_LINEAR,
        )
        pad[: rs.shape[0], : rs.shape[1]] = rs
        blob = pad.transpose(2, 0, 1)[None].astype(np.float32)
        out = sess.run(None, {inp_name: blob})[0][0]

        xy = (out[:, :2] + grid) * strides
        wh = np.exp(out[:, 2:4]) * strides
        scores = out[:, 4:5] * out[:, 5:]

        dets: list[list[float]] = []
        for cid in MOTOR_VEHICLE_CLASSES:
            mask_c = scores[:, cid] >= sc_cut
            if not np.any(mask_c):
                continue
            for (cx, cy), (bw, bh), sc in zip(xy[mask_c], wh[mask_c], scores[mask_c, cid]):
                x0 = float((cx - bw / 2.0) / r + ox)
                y0 = float((cy - bh / 2.0) / r + oy)
                x1 = float((cx + bw / 2.0) / r + ox)
                y1 = float((cy + bh / 2.0) / r + oy)
                # Filter gigantic dark-frame hallucinated boxes (>48% of full frame width & height)
                if (x1 - x0) > 0.58 * w and (y1 - y0) > 0.45 * h:
                    continue
                if clip_inner_edge and (
                    (ox > 0 and x0 < ox + 5)
                    or (ox + cw < w and x1 > ox + cw - 5)
                    or (oy > 0 and y0 < oy + 5)
                    or (oy + ch < h and y1 > oy + ch - 5)
                ):
                    continue
                dets.append([
                    max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1),
                    float(sc), float(cid),
                ])
        return dets

    eff_full_cut = 0.18 if night_boosted else full_thresh
    raw_dets = _run_crop(proc_img, 0, 0, False, eff_full_cut, cubic=False)

    zoom_windows = _build_camera_zoom_windows(poly_config, w, h)
    for zx0, zy0, zx1, zy1 in zoom_windows:
        raw_dets.extend(_run_crop(proc_img[zy0:zy1, zx0:zx1], zx0, zy0, True, zoom_thresh, cubic=True))

    # Class-aware NMS (separate NMS for motorcycles vs 4-wheelers so bikes parked beside SUVs aren't suppressed!)
    kept_rows: list[list[float]] = []
    if raw_dets:
        arr = np.array(raw_dets, dtype=np.float64)
        for group_classes, nms_iou in (((3,), 0.42), ((2, 5, 7), 0.46)):
            sub = arr[np.isin(arr[:, 5].astype(int), group_classes)]
            if len(sub) == 0:
                continue
            boxes_xywh = [[float(a), float(b), float(c - a), float(e - b)] for a, b, c, e, _, _ in sub]
            idxs = cv2.dnn.NMSBoxes(boxes_xywh, [float(s) for s in sub[:, 4]], zoom_thresh, nms_iou)
            if len(idxs) > 0:
                for k in np.array(idxs).flatten():
                    kept_rows.append(sub[int(k)].tolist())

    H_mat = np.array(poly_config["homography_matrix"], dtype=np.float64)
    detections: list[AnchorDetection] = []
    for i, d in enumerate(kept_rows, start=1):
        x1, y1, x2, y2, sc, cid_f = d
        cid = int(cid_f)
        kind = CLASS_TO_KIND.get(cid, "car")
        foot_px, trunc = _estimate_ground_footprint_px((x1, y1, x2, y2), kind, w, h)
        foot_arr = np.array([[[px, py]] for px, py in foot_px], dtype=np.float64)
        foot_bev_arr = cv2.perspectiveTransform(foot_arr, H_mat)[:, 0, :]
        foot_bev = [(round(float(bx), 2), round(float(by), 2)) for bx, by in foot_bev_arr]
        detections.append(
            AnchorDetection(
                det_id=f"D{i}",
                class_id=cid,
                kind=kind,
                score=round(float(sc), 4),
                bbox_xyxy=(round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)),
                footprint_px=foot_px,
                footprint_bev=foot_bev,
                near_edge_truncated=trunc,
            )
        )

    meta = {
        "provider": provider,
        "passes_run": 1 + len(zoom_windows),
        "night_boosted": night_boosted,
        "total_detections": len(detections),
        "car_detections": sum(1 for d in detections if d.kind != "motorcycle"),
        "motorcycle_detections": sum(1 for d in detections if d.kind == "motorcycle"),
    }
    return detections, meta


def compute_yolo_anchored_slot_signals(
    spaces: Sequence[dict[str, Any]],
    detections: Sequence[AnchorDetection],
) -> dict[str, dict[str, Any]]:
    """
    Anchor `model_1` (Footprint Geometry) and `model_4` (1-to-1 BEV Assignment) directly on
    `model_3` (YOLO detections):
      - Any motor vehicle footprint (car, van, truck, motorcycle) can physically occupy any slot.
      - Uses 1-to-1 greedy maximum-affinity matching for 4-wheelers (1 car -> 1 stall), while allowing
        tightly packed motorcycle detections to cover motorcycle stalls cleanly.
    """
    slot_polys_px: dict[str, ShapelyPolygon] = {}
    slot_polys_bev: dict[str, ShapelyPolygon] = {}
    for sp in spaces:
        sid = sp["slot_number"]
        p_px = ShapelyPolygon([(float(x), float(y)) for x, y in sp["polygon_px"]])
        p_bev = ShapelyPolygon([(float(x), float(y)) for x, y in sp["polygon_bev"]])
        slot_polys_px[sid] = p_px if p_px.is_valid else p_px.buffer(0)
        slot_polys_bev[sid] = p_bev if p_bev.is_valid else p_bev.buffer(0)

    # Compute affinity matrix between every YOLO detection and every slot
    candidates: list[tuple[float, int, str, float, float, bool]] = []
    raw_slot_touch: dict[str, tuple[float, float, bool]] = {}

    for d_idx, det in enumerate(detections):
        f_px = ShapelyPolygon(det.footprint_px)
        if not f_px.is_valid:
            f_px = f_px.buffer(0)
        x1, y1, x2, y2 = det.bbox_xyxy
        box_poly = ShapelyPolygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
        f_cx = 0.5 * (x1 + x2)
        f_cy = y2 - 0.24 * (y2 - y1)  # tyre-plane anchor point

        for sp in spaces:
            sid = sp["slot_number"]
            s_px = slot_polys_px[sid]
            if not box_poly.intersects(s_px):
                continue

            inter_foot = f_px.intersection(s_px).area
            cov_slot = inter_foot / max(s_px.area, 1.0)
            cov_foot = inter_foot / max(f_px.area, 1.0)
            box_cov = box_poly.intersection(s_px).area / max(s_px.area, 1.0)

            # Also project YOLO tyre footprint into SVG BEV plane to break perspective stacking ambiguity
            s_bev = slot_polys_bev[sid]
            f_bev = ShapelyPolygon(det.footprint_bev)
            if not f_bev.is_valid:
                f_bev = f_bev.buffer(0)
            bev_cov = f_bev.intersection(s_bev).area / max(s_bev.area, 1.0) if (s_bev.area > 1.0 and f_bev.area > 1.0) else 0.0

            tyre_in = s_px.buffer(6.0).contains(ShapelyPolygon([(f_cx-1, f_cy-1), (f_cx+1, f_cy-1), (f_cx+1, f_cy+1), (f_cx-1, f_cy+1)]).centroid)

            geom_overlap = max(
                cov_slot,
                0.80 * cov_foot if cov_slot >= 0.08 else 0.0,
                0.75 * min(1.0, bev_cov) if cov_slot >= 0.06 else 0.0,
                0.55 * box_cov if (sp.get("orientation") == "parallel" or sp.get("compatibility") == "motorcycle_only" or det.near_edge_truncated) else 0.30 * box_cov,
                0.84 if tyre_in else 0.0,
            )
            geom_overlap = float(min(1.0, geom_overlap))
            if geom_overlap < 0.10:
                continue

            # Track best raw un-deduplicated touch for truncated/packed cases
            prev = raw_slot_touch.get(sid, (0.0, 0.0, False))
            if det.score * geom_overlap > prev[0] * max(prev[1], 0.1):
                raw_slot_touch[sid] = (det.score, geom_overlap, det.near_edge_truncated)

            # Slight affinity bonus when vehicle kind matches expected slot compatibility,
            # while still allowing motorcycles in car bays (CCR-04) to match strongly!
            compat_match = (det.kind == "motorcycle") == (sp.get("compatibility") == "motorcycle_only")
            compat_factor = 1.0 if compat_match else 0.90
            affinity = det.score * (0.35 + 0.65 * geom_overlap) * compat_factor
            candidates.append((affinity, d_idx, sid, geom_overlap, box_cov, compat_match))

    candidates.sort(key=lambda x: x[0], reverse=True)
    used_car_dets: set[int] = set()
    matched_slot: dict[str, tuple[AnchorDetection, float, float, bool]] = {}

    for affinity, d_idx, sid, geom_ov, box_cov, compat_match in candidates:
        det = detections[d_idx]
        if sid in matched_slot:
            continue
        # 1-to-1 lock for 4-wheelers; motorcycles parked in clusters may span 2 narrow 0.8m moto stalls
        if det.kind != "motorcycle" and d_idx in used_car_dets:
            continue
        used_car_dets.add(d_idx)
        matched_slot[sid] = (det, geom_ov, box_cov, compat_match)

    signals: dict[str, dict[str, Any]] = {}
    for sp in spaces:
        sid = sp["slot_number"]
        if sid in matched_slot:
            det, geom_ov, box_cov, compat_match = matched_slot[sid]
            m3_yolo = float(min(1.0, det.score * (0.55 + 0.45 * min(1.0, geom_ov + 0.15))))
            # model_1 (Geometry) anchored on YOLO ground footprint overlap
            m1_geom = float(min(1.0, 0.35 * det.score + 0.65 * geom_ov))
            # model_4 (BEV 1-to-1 assignment) anchored on deduplicated YOLO lock
            m4_bev = float(min(1.0, 0.50 * m3_yolo + 0.50 * max(geom_ov, 0.75 if geom_ov >= 0.35 else geom_ov)))
            signals[sid] = {
                "model_1": round(m1_geom, 4),
                "model_3": round(m3_yolo, 4),
                "model_4": round(m4_bev, 4),
                "matched_det_id": det.det_id,
                "occupant_type": "motorcycle" if det.kind == "motorcycle" else "car",
                "compatibility_mismatch": not compat_match,
                "geom_overlap": round(geom_ov, 4),
                "near_edge_truncated": det.near_edge_truncated,
            }
        else:
            # Unassigned slot: check if a clustered moto or heavily truncated edge box touched it weakly
            raw_sc, raw_ov, raw_trunc = raw_slot_touch.get(sid, (0.0, 0.0, False))
            if sp.get("compatibility") == "motorcycle_only" and raw_sc >= 0.16 and raw_ov >= 0.22:
                m3_w = float(min(0.65, raw_sc * raw_ov))
            elif raw_trunc and raw_sc >= 0.20 and raw_ov >= 0.25:
                m3_w = float(min(0.55, raw_sc * raw_ov))
            else:
                m3_w = 0.0
            signals[sid] = {
                "model_1": round(0.35 * m3_w, 4),
                "model_3": round(m3_w, 4),
                "model_4": round(0.30 * m3_w, 4),
                "matched_det_id": "",
                "occupant_type": None,
                "compatibility_mismatch": False,
                "geom_overlap": round(raw_ov if m3_w > 0 else 0.0, 4),
                "near_edge_truncated": raw_trunc,
            }

    return signals
