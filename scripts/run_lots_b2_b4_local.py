#!/usr/bin/env python3
"""
scripts/run_lots_b2_b4_local.py
===============================
Main SENTRY Parking Slots Local Runner, YOLO-Priority 4-Model Engine,
Truth Check Calibration Server, and Mobile Remote Upload Receiver.

Covers all 4 official SENTRY Lot B Parking Areas (127 Total Bays):
  - Lot B1 (50 bays): College of Engineering Technology Parking Area (L1-L21, R1-R19, M1-M10)
  - Lot B2 (27 bays): STEER Hub Parking Area (L1-L11, M1-M5, R1-R11)
  - Lot B3 (23 bays): Sparta Gym Parking Area (L1-L10 [L10 PWD], M1-M4, R1-R9)
  - Lot B4 (27 bays): Albert Einstein Building Parking Area (L1-L8, R1-R10, M1-M9)

YOLO-Priority 4-Model Fusion (dynamically calibrated via Truth Check):
  - Model 1 (15%): Metric Geometry & MiDaS Elevation
  - Model 2 (10%): Contextual Slot Gap & Contrast
  - Model 3 (35%): YOLOX-L Vehicle Detection & 1-to-1 Slot Priority
  - Model 4 (40%): Top-Down SENTRY Slot + YOLO Re-Analysis
  + YOLO Vehicle Count Reconciliation + End-of-Run User Truth Check Feedback Loop
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hmac
import json
import logging
import mimetypes
import os
import re
import shutil
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    _BUNDLE_DIR = Path(sys._MEIPASS).resolve()  # type: ignore[attr-defined]
    SRC_DIR = _BUNDLE_DIR / "src"
    LOTS_DIR = _BUNDLE_DIR / "scripts" / "lots_b2_b4"
    AREA_B2_DIR = _BUNDLE_DIR / "scripts" / "area_b2"
else:
    _BUNDLE_DIR = Path(__file__).resolve().parent.parent
    SRC_DIR = _BUNDLE_DIR / "src"
    LOTS_DIR = Path(__file__).resolve().parent / "lots_b2_b4"
    AREA_B2_DIR = Path(__file__).resolve().parent / "area_b2"

for _p in (str(SRC_DIR), str(LOTS_DIR), str(AREA_B2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from parking_occupancy.runtime_paths import (  # noqa: E402
    bootstrap_frozen_workspace,
    get_models_dir,
    get_ui_dir,
    is_frozen,
)

ROOT_DIR = bootstrap_frozen_workspace()

import fusion_4model as F4  # noqa: E402
import parking_lot2 as P2  # noqa: E402
import sentry_slot_maps as SM  # noqa: E402
import slot_occupancy as SO  # noqa: E402
import topview_slots as T  # noqa: E402
import truth_calibration as TC  # noqa: E402

from parking_occupancy.backend_client import BackendClient, BackendMode  # noqa: E402
from parking_occupancy.capture import CaptureConfig, Frame  # noqa: E402
from parking_occupancy.cctv_studio_api import CCTVStudioService  # noqa: E402
from parking_occupancy.events import EventEmitter, status_confidence  # noqa: E402
from parking_occupancy.freshness import FreshnessTracker  # noqa: E402
from parking_occupancy.geometry import PhysicalStatus, PolygonMap, SpaceCompatibility, SpaceState  # noqa: E402
from parking_occupancy.smoothing import StateSmoother  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("sentry_lots_local")

REF_W, REF_H = 2048, 1536
CALIB_PATH = ROOT_DIR / "configs/model_calibration.json"
_SERVER_LOCK = threading.Lock()
_SHUTDOWN_EVENT = threading.Event()
_UI_STATE = {
    "connected_once": False,
    "last_heartbeat_ts": 0.0,
    "window_closed_ts": None,
}
_B2_REF_SLOTS_CACHE: list[SO.Slot] | None = None


def _normalize_area(area: Any) -> str:
    """Normalize lot code strictly to B1, B2, B3, or B4 (default B2)."""
    a = str(area or "B2").strip().upper()
    return a if a in ("B1", "B2", "B3", "B4") else "B2"


class _RecordingMockClient:
    """Delegate over BackendClient(BackendMode.MOCK) that captures emitted payloads."""

    def __init__(self, inner: BackendClient) -> None:
        self._inner = inner
        self.events: list[dict[str, Any]] = []

    @property
    def boot_id(self) -> str:
        return self._inner.boot_id

    def next_sequence(self, space_id: str) -> int:
        return self._inner.next_sequence(space_id)

    def post_observation(self, payload: dict[str, Any]) -> None:
        self.events.append(payload)
        self._inner.post_observation(payload)

    def post_heartbeat(self, payload: dict[str, Any]) -> None:
        self._inner.post_heartbeat(payload)

    def flush(self) -> None:
        self._inner.flush()

    def close(self) -> None:
        self._inner.close()


def _get_b2_ref_slots() -> list[SO.Slot]:
    """Build calibrated 27 Lot B2 SENTRY reference bays once for fixed-slot custom ingestion."""
    global _B2_REF_SLOTS_CACHE
    if _B2_REF_SLOTS_CACHE is None:
        ref_path = ROOT_DIR / "ui/samples/area_b2_raw.jpg"
        ref_img = cv2.imread(str(ref_path))
        if ref_img is None:
            ref_img = np.zeros((REF_H, REF_W, 3), dtype=np.uint8)
        _, slots, _, _ = SO.run_lot1(ref_img)
        _B2_REF_SLOTS_CACHE = slots
    return _B2_REF_SLOTS_CACHE


def _emit_sentry_events(config_path: Path, scored_rows: list[dict[str, Any]], dummy_img: np.ndarray) -> list[dict[str, Any]]:
    """Emit SENTRY occupancy_observation events strictly in mock mode (correlation_id=null)."""
    cfg = CaptureConfig.from_yaml(config_path)
    poly_path = cfg.polygon_config if cfg.polygon_config.is_absolute() else ROOT_DIR / cfg.polygon_config
    raw_poly = json.loads(poly_path.read_text(encoding="utf-8"))
    if "spaces" in raw_poly:
        polygon_map = PolygonMap.from_json(poly_path)
        cal_version = polygon_map.calibration_version
        uuid_by_slot = {s["slot_number"]: s["space_id"] for s in raw_poly["spaces"]}
        meta_by_id = {sp.space_id: (sp.lot_code, sp.compatibility) for sp in polygon_map.spaces}
    else:
        cal_version = str(raw_poly.get("calibration_version", "sentry-b3-slots-v2"))
        lot_c = str(raw_poly.get("lot_code", cfg.lot_code))
        uuid_by_slot = {s["slot_id"]: s["space_id"] for s in raw_poly["slots"]}
        meta_by_id = {
            s["space_id"]: (lot_c, SpaceCompatibility(s.get("compatibility", "car_only")))
            for s in raw_poly["slots"]
        }

    smoother = StateSmoother(n_to_occupied=1, n_to_available=1)
    freshness = FreshnessTracker.from_config(cfg)
    rec_client = _RecordingMockClient(BackendClient(mode=BackendMode.MOCK, config=cfg))
    emitter = EventEmitter(
        producer_id=cfg.device_id,
        model_version=cfg.model_version,
        calibration_version=cal_version,
        client=rec_client,
    )

    frame = Frame(image=dummy_img, timestamp=time.monotonic(), camera_id=cfg.camera_id, frame_index=0)
    raw_states: list[SpaceState] = []
    for r in scored_rows:
        sp_id = uuid_by_slot[r["slot_id"]]
        lot_code_val, compat_val = meta_by_id[sp_id]
        st_enum = PhysicalStatus(r["final_state"])
        conf = status_confidence(st_enum, float(r["mean"]))
        raw_states.append(
            SpaceState(
                space_id=sp_id,
                lot_code=lot_code_val,
                compatibility=compat_val,
                physical_status=st_enum,
                confidence=conf,
            )
        )

    smoothed = smoother.update(frame.timestamp, raw_states)
    final_states = freshness.apply(frame.timestamp, smoothed)
    emitter.emit_changes(frame.timestamp, final_states)
    emitter.flush()
    rec_client.close()
    return rec_client.events


def _render_check_image_generic(img_bgr: np.ndarray, scored_rows: list[dict[str, Any]], yolox_boxes: np.ndarray | None) -> np.ndarray:
    """Render photo annotation showing YOLOX boxes + SENTRY bay badges using r['anchor']."""
    vis = img_bgr.copy()
    if yolox_boxes is not None:
        for b in yolox_boxes:
            x0, y0, x1, y1, sc = int(b[0]), int(b[1]), int(b[2]), int(b[3]), float(b[4])
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 195, 255), 2)
            cv2.putText(vis, f"{sc:.2f}", (x0 + 2, max(16, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 215, 255), 1, cv2.LINE_AA)

    for r in scored_rows:
        anc = r.get("anchor")
        if not anc:
            continue
        cx, cy = int(round(anc[0])), int(round(anc[1]))
        if not (0 <= cx < vis.shape[1] and 0 <= cy < vis.shape[0]):
            continue
        col = (60, 62, 224) if r["final_id"] == 1 else (60, 175, 72)
        rad = 18 if r.get("compatibility") != "motorcycle_only" else 13
        cv2.circle(vis, (cx, cy), rad + 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, (cx, cy), rad, col, -1, cv2.LINE_AA)
        lbl = f"{r['slot_id']}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 2)
        cv2.putText(vis, lbl, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def _render_b4_perspective_blueprint(tv, slots: list[SO.Slot], vehs: list[SO.Vehicle], scored_rows: list[dict[str, Any]]) -> np.ndarray:
    """Render a clean 2048x1536 calibrated camera-plane blueprint for Lot B4 when raw photo is absent."""
    canvas = np.full((REF_H, REF_W, 3), (24, 18, 12), dtype=np.uint8)
    to_photo = SO.photo_px(tv)
    row_by_id = {r["slot_id"]: r for r in scored_rows}

    for gy in np.linspace(3.0, 29.0, 14):
        pts = to_photo([[1.5, gy], [21.0, gy]]).astype(np.int32)
        cv2.line(canvas, tuple(pts[0]), tuple(pts[1]), (42, 34, 24), 1, cv2.LINE_AA)
    for gx in np.linspace(2.0, 20.0, 10):
        pts = to_photo([[gx, 3.0], [gx, 29.0]]).astype(np.int32)
        cv2.line(canvas, tuple(pts[0]), tuple(pts[1]), (42, 34, 24), 1, cv2.LINE_AA)

    for s in slots:
        r = row_by_id[s.id]
        col = (60, 62, 224) if r["final_id"] == 1 else (65, 185, 78)
        pts = np.int32(np.round(to_photo(s.poly)))
        F4._draw_poly_alpha(canvas, pts, col, 0.25, outline=2)

    for v in vehs:
        x0, y0, x1, y1 = [int(round(q)) for q in v.box]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 200, 255), 2)
        cv2.putText(canvas, f"{v.id}:{v.kind}", (x0 + 4, max(20, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1, cv2.LINE_AA)

    for s in slots:
        r = row_by_id[s.id]
        cx, cy = to_photo(s.center[None])[0]
        F4._draw_pill_label(canvas, f"{s.id} [{r['final_id']}]", (cx, cy), scale=0.45 if s.row != "moto" else 0.35)

    cv2.rectangle(canvas, (28, 24), (920, 108), (15, 23, 42), -1)
    cv2.rectangle(canvas, (28, 24), (920, 108), (56, 189, 248), 2)
    cv2.putText(canvas, "SENTRY LOT B4 (27 BAYS: L1-L8, R1-R10, M1-M9) - ALBERT EINSTEIN BLDG", (46, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (240, 246, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Upload any Lot B4 camera image to run live YOLO-Priority 4-Model AI", (46, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (148, 220, 255), 1, cv2.LINE_AA)
    return canvas


def _render_b4_topview_blueprint(tv, slots: list[SO.Slot], vehs: list[SO.Vehicle], scored_rows: list[dict[str, Any]]) -> np.ndarray:
    """Render metric rectified topview blueprint (1380x1800) for Lot B4 when raw photo is absent."""
    canvas = np.full((tv.out_h, tv.out_w, 3), (24, 24, 24), dtype=np.uint8)
    row_by_id = {r["slot_id"]: r for r in scored_rows}
    for s in slots:
        r = row_by_id[s.id]
        col = (60, 62, 224) if r["final_id"] == 1 else (65, 185, 78)
        F4._draw_poly_alpha(canvas, s.poly * SO.PPM, col, 0.30, outline=2)
    for v in vehs:
        F4._draw_poly_alpha(canvas, v.foot * SO.PPM, (165, 175, 190), 0.35, outline=2)
        cx, cy = v.center * SO.PPM
        F4._draw_pill_label(canvas, v.id, (cx, cy), scale=0.40, fg=(255, 255, 255), bg=(55, 65, 81))
    T.scale_bar(canvas, SO.PPM, margin=48)
    return canvas


def analyze_lot(
    area_code: str,
    img_bgr: np.ndarray | None,
    out_dir: Path,
    models_dir: Path,
    prefix: str = "lot_",
    is_custom: bool = False,
    calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full SENTRY YOLO-Priority 4-model pipeline + SENTRY 2D map + mock emission for B1, B2, B3, or B4."""
    area_upper = _normalize_area(area_code)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal = calibration or TC.load_calibration(CALIB_PATH)
    weights_cur = dict(cal["weights"])
    lot_meta = SM.LOT_META[area_upper]

    if area_upper == "B1":
        if img_bgr is None:
            raise ValueError("Lot B1 requires an image frame.")
        cfg_b1 = json.loads((ROOT_DIR / "configs/polygons/area_b1.json").read_text(encoding="utf-8"))
        ref_w, ref_h = [int(v) for v in cfg_b1.get("reference_resolution", [2048, 1536])]
        oh, ow = img_bgr.shape[:2]
        orig_res = f"{ow}×{oh}"
        img_b1_ref = cv2.resize(img_bgr, (ref_w, ref_h), interpolation=cv2.INTER_LINEAR) if (ow, oh) != (ref_w, ref_h) else img_bgr

        scored, tv_raw, hm_out, kept, yolo_summary = F4.score_b1_4model(img_b1_ref, cfg_b1, models_dir, calibration=cal)
        cfg_yaml = ROOT_DIR / "configs/cameras/area_b1.yaml"
        area_title = f"SENTRY B1 — CET PARKING (50 BAYS: L1-L21, R1-R19, M1-M10){' [CUSTOM]' if is_custom else ''}"

        map_2d = SM.render_sentry_2d_map("B1", scored, yolo_summary=yolo_summary, weights=weights_cur)
        top_out = F4.render_b1_topview_overlay(tv_raw, scored)
        photo_ov = F4.render_b1_photo_overlay(img_b1_ref, scored)
        check_img = _render_check_image_generic(img_b1_ref, scored, kept[:, :5] if len(kept) else None)

        map_name = f"{prefix}2d_map.png"
        check_name = f"{prefix}check.jpg"
        hm_name = f"{prefix}heightmap.jpg"
        top_name = f"{prefix}topview.jpg"
        ov_name = f"{prefix}photo_overlay.jpg"
        cv2.imwrite(str(out_dir / map_name), map_2d)
        cv2.imwrite(str(out_dir / check_name), check_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(out_dir / hm_name), hm_out, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(out_dir / top_name), top_out, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(out_dir / ov_name), photo_ov, [cv2.IMWRITE_JPEG_QUALITY, 90])

        events = _emit_sentry_events(cfg_yaml, scored, img_b1_ref)
        ts_ms = int(time.time() * 1000)
        occ_cnt = sum(r["final_id"] == 1 for r in scored)
        tot_cnt = len(scored)
        return {
            "area": "B1",
            "building": lot_meta["building"],
            "svg_file": lot_meta["svg_file"],
            "boundary_svg": lot_meta["boundary_svg"],
            "title": area_title,
            "original_res": orig_res,
            "ref_size": [ref_w, ref_h],
            "area_m": [25.0, 18.3],
            "topview_size": [int(tv_raw.shape[1]), int(tv_raw.shape[0])],
            "occupied_count": occ_cnt,
            "available_count": sum(r["final_state"] == "available" for r in scored),
            "unknown_count": sum(r["final_state"] == "unknown" for r in scored),
            "total_slots": tot_cnt,
            "occupancy_rate": round(occ_cnt / tot_cnt * 100.0, 1) if tot_cnt else 0.0,
            "weights": weights_cur,
            "yolo_summary": yolo_summary,
            "slots": scored,
            "detected_boxes": [[round(float(x), 1) for x in b[:5]] for b in kept] if len(kept) else [],
            "emitted_events_count": len(events),
            "sample_event": events[0] if events else None,
            "map_img": map_2d,
            "overlay_urls": {
                "check": f"/outputs/lots_b2_b4/{check_name}?t={ts_ms}",
                "heightmap": f"/outputs/lots_b2_b4/{hm_name}?t={ts_ms}",
                "topview": f"/outputs/lots_b2_b4/{top_name}?t={ts_ms}",
                "photo_overlay": f"/outputs/lots_b2_b4/{ov_name}?t={ts_ms}",
                "plan": f"/outputs/lots_b2_b4/{map_name}?t={ts_ms}",
            },
            "files": {
                "2d_map": str(out_dir / map_name),
                "check": str(out_dir / check_name),
                "heightmap": str(out_dir / hm_name),
                "topview": str(out_dir / top_name),
                "photo_overlay": str(out_dir / ov_name),
            },
        }

    if area_upper == "B3":
        if img_bgr is None:
            raise ValueError("Lot B3 requires an image frame.")
        cfg_b3 = json.loads((ROOT_DIR / "configs/polygons/area_b3.json").read_text(encoding="utf-8"))
        homo_b3 = json.loads((ROOT_DIR / "configs/polygons/area_b3.homography.json").read_text(encoding="utf-8"))
        ref_w, ref_h = [int(v) for v in cfg_b3.get("image_size_px", [2576, 1932])]
        oh, ow = img_bgr.shape[:2]
        orig_res = f"{ow}×{oh}"
        img_b3_ref = cv2.resize(img_bgr, (ref_w, ref_h), interpolation=cv2.INTER_LINEAR) if (ow, oh) != (ref_w, ref_h) else img_bgr

        scored, tv_raw, hm_out, kept, _, size_m, yolo_summary = F4.score_b3_4model(img_b3_ref, cfg_b3, homo_b3, models_dir, calibration=cal)
        cfg_yaml = ROOT_DIR / "configs/cameras/area_b3.yaml"
        area_title = f"SENTRY B3 — SPARTA GYM (23 BAYS: L1-L10 PWD, M1-M4, R1-R9){' [CUSTOM]' if is_custom else ''}"

        map_2d = SM.render_sentry_2d_map("B3", scored, yolo_summary=yolo_summary, weights=weights_cur)
        top_out = F4.render_b3_topview_overlay(tv_raw, scored, homo_b3, {})
        photo_ov = F4.render_b3_photo_overlay(img_b3_ref, scored, [])
        check_img = _render_check_image_generic(img_b3_ref, scored, kept[:, :5] if len(kept) else None)

        map_name = f"{prefix}2d_map.png"
        check_name = f"{prefix}check.jpg"
        hm_name = f"{prefix}heightmap.jpg"
        top_name = f"{prefix}topview.jpg"
        ov_name = f"{prefix}photo_overlay.jpg"
        cv2.imwrite(str(out_dir / map_name), map_2d)
        cv2.imwrite(str(out_dir / check_name), check_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(out_dir / hm_name), hm_out, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(out_dir / top_name), top_out, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(out_dir / ov_name), photo_ov, [cv2.IMWRITE_JPEG_QUALITY, 90])

        events = _emit_sentry_events(cfg_yaml, scored, img_b3_ref)
        ts_ms = int(time.time() * 1000)
        occ_cnt = sum(r["final_id"] == 1 for r in scored)
        tot_cnt = len(scored)
        return {
            "area": "B3",
            "building": lot_meta["building"],
            "svg_file": lot_meta["svg_file"],
            "boundary_svg": lot_meta["boundary_svg"],
            "title": area_title,
            "original_res": orig_res,
            "ref_size": [ref_w, ref_h],
            "area_m": [round(float(size_m[0]), 1), round(float(size_m[1]), 1)],
            "topview_size": [int(tv_raw.shape[1]), int(tv_raw.shape[0])],
            "occupied_count": occ_cnt,
            "available_count": sum(r["final_state"] == "available" for r in scored),
            "unknown_count": sum(r["final_state"] == "unknown" for r in scored),
            "total_slots": tot_cnt,
            "occupancy_rate": round(occ_cnt / tot_cnt * 100.0, 1) if tot_cnt else 0.0,
            "weights": weights_cur,
            "yolo_summary": yolo_summary,
            "slots": scored,
            "detected_boxes": [[round(float(x), 1) for x in b[:5]] for b in kept] if len(kept) else [],
            "emitted_events_count": len(events),
            "sample_event": events[0] if events else None,
            "map_img": map_2d,
            "overlay_urls": {
                "check": f"/outputs/lots_b2_b4/{check_name}?t={ts_ms}",
                "heightmap": f"/outputs/lots_b2_b4/{hm_name}?t={ts_ms}",
                "topview": f"/outputs/lots_b2_b4/{top_name}?t={ts_ms}",
                "photo_overlay": f"/outputs/lots_b2_b4/{ov_name}?t={ts_ms}",
                "plan": f"/outputs/lots_b2_b4/{map_name}?t={ts_ms}",
            },
            "files": {
                "2d_map": str(out_dir / map_name),
                "check": str(out_dir / check_name),
                "heightmap": str(out_dir / hm_name),
                "topview": str(out_dir / top_name),
                "photo_overlay": str(out_dir / ov_name),
            },
        }

    orig_res = f"{REF_W}×{REF_H} (calibrated)"
    ref_w, ref_h = REF_W, REF_H
    if img_bgr is not None:
        oh, ow = img_bgr.shape[:2]
        orig_res = f"{ow}×{oh}"
        img_ref = cv2.resize(img_bgr, (REF_W, REF_H), interpolation=cv2.INTER_LINEAR) if (ow, oh) != (REF_W, REF_H) else img_bgr
        kept, live_typed, zoom_arr = F4.detect_vehicles_cached(img_ref, models_dir)
        z_at, heightmap, _ = F4.compute_midas_residuals(img_ref, models_dir)
    else:
        img_ref = None
        kept, live_typed, zoom_arr = np.empty((0, 6)), None, None
        z_at, heightmap = None, None

    if area_upper == "B2":
        if img_ref is None:
            raise ValueError("Lot B2 requires an image frame.")
        fixed_slots = _get_b2_ref_slots() if is_custom else None
        tv, slots, vehs, valid = SO.run_lot1(img_ref, live_boxes=live_typed, fixed_slots=fixed_slots, enable_stack=True)
        R, held, _ = SO.assign(slots, vehs, getattr(tv, "stacks", ()))
        to_photo = SO.photo_px(tv)
        rows_raw = SO.slot_status(
            slots, vehs, R, held, valid, to_photo, img_ref.shape,
            confirmed_free=() if is_custom else SO.LOT1_CONFIRMED_FREE,
            site_report=False if is_custom else SO.LOT1_SITE_REPORT,
        )
        top_img = T.render_topview(img_ref, tv)
        top_plain = top_img.copy()
        T.scale_bar(top_plain, SO.PPM)
        scored, yolo_summary = F4.score_lot_4model(
            "B2", tv, slots, vehs, rows_raw, R,
            img_bgr=img_ref, topview_img=top_img, z_at=z_at, live_yolox_boxes=zoom_arr, calibration=cal,
        )
        cfg_yaml = ROOT_DIR / "configs/cameras/area_b2.yaml"
        area_title = f"SENTRY B2 — STEER HUB (27 BAYS: L1-L11, M1-M5, R1-R11){' [CUSTOM]' if is_custom else ''}"
    else:
        tv, slots, vehs, valid = SO.run_lot2(img_ref if img_ref is not None else (REF_H, REF_W), live_boxes=live_typed)
        R, held, _ = SO.assign(slots, vehs)
        to_photo = SO.photo_px(tv) if img_ref is not None else None
        rows_raw = SO.slot_status(
            slots, vehs, R, held, valid,
            to_photo=to_photo, shape=img_ref.shape if img_ref is not None else None,
        )
        if img_ref is not None:
            top_img = T.render_topview(img_ref, tv)
            top_plain = top_img.copy()
            T.scale_bar(top_plain, SO.PPM)
        else:
            top_img = None
            top_plain = None
        scored, yolo_summary = F4.score_lot_4model(
            "B4", tv, slots, vehs, rows_raw, R,
            img_bgr=img_ref, topview_img=top_img, z_at=z_at, live_yolox_boxes=zoom_arr, calibration=cal,
        )
        cfg_yaml = ROOT_DIR / "configs/cameras/area_b4.yaml"
        area_title = f"SENTRY B4 — ALBERT EINSTEIN BLDG (27 BAYS: L1-L8, R1-R10, M1-M9){' [CUSTOM]' if is_custom else ''}"

    poly_path = CaptureConfig.from_yaml(cfg_yaml).polygon_config
    if not poly_path.is_absolute():
        poly_path = ROOT_DIR / poly_path
    spaces_meta = {s["slot_number"]: s for s in json.loads(poly_path.read_text(encoding="utf-8"))["spaces"]}
    to_photo_fn = SO.photo_px(tv)
    for r in scored:
        cx_m, cy_m = r["center_m"]
        ax, ay = to_photo_fn([[cx_m, cy_m]])[0]
        r["anchor"] = [round(float(np.clip(ax, 0, REF_W)), 1), round(float(np.clip(ay, 0, REF_H)), 1)]
        r["topview"] = [round(float(cx_m * SO.PPM), 1), round(float(cy_m * SO.PPM), 1)]
        sp_meta = spaces_meta[r["slot_id"]]
        r["zone"] = sp_meta.get("zone", r.get("row", ""))
        r["compatibility"] = sp_meta.get("compatibility", r.get("compatibility", ""))
        r["space_id"] = sp_meta["space_id"]
        r["svg_box"] = sp_meta.get("svg_box", r.get("svg_box"))
        r["backend_display_code"] = sp_meta.get("backend_display_code", "TBD (B-P...)")
        poly_px_cam = to_photo_fn(r["poly_m"])
        r["cam_poly"] = [[round(float(x), 1), round(float(y), 1)] for x, y in poly_px_cam]

    map_2d = SM.render_sentry_2d_map(area_upper, scored, yolo_summary=yolo_summary, weights=weights_cur)
    map_name = f"{prefix}2d_map.png"
    cv2.imwrite(str(out_dir / map_name), map_2d)

    if img_ref is not None:
        check_img = _render_check_image_generic(img_ref, scored, kept[:, :5] if len(kept) else None)
        photo_ov = F4.render_photo_overlay(img_ref, tv, slots, vehs, scored)
        top_out = top_plain
        hm_out = heightmap
    else:
        photo_ov = _render_b4_perspective_blueprint(tv, slots, vehs, scored)
        top_out = _render_b4_topview_blueprint(tv, slots, vehs, scored)
        check_img = photo_ov.copy()
        hm_out = photo_ov.copy()

    check_name = f"{prefix}check.jpg"
    hm_name = f"{prefix}heightmap.jpg"
    top_name = f"{prefix}topview.jpg"
    ov_name = f"{prefix}photo_overlay.jpg"
    cv2.imwrite(str(out_dir / check_name), check_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(out_dir / hm_name), hm_out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(out_dir / top_name), top_out, [cv2.IMWRITE_JPEG_QUALITY, 94])
    cv2.imwrite(str(out_dir / ov_name), photo_ov, [cv2.IMWRITE_JPEG_QUALITY, 92])

    dummy_frame_img = img_ref if img_ref is not None else photo_ov
    events = _emit_sentry_events(cfg_yaml, scored, dummy_frame_img)

    ts_ms = int(time.time() * 1000)
    occ_cnt = sum(r["final_id"] == 1 for r in scored)
    tot_cnt = len(scored)
    return {
        "area": area_upper,
        "building": lot_meta["building"],
        "svg_file": lot_meta["svg_file"],
        "boundary_svg": lot_meta["boundary_svg"],
        "title": area_title,
        "original_res": orig_res,
        "ref_size": [ref_w, ref_h],
        "area_m": [round(float(tv.size_m[0]), 1), round(float(tv.size_m[1]), 1)],
        "topview_size": [int(tv.out_w), int(tv.out_h)],
        "occupied_count": occ_cnt,
        "available_count": sum(r["final_state"] == "available" for r in scored),
        "unknown_count": sum(r["final_state"] == "unknown" for r in scored),
        "total_slots": tot_cnt,
        "occupancy_rate": round(occ_cnt / tot_cnt * 100.0, 1) if tot_cnt else 0.0,
        "weights": weights_cur,
        "yolo_summary": yolo_summary,
        "slots": scored,
        "detected_boxes": [[round(float(x), 1) for x in b[:5]] for b in kept] if len(kept) else [],
        "emitted_events_count": len(events),
        "sample_event": events[0] if events else None,
        "map_img": map_2d,
        "overlay_urls": {
            "check": f"/outputs/lots_b2_b4/{check_name}?t={ts_ms}",
            "heightmap": f"/outputs/lots_b2_b4/{hm_name}?t={ts_ms}",
            "topview": f"/outputs/lots_b2_b4/{top_name}?t={ts_ms}",
            "photo_overlay": f"/outputs/lots_b2_b4/{ov_name}?t={ts_ms}",
            "plan": f"/outputs/lots_b2_b4/{map_name}?t={ts_ms}",
        },
        "files": {
            "2d_map": str(out_dir / map_name),
            "check": str(out_dir / check_name),
            "heightmap": str(out_dir / hm_name),
            "topview": str(out_dir / top_name),
            "photo_overlay": str(out_dir / ov_name),
        },
    }


def _write_all_csvs(lots_dict: dict[str, Any], out_dir: Path) -> list[dict[str, Any]]:
    """Write per-lot and unified CSVs across all active SENTRY areas (B1, B2, B3, B4)."""
    all_rows: list[dict[str, Any]] = []
    for ak in ("B1", "B2", "B3", "B4"):
        if ak in lots_dict:
            slots = lots_dict[ak]["slots"]
            all_rows.extend(slots)
            F4.write_occupancy_csv(slots, out_dir / f"lot_{ak.lower()}_occupancy.csv")
            if ak == "B3":
                F4.write_occupancy_csv(slots, ROOT_DIR / "outputs/lot_b3/lot_b3_occupancy.csv")

    F4.write_occupancy_csv(all_rows, out_dir / "lot_b1_b2_b3_b4_occupancy.csv")
    F4.write_occupancy_csv(all_rows, out_dir / "lot_b2_b3_b4_occupancy.csv")
    F4.write_occupancy_csv(all_rows, out_dir / "lot_b2_b4_occupancy.csv")
    return all_rows


def run_both_lots(
    b2_image: Path,
    b4_image: Path | None,
    out_dir: Path,
    models_dir: Path,
    sync_ui_samples: bool = True,
    b3_image: Path | None = ROOT_DIR / "ui/samples/area_b3_raw.jpg",
    b1_image: Path | None = ROOT_DIR / "ui/samples/area_b1_raw.jpg",
) -> dict[str, Any]:
    """Run SENTRY YOLO-Priority 4-model pipeline on Lot B1, B2, B3, and B4 (127 total bays)."""
    t0 = time.perf_counter()
    cal = TC.load_calibration(CALIB_PATH)

    img_b1 = cv2.imread(str(b1_image)) if (b1_image is not None and Path(b1_image).is_file()) else None
    img_b2 = cv2.imread(str(b2_image))
    if img_b2 is None:
        raise FileNotFoundError(f"Cannot read Lot B2 image: {b2_image}")
    img_b3 = cv2.imread(str(b3_image)) if (b3_image is not None and Path(b3_image).is_file()) else None
    img_b4 = cv2.imread(str(b4_image)) if b4_image is not None else None

    lots_dict: dict[str, Any] = {}
    maps_list: list[np.ndarray] = []

    if img_b1 is not None:
        b1_res = analyze_lot("B1", img_b1, out_dir, models_dir, prefix="lot_b1_", is_custom=False, calibration=cal)
        maps_list.append(b1_res.pop("map_img"))
        lots_dict["B1"] = b1_res

    b2_res = analyze_lot("B2", img_b2, out_dir, models_dir, prefix="lot_b2_", is_custom=False, calibration=cal)
    maps_list.append(b2_res.pop("map_img"))
    lots_dict["B2"] = b2_res

    if img_b3 is not None:
        b3_res = analyze_lot("B3", img_b3, out_dir, models_dir, prefix="lot_b3_", is_custom=False, calibration=cal)
        maps_list.append(b3_res.pop("map_img"))
        lots_dict["B3"] = b3_res

    b4_res = analyze_lot("B4", img_b4, out_dir, models_dir, prefix="lot_b4_", is_custom=b4_image is not None, calibration=cal)
    maps_list.append(b4_res.pop("map_img"))
    lots_dict["B4"] = b4_res

    all_rows = _write_all_csvs(lots_dict, out_dir)
    tot_occ = sum(r["final_id"] == 1 for r in all_rows)
    tot_avail = sum(r["final_id"] == 0 for r in all_rows)
    tot_all = len(all_rows)
    w = cal["weights"]
    summary_txt = (
        f"SENTRY PARKING SLOTS (B1-B4)  |  {tot_occ}/{tot_all} OCCUPIED ({tot_avail} AVAILABLE)  |  "
        f"YOLO Priority ({int((w['model_3']+w['model_4'])*100)}%): M3_YOLO={w['model_3']:.2f} + M4_TopDown={w['model_4']:.2f}"
    )
    combined_map = SM.render_combined_sentry_map(maps_list, summary_txt)
    combined_map_path = out_dir / "lot_b1_b2_b3_b4_combined_2d_map.png"
    cv2.imwrite(str(combined_map_path), combined_map)
    cv2.imwrite(str(out_dir / "lot_b2_b3_b4_combined_2d_map.png"), combined_map)
    cv2.imwrite(str(out_dir / "lot_b2_b4_combined_2d_map.png"), combined_map)

    if sync_ui_samples:
        ui_samples = ROOT_DIR / "ui/samples"
        ui_samples.mkdir(parents=True, exist_ok=True)
        for ak in ("b1", "b2", "b3", "b4"):
            for suffix in ("2d_map.png", "topview.jpg", "photo_overlay.jpg", "check.jpg", "heightmap.jpg"):
                src_f = out_dir / f"lot_{ak}_{suffix}"
                if src_f.exists():
                    shutil.copy2(src_f, ui_samples / f"lot_{ak}_{suffix}")
        for cname in (
            "lot_b1_b2_b3_b4_combined_2d_map.png",
            "lot_b2_b3_b4_combined_2d_map.png",
            "lot_b2_b4_combined_2d_map.png",
        ):
            src_c = out_dir / cname
            if src_c.exists():
                shutil.copy2(src_c, ui_samples / cname)
        shutil.copy2(out_dir / "lot_b2_2d_map.png", ui_samples / "area_b2_plan.png")
        shutil.copy2(out_dir / "lot_b2_topview.jpg", ui_samples / "area_b2_topview.jpg")
        shutil.copy2(out_dir / "lot_b2_check.jpg", ui_samples / "area_b2_check.jpg")
        shutil.copy2(out_dir / "lot_b2_heightmap.jpg", ui_samples / "area_b2_heightmap.jpg")
        shutil.copy2(out_dir / "lot_b4_photo_overlay.jpg", ui_samples / "lot_b4_perspective.png")

    elapsed_s = round(time.perf_counter() - t0, 2)
    emitted_tot = sum(v["emitted_events_count"] for v in lots_dict.values())
    report = {
        "ok": True,
        "elapsed_s": elapsed_s,
        "weights": dict(cal["weights"]),
        "calibration": cal,
        "totals": {
            "total_slots": tot_all,
            "occupied": tot_occ,
            "available": tot_avail,
            "occupancy_rate": round(tot_occ / tot_all * 100.0, 1) if tot_all else 0.0,
            "emitted_events_count": emitted_tot,
        },
        "lots": lots_dict,
        "csv_path": str(out_dir / "lot_b1_b2_b3_b4_occupancy.csv"),
        "combined_2d_map_path": str(combined_map_path),
    }
    (out_dir / "sentry_b2_b4_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def print_summary(report: dict[str, Any]) -> None:
    """Print unified 127-row SENTRY YOLO-Priority audit summary and paths."""
    tot = report["totals"]
    w = report["weights"]
    parts = [f"{ak}={report['lots'][ak]['occupied_count']}/{report['lots'][ak]['total_slots']}" for ak in ("B1", "B2", "B3", "B4") if ak in report["lots"]]
    print("\n================ SENTRY PARKING SLOTS (B1-B4) — YOLO-PRIORITY 4-MODEL AUDIT ================")
    print(f"Elapsed     : {report['elapsed_s']}s  (ONNX cached session)")
    print(f"Weights     : M1(Geom)={w['model_1']:.2f}  M2(Ctx)={w['model_2']:.2f}  M3(YOLO)={w['model_3']:.2f}  M4(TopDown)={w['model_4']:.2f}")
    print(f"Summary     : Total={tot['occupied']}/{tot['total_slots']} Occupied ({tot['occupancy_rate']}%) | {' | '.join(parts)}")
    for ak in ("B1", "B2", "B3", "B4"):
        if ak in report["lots"]:
            ys = report["lots"][ak].get("yolo_summary", {})
            print(f"  Lot {ak} ({report['lots'][ak]['building']}): YOLO_raw={ys.get('yolo_raw_count')} -> target={ys.get('effective_vehicle_count')} -> final_occ={report['lots'][ak]['occupied_count']}/{report['lots'][ak]['total_slots']}")
    print("-" * 104)
    print(f"CSV Output  : {report['csv_path']}")
    print(f"2D Combined : {report['combined_2d_map_path']}")
    print("============================================================================================\n")


def run_cli_truth_check(report: dict[str, Any], out_dir: Path) -> None:
    """Interactive end-of-pipeline CLI Truth Check prompt to collect user ground truth and improve model."""
    print("\n--- SENTRY END-OF-RUN TRUTH CHECK (Model Improvement) ---")
    area_in = input("Enter lot area to verify [B1/B2/B3/B4] (or press Enter to skip): ").strip().upper()
    if not area_in or area_in not in report["lots"]:
        print("Truth check skipped.")
        return
    lot = report["lots"][area_in]
    print(f"Current AI analysis for Lot {area_in}: {lot['occupied_count']}/{lot['total_slots']} Occupied.")
    cnt_str = input(f"Actual total vehicles in Lot {area_in} [Enter={lot['occupied_count']}]: ").strip()
    actual_cnt = int(cnt_str) if cnt_str.isdigit() else None

    overrides_str = input("Enter any slot corrections (e.g. L3=1,M2=0) or press Enter if slot states are exact: ").strip()
    truths = {r["slot_id"]: int(r["final_id"]) for r in lot["slots"]}
    if overrides_str:
        for pair in overrides_str.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                truths[k.strip().upper()] = 1 if v.strip() in ("1", "occupied", "occ", "true") else 0

    ys = lot.get("yolo_summary", {})
    upd = TC.apply_truth_check_update(
        calib_path=CALIB_PATH,
        history_path=out_dir / "truth_history.jsonl",
        area_code=area_in,
        current_rows=lot["slots"],
        slot_truths=truths,
        yolo_car_count=int(ys.get("yolo_car_count", lot["occupied_count"])),
        yolo_moto_count=int(ys.get("yolo_moto_count", 0)),
        effective_car_count=int(ys.get("effective_vehicle_count", lot["occupied_count"])) - int(ys.get("yolo_moto_count", 0)),
        actual_vehicle_count=actual_cnt,
        note="CLI Truth Check",
    )
    tr = upd["truth_report"]
    print(f"Truth Check Saved! Accuracy: {tr['accuracy_before_pct']}% -> {tr['accuracy_after_pct']}% | New Weights: {tr['weights_after']}")


def _sanitize_upload_filename(filename: str, area: str) -> str:
    base = Path(str(filename or f"upload_{area.lower()}.jpg")).name
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return clean or f"upload_{area.lower()}.jpg"


def _save_uploaded_image(
    uploads_dir: Path,
    area: str,
    filename: str,
    raw_bytes: bytes,
    img_bgr: np.ndarray,
    note: str = "",
) -> dict[str, Any]:
    uploads_dir.mkdir(parents=True, exist_ok=True)
    area_upper = _normalize_area(area)
    safe_name = _sanitize_upload_filename(filename, area_upper)
    now_utc = datetime.now(timezone.utc)
    upload_id = f"{now_utc.strftime('%Y%m%d_%H%M%S')}_{area_upper}_{uuid.uuid4().hex[:6]}"
    img_name = f"{upload_id}.jpg"
    img_path = uploads_dir / img_name
    ok = cv2.imwrite(str(img_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        img_path.write_bytes(raw_bytes)
    meta = {
        "id": upload_id,
        "area": area_upper,
        "filename": safe_name,
        "saved_file": img_name,
        "saved_path": str(img_path),
        "image_url": f"/outputs/lots_b2_b4/uploads/{img_name}",
        "width": int(img_bgr.shape[1]),
        "height": int(img_bgr.shape[0]),
        "size_bytes": int(img_path.stat().st_size),
        "uploaded_at": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": str(note or "").strip()[:240],
        "analyzed": False,
        "summary": None,
    }
    (uploads_dir / f"{upload_id}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _list_uploads(uploads_dir: Path, limit: int = 30) -> list[dict[str, Any]]:
    if not uploads_dir.exists():
        return []
    items: list[dict[str, Any]] = []
    for mp in uploads_dir.glob("*.meta.json"):
        try:
            items.append(json.loads(mp.read_text(encoding="utf-8")))
        except Exception:
            continue
    items.sort(key=lambda x: str(x.get("uploaded_at", "")), reverse=True)
    return items[:limit]


def _decode_image_payload(body: dict[str, Any]) -> tuple[bytes, np.ndarray]:
    b64 = str(body.get("image_base64") or "")
    if not b64:
        raise ValueError("Missing image_base64 payload.")
    if "," in b64 and b64.startswith("data:"):
        b64 = b64.split(",", 1)[1]
    raw = base64.b64decode(b64)
    img_bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Could not decode image payload.")
    return raw, img_bgr


def _create_http_server(
    host: str,
    port: int,
    out_dir: Path,
    models_dir: Path,
    latest_report: dict[str, Any],
    token: str = "",
    allow_origin: str = "*",
) -> ThreadingHTTPServer:
    """Create configured HTTP receiver supporting UI, CORS, auth, /healthz, /readyz, CCTV 3-Cam Studio & Truth-Check."""
    ui_dir = get_ui_dir().resolve()
    outputs_root = (ROOT_DIR / "outputs").resolve()
    outputs_root.mkdir(parents=True, exist_ok=True)
    uploads_dir = (out_dir / "uploads").resolve()
    uploads_dir.mkdir(parents=True, exist_ok=True)
    started_at_monotonic = time.monotonic()
    started_at_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    state_holder: dict[str, Any] = {"report": latest_report, "custom_lots": {}, "cctv_studio": None, "studio_error": None}
    studio_init_lock = threading.Lock()

    def _get_cctv_studio() -> CCTVStudioService:
        if state_holder["cctv_studio"] is None:
            with studio_init_lock:
                if state_holder["cctv_studio"] is None:
                    try:
                        state_holder["cctv_studio"] = CCTVStudioService(ROOT_DIR)
                        state_holder["studio_error"] = None
                    except Exception as exc:
                        state_holder["studio_error"] = str(exc)
                        raise
        return state_holder["cctv_studio"]

    threading.Thread(target=lambda: _get_cctv_studio(), daemon=True).start()
    expected_token = str(token or "").strip()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            try:
                logger.info("%s - %s", self.address_string(), format % args)
            except Exception:
                pass

        def _write_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", allow_origin or "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Content-Type, Authorization, X-Sentry-Token, ngrok-skip-browser-warning",
            )
            self.send_header("Access-Control-Expose-Headers", "Content-Disposition")
            self.send_header("Access-Control-Max-Age", "86400")

        def _is_authorized(self, query_params: dict[str, list[str]]) -> bool:
            if not expected_token:
                return True
            hdr_tok = str(self.headers.get("X-Sentry-Token") or "").strip()
            auth_hdr = str(self.headers.get("Authorization") or "").strip()
            bearer_tok = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
            qs_tok = str((query_params.get("token") or [""])[0]).strip()
            for cand in (hdr_tok, bearer_tok, qs_tok):
                if cand and hmac.compare_digest(cand, expected_token):
                    return True
            return False

        def _send_bytes(self, status: int, data: bytes, ctype: str, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._write_cors_headers()
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            self._send_bytes(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

        def _send_file(self, base_dir: Path, rel_path: str) -> None:
            clean_rel = urllib.parse.unquote(rel_path).lstrip("/") or "index.html"
            candidate = (base_dir / clean_rel).resolve()
            if base_dir not in candidate.parents and candidate != base_dir:
                self._send_json(403, {"ok": False, "error": "Forbidden"})
                return
            if not candidate.is_file():
                self._send_json(404, {"ok": False, "error": "Not Found"})
                return
            ctype, _ = mimetypes.guess_type(str(candidate))
            self._send_bytes(200, candidate.read_bytes(), ctype or "application/octet-stream")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self._write_cors_headers()
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/healthz":
                self._send_json(200, {"ok": True, "status": "alive", "uptime_s": round(time.monotonic() - started_at_monotonic, 1)})
                return
            if parsed.path == "/readyz":
                ready = state_holder["cctv_studio"] is not None
                code = 200 if ready else 503
                self._send_json(code, {
                    "ok": ready,
                    "status": "ready" if ready else "warming_up",
                    "error": state_holder["studio_error"],
                    "uptime_s": round(time.monotonic() - started_at_monotonic, 1),
                })
                return
            if parsed.path == "/api/health":
                _UI_STATE["connected_once"] = True
                _UI_STATE["last_heartbeat_ts"] = time.monotonic()
                _UI_STATE["window_closed_ts"] = None
                cal = TC.load_calibration(CALIB_PATH)
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "mode": "sentry_cctv_v3_obsidian",
                        "auth_required": bool(expected_token),
                        "authenticated": self._is_authorized(qs),
                        "studio_ready": state_holder["cctv_studio"] is not None,
                        "frozen_exe": is_frozen(),
                        "uptime_s": round(time.monotonic() - started_at_monotonic, 1),
                        "uploads_dir": str(uploads_dir),
                        "weights": cal["weights"],
                        "truth_submissions": cal["stats"].get("submissions", 0),
                    },
                )
                return
            if parsed.path.startswith(("/api/", "/outputs/")) and not self._is_authorized(qs):
                self._send_json(401, {"ok": False, "error": "Invalid or missing access token."})
                return
            if parsed.path == "/api/system/deploy-info":
                studio = _get_cctv_studio()
                self._send_json(200, {
                    "ok": True,
                    "service": "sentry-parking-occupancy",
                    "wire_contract": "CANDIDATE-2026-10-30.2",
                    "schema_version": "1.0.0",
                    "backend_mode": os.environ.get("BACKEND_MODE", "mock").strip().lower() or "mock",
                    "backend_api_base_url": os.environ.get("BACKEND_API_BASE_URL", ""),
                    "frozen_exe": is_frozen(),
                    "bind_host": host,
                    "bind_port": port,
                    "started_at": started_at_iso,
                    "uptime_s": round(time.monotonic() - started_at_monotonic, 1),
                    "data_root": str(ROOT_DIR),
                    "models_dir": str(studio.engine.models_dir),
                    "cctv_seed_dir": str(studio.cctv_dir),
                    "cameras_count": len(studio.engine.site.cameras_by_id),
                    "canonical_slots_count": 127,
                    "auth_enabled": bool(expected_token),
                })
                return
            if parsed.path == "/api/cctv/csv":
                lot_q = str((qs.get("lot") or [""])[0]).strip().upper() or None
                fname, csv_text = _get_cctv_studio().export_live_lot_csv(lot_q)
                self._send_bytes(
                    200,
                    csv_text.encode("utf-8"),
                    "text/csv; charset=utf-8",
                    {"Content-Disposition": f'attachment; filename="{fname}"'},
                )
                return
            if parsed.path == "/api/lots":
                rep = dict(state_holder["report"])
                rep["calibration"] = TC.load_calibration(CALIB_PATH)
                self._send_json(200, rep)
                return
            if parsed.path == "/api/calibration":
                self._send_json(200, {"ok": True, "calibration": TC.load_calibration(CALIB_PATH)})
                return
            if parsed.path == "/api/uploads":
                self._send_json(200, {"ok": True, "uploads": _list_uploads(uploads_dir)})
                return
            if parsed.path == "/api/cctv/state":
                cam_q = str((qs.get("camera_id") or ["cam-area-b2-01"])[0]).strip()
                self._send_json(200, _get_cctv_studio().get_studio_state(cam_q))
                return
            if parsed.path == "/api/csv":
                for cname in ("lot_b1_b2_b3_b4_occupancy.csv", "lot_b2_b3_b4_occupancy.csv", "lot_b2_b4_occupancy.csv"):
                    csv_file = out_dir / cname
                    if csv_file.is_file():
                        self._send_bytes(
                            200,
                            csv_file.read_bytes(),
                            "text/csv; charset=utf-8",
                            {"Content-Disposition": f'attachment; filename="{cname}"'},
                        )
                        return
                self._send_json(404, {"ok": False, "error": "CSV not found"})
                return
            if parsed.path.startswith("/outputs/"):
                self._send_file(outputs_root, parsed.path[len("/outputs/"):])
                return
            self._send_file(ui_dir, parsed.path)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if not self._is_authorized(qs):
                self._send_json(401, {"ok": False, "error": "Invalid or missing access token."})
                return
            if parsed.path not in (
                "/api/upload",
                "/api/analyze",
                "/api/truth-check",
                "/api/calibration/reset",
                "/api/cctv/evaluate",
                "/api/cctv/three-view",
                "/api/cctv/geometry/save",
                "/api/cctv/truth-check",
                "/api/cctv/dataset/capture",
                "/api/cctv/reference/refresh",
                "/api/system/shutdown",
                "/api/system/window-closed",
            ):
                self._send_json(404, {"ok": False, "error": "Not Found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0 or length > 32 * 1024 * 1024:
                    self._send_json(400, {"ok": False, "error": "Invalid body length."})
                    return
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

                if parsed.path == "/api/system/shutdown":
                    logger.info("Received /api/system/shutdown request from UI window.")
                    self._send_json(200, {"ok": True, "shutting_down": True, "message": "SENTRY system shutting down."})
                    _SHUTDOWN_EVENT.set()
                    srv_ref = self.server

                    def _deferred_stop() -> None:
                        time.sleep(0.20)
                        try:
                            srv_ref.shutdown()
                        except Exception:
                            pass

                    threading.Thread(target=_deferred_stop, daemon=True).start()
                    return

                if parsed.path == "/api/system/window-closed":
                    _UI_STATE["window_closed_ts"] = time.monotonic()
                    self._send_json(200, {"ok": True})
                    return

                if parsed.path == "/api/cctv/evaluate":
                    cam_id = str(body.get("camera_id") or "cam-area-b2-01").strip()
                    src_mode = str(body.get("source_mode") or "with-vehicle").strip()
                    rtsp_url = str(body.get("rtsp_url") or "").strip()
                    img_b64 = str(body.get("image_base64") or "")
                    res = _get_cctv_studio().evaluate_camera_live(
                        cam_id,
                        source_mode=src_mode,
                        rtsp_url=rtsp_url,
                        image_base64=img_b64,
                        include_peer_cameras=bool(body.get("include_peer_cameras", True)),
                        force_refresh=bool(body.get("force_refresh", False)),
                    )
                    self._send_json(200, res)
                    return

                if parsed.path == "/api/cctv/three-view":
                    preset_id = str(body.get("preset_id") or "CAMPUS_3CAM").strip()
                    cam_ids = body.get("camera_ids")
                    src_mode = str(body.get("source_mode") or "with-vehicle").strip()
                    force_ref = bool(body.get("force_refresh", False))
                    res = _get_cctv_studio().evaluate_three_camera_view(
                        preset_id=preset_id,
                        camera_ids=cam_ids if isinstance(cam_ids, list) else None,
                        source_mode=src_mode,
                        force_refresh=force_ref,
                    )
                    self._send_json(200, res)
                    return

                if parsed.path == "/api/cctv/geometry/save":
                    cam_id = str(body.get("camera_id") or "cam-area-b2-01").strip()
                    spaces_px = body.get("spaces_px") or {}
                    res = _get_cctv_studio().save_updated_geometry(
                        cam_id,
                        spaces_px,
                        bump_version=bool(body.get("bump_version", True)),
                    )
                    self._send_json(200 if res.get("ok") else 400, res)
                    return

                if parsed.path == "/api/cctv/truth-check":
                    cam_id = str(body.get("camera_id") or "cam-area-b2-01").strip()
                    slot_truths = body.get("slot_truths") or {}
                    note = str(body.get("note") or "")
                    res = _get_cctv_studio().apply_camera_truth_check(cam_id, slot_truths, note=note)
                    self._send_json(200, res)
                    return

                if parsed.path == "/api/cctv/dataset/capture":
                    cam_id = str(body.get("camera_id") or "cam-area-b2-01").strip()
                    force_keep = bool(body.get("force_keep", False))
                    note = str(body.get("note") or "")
                    res = _get_cctv_studio().capture_diverse_dataset_frame(cam_id, force_keep=force_keep, note=note)
                    self._send_json(200, res)
                    return

                if parsed.path == "/api/cctv/reference/refresh":
                    cam_id = str(body.get("camera_id") or "cam-area-b2-01").strip()
                    res = _get_cctv_studio().refresh_empty_reference_from_vacant(cam_id)
                    self._send_json(200, res)
                    return

                if parsed.path == "/api/calibration/reset":
                    with _SERVER_LOCK:
                        fresh = TC.default_calibration_state()
                        TC.save_calibration(CALIB_PATH, fresh)
                    self._send_json(200, {"ok": True, "calibration": fresh})
                    return

                if parsed.path == "/api/truth-check":
                    area = _normalize_area(body.get("area"))
                    slot_truths = body.get("slot_truths") or {}
                    if not isinstance(slot_truths, dict) or not slot_truths:
                        self._send_json(400, {"ok": False, "error": "slot_truths dictionary is required."})
                        return
                    actual_cnt = body.get("actual_vehicle_count")
                    if actual_cnt is not None:
                        actual_cnt = int(actual_cnt)
                    is_custom_target = bool(body.get("is_custom")) and area in state_holder["custom_lots"]
                    note = str(body.get("note") or "")
                    upload_id = str(body.get("upload_id") or "")

                    with _SERVER_LOCK:
                        target_lot = state_holder["custom_lots"][area] if is_custom_target else state_holder["report"]["lots"].get(area)
                        if not target_lot:
                            self._send_json(404, {"ok": False, "error": f"Lot {area} not loaded."})
                            return
                        ys = target_lot.get("yolo_summary") or {}
                        yolo_car = int(ys.get("yolo_car_count", target_lot["occupied_count"]))
                        yolo_moto = int(ys.get("yolo_moto_count", 0))
                        eff_car = max(0, int(ys.get("effective_vehicle_count", yolo_car + yolo_moto)) - yolo_moto)

                        upd = TC.apply_truth_check_update(
                            calib_path=CALIB_PATH,
                            history_path=out_dir / "truth_history.jsonl",
                            area_code=area,
                            current_rows=target_lot["slots"],
                            slot_truths=slot_truths,
                            yolo_car_count=yolo_car,
                            yolo_moto_count=yolo_moto,
                            effective_car_count=eff_car,
                            actual_vehicle_count=actual_cnt,
                            note=note,
                            upload_id=upload_id,
                        )
                        new_rows = upd["rows"]
                        occ_cnt = sum(r["final_id"] == 1 for r in new_rows)
                        tot_cnt = len(new_rows)
                        target_lot["slots"] = new_rows
                        target_lot["occupied_count"] = occ_cnt
                        target_lot["available_count"] = sum(r["final_state"] == "available" for r in new_rows)
                        target_lot["occupancy_rate"] = round(occ_cnt / tot_cnt * 100.0, 1) if tot_cnt else 0.0
                        target_lot["weights"] = upd["calibration"]["weights"]
                        target_lot["yolo_summary"] = upd["yolo_summary"]

                        prefix_map = f"custom_{area.lower()}_" if is_custom_target else f"lot_{area.lower()}_"
                        map_name = f"{prefix_map}2d_map.png"
                        map_2d = SM.render_sentry_2d_map(area, new_rows, yolo_summary=upd["yolo_summary"], weights=upd["calibration"]["weights"])
                        cv2.imwrite(str(out_dir / map_name), map_2d)
                        ts_ms = int(time.time() * 1000)
                        target_lot["overlay_urls"]["plan"] = f"/outputs/lots_b2_b4/{map_name}?t={ts_ms}"

                        if not is_custom_target:
                            state_holder["report"]["weights"] = upd["calibration"]["weights"]
                            state_holder["report"]["calibration"] = upd["calibration"]
                            all_rows = _write_all_csvs(state_holder["report"]["lots"], out_dir)
                            state_holder["report"]["totals"]["occupied"] = sum(r["final_id"] == 1 for r in all_rows)
                            state_holder["report"]["totals"]["available"] = sum(r["final_id"] == 0 for r in all_rows)
                            state_holder["report"]["totals"]["occupancy_rate"] = round(
                                state_holder["report"]["totals"]["occupied"] / max(len(all_rows), 1) * 100.0, 1
                            )
                            (out_dir / "sentry_b2_b4_report.json").write_text(json.dumps(state_holder["report"], indent=2), encoding="utf-8")

                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "truth_report": upd["truth_report"],
                            "calibration": upd["calibration"],
                            "lot": target_lot,
                        },
                    )
                    return

                if parsed.path == "/api/upload":
                    area = _normalize_area(body.get("area"))
                    filename = str(body.get("filename") or f"upload_{area.lower()}.jpg")
                    note = str(body.get("note") or "")
                    try:
                        raw, img_bgr = _decode_image_payload(body)
                    except Exception as exc:
                        self._send_json(400, {"ok": False, "error": str(exc)})
                        return
                    with _SERVER_LOCK:
                        meta = _save_uploaded_image(uploads_dir, area, filename, raw, img_bgr, note)
                    logger.info("Saved remote upload %s (%dx%d, %d bytes) for Lot %s", meta["id"], meta["width"], meta["height"], meta["size_bytes"], area)
                    self._send_json(200, {"ok": True, "upload": meta})
                    return

                # /api/analyze
                upload_id_req = str(body.get("upload_id") or "").strip()
                if upload_id_req:
                    if not re.fullmatch(r"[A-Za-z0-9_.-]+", upload_id_req):
                        self._send_json(400, {"ok": False, "error": "Invalid upload_id."})
                        return
                    meta_path = (uploads_dir / f"{upload_id_req}.meta.json").resolve()
                    img_path = (uploads_dir / f"{upload_id_req}.jpg").resolve()
                    if not meta_path.is_file() or not img_path.is_file():
                        self._send_json(404, {"ok": False, "error": f"Upload '{upload_id_req}' not found."})
                        return
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    img_bgr = cv2.imread(str(img_path))
                    if img_bgr is None:
                        self._send_json(400, {"ok": False, "error": "Saved upload image could not be read."})
                        return
                    area = _normalize_area(body.get("area") or meta.get("area"))
                    filename = str(meta.get("filename") or f"{upload_id_req}.jpg")
                else:
                    area = _normalize_area(body.get("area"))
                    filename = str(body.get("filename") or f"custom_{area.lower()}.jpg")
                    note = str(body.get("note") or "")
                    try:
                        raw, img_bgr = _decode_image_payload(body)
                    except Exception as exc:
                        self._send_json(400, {"ok": False, "error": str(exc)})
                        return
                    meta = None

                with _SERVER_LOCK:
                    if meta is None:
                        meta = _save_uploaded_image(uploads_dir, area, filename, raw, img_bgr, note)
                    cal = TC.load_calibration(CALIB_PATH)
                    res = analyze_lot(
                        area_code=area,
                        img_bgr=img_bgr,
                        out_dir=out_dir,
                        models_dir=models_dir,
                        prefix=f"custom_{area.lower()}_",
                        is_custom=True,
                        calibration=cal,
                    )
                    res.pop("map_img", None)
                    res["source_filename"] = filename
                    state_holder["custom_lots"][area] = res

                    combined_slots: list[dict[str, Any]] = []
                    for ak in ("B1", "B2", "B3", "B4"):
                        if ak == area:
                            combined_slots.extend(res["slots"])
                        elif ak in state_holder["report"]["lots"]:
                            combined_slots.extend(state_holder["report"]["lots"][ak]["slots"])
                    F4.write_occupancy_csv(res["slots"], out_dir / f"custom_{area.lower()}_occupancy.csv")
                    F4.write_occupancy_csv(combined_slots, out_dir / "lot_b1_b2_b3_b4_occupancy.csv")
                    F4.write_occupancy_csv(combined_slots, out_dir / "lot_b2_b3_b4_occupancy.csv")

                    meta["analyzed"] = True
                    meta["area"] = area
                    meta["summary"] = {
                        "occupied_count": res["occupied_count"],
                        "available_count": res["available_count"],
                        "total_slots": res["total_slots"],
                        "occupancy_rate": res["occupancy_rate"],
                    }
                    meta["overlay_urls"] = res["overlay_urls"]
                    meta["csv_path"] = str(out_dir / "lot_b1_b2_b3_b4_occupancy.csv")
                    (uploads_dir / f"{meta['id']}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                    res["upload"] = meta
                    res["calibration"] = cal
                    res["ok"] = True
                self._send_json(200, res)
            except Exception as exc:
                logger.exception("Error handling POST %s", parsed.path)
                self._send_json(500, {"ok": False, "error": str(exc)})

    return ThreadingHTTPServer((host, port), _Handler)


def _serve_http(
    host: str,
    port: int,
    out_dir: Path,
    models_dir: Path,
    latest_report: dict[str, Any],
    token: str = "",
    allow_origin: str = "*",
) -> None:
    server = _create_http_server(host, port, out_dir, models_dir, latest_report, token=token, allow_origin=allow_origin)
    uploads_dir = (out_dir / "uploads").resolve()
    logger.info("-----------------------------------------------------------------")
    logger.info("SENTRY B1-B4 Receiver & Truth-Check Server on http://%s:%d", host, port)
    logger.info("Uploads Dir : %s", uploads_dir)
    logger.info("Calibration : %s", CALIB_PATH)
    logger.info("CORS Origin : %s  |  Token Auth: %s", allow_origin or "*", "ENABLED" if str(token or "").strip() else "DISABLED")
    logger.info("Tunnel (CF) : cloudflared tunnel --url http://%s:%d", host, port)
    logger.info("-----------------------------------------------------------------")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze SENTRY Lots B1, B2, B3 & B4 with YOLO-priority 4-model fusion & Truth Check.")
    ap.add_argument("--b1-image", type=Path, default=ROOT_DIR / "ui/samples/area_b1_raw.jpg")
    ap.add_argument("--b2-image", type=Path, default=ROOT_DIR / "ui/samples/area_b2_raw.jpg")
    ap.add_argument("--b3-image", type=Path, default=ROOT_DIR / "ui/samples/area_b3_raw.jpg")
    ap.add_argument("--b4-image", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT_DIR / "outputs/lots_b2_b4")
    ap.add_argument("--models", type=Path, default=ROOT_DIR / "models")
    ap.add_argument("--truth-check", action="store_true", help="Prompt interactively for Ground Truth verification after analysis")
    ap.add_argument("--serve", action="store_true", help="Start HTTP server after running initial audit")
    ap.add_argument("--skip-initial-run", action="store_true", help="With --serve, reuse cached sentry_b2_b4_report.json if present")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--token", default=os.environ.get("SENTRY_UPLOAD_TOKEN", ""))
    ap.add_argument("--allow-origin", default="*")
    args = ap.parse_args()

    cached_report = args.out / "sentry_b2_b4_report.json"
    if args.serve and args.skip_initial_run and cached_report.is_file():
        logger.info("Loading cached baseline report for instant server startup: %s", cached_report)
        report = json.loads(cached_report.read_text(encoding="utf-8"))
    else:
        report = run_both_lots(
            b2_image=args.b2_image,
            b4_image=args.b4_image,
            out_dir=args.out,
            models_dir=args.models,
            sync_ui_samples=True,
            b3_image=args.b3_image,
            b1_image=args.b1_image,
        )
        print_summary(report)
        if args.truth_check:
            run_cli_truth_check(report, args.out)

    if args.serve:
        _serve_http(args.host, args.port, args.out, args.models, report, token=args.token, allow_origin=args.allow_origin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
