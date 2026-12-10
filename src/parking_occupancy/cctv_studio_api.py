"""
cctv_studio_api.py — Live Multi-Camera CCTV Feed, Interactive Geometry Editor,
Truth-Check Active Learning, Dataset Frame Sampler, & Health Monitor API Service.

Powers the live 10-camera CCTV Studio inside `ui/index.html` and `scripts/run_lots_b2_b4_local.py`:
  1. Live Frame Acquisition: RTSP stream grab (`cv2.VideoCapture` with timeout), uploaded snapshot,
     or BatSU seed frame (`with-vehicle` / `empty-parking`).
  2. YOLO-Anchored Multi-Camera Inference (`CCTVEngine`, `sentry-4model-yolo-anchored-v3`) +
     `CameraHealthMonitor` diagnostics + OSD counter OCR.
  3. Interactive Polygon Geometry Save & Validation (`validate_cctv_polygon_file`), automatic
     `polygon_bev` homography re-projection, and `calibration_version` bump.
  4. Interactive Slot Truth-Check (`TruthCheckStore` bounded `|bias| <= 0.15` + reviewed frame
     logging toward the >=200 reviewed-frames per-camera head gate + `retrain_loop` gate check).
  5. Diverse Dataset Frame Capture (`AdaptiveFrameSampler` 64-bit dHash + lighting slice +
     `SEC-02` `blur_plates_and_faces`).
  6. One-Click Empty Reference Refresh (updates `engine.empty_refs_by_cam[camera_id]` from currently
     vacant slots so shadow-invariant NCC/LAB chroma features adapt immediately).
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from parking_occupancy.cctv_engine import CCTVEngine, CameraFrameInput, TruthCheckStore
from parking_occupancy.data_engine import (
    AdaptiveFrameSampler,
    apply_visual_model_mask,
    blur_plates_and_faces,
    classify_lighting_slice,
    compute_dhash,
)
from parking_occupancy.health_monitors import CameraHealthMonitor
from parking_occupancy.models.slot_classifier import MIN_REVIEWED_FRAMES_FOR_PER_CAMERA_HEAD, warp_slot_crop
from parking_occupancy.models.yolo_anchor import detect_yolo_anchored
from parking_occupancy.runtime_paths import get_cctv_seed_dir, get_svg_dir
from parking_occupancy.site_model import validate_cctv_polygon_file
from parking_occupancy.svg_parser import parse_sentry_svg


# Optimized 3-Camera Presets (flagship multi-camera views across Lots B1..B4)
THREE_CAMERA_PRESETS: dict[str, dict[str, Any]] = {
    "CAMPUS_3CAM": {
        "id": "CAMPUS_3CAM",
        "label": "Campus Core 3-Cam (B2 · B3 · B4)",
        "lot_code": "B2",
        "cameras": ["cam-area-b2-01", "cam-area-b3-01", "cam-area-b4-02"],
    },
    "B1_3CAM": {
        "id": "B1_3CAM",
        "label": "Lot B1 Optimized 3-Cam (CET)",
        "lot_code": "B1",
        "cameras": ["cam-area-b1-01", "cam-area-b1-02", "cam-area-b1-04"],
    },
    "B2_3CAM": {
        "id": "B2_3CAM",
        "label": "Lot B2 + Peer 3-Cam (STEER Hub)",
        "lot_code": "B2",
        "cameras": ["cam-area-b2-01", "cam-area-b2-02", "cam-area-b3-01"],
    },
    "B3_3CAM": {
        "id": "B3_3CAM",
        "label": "Lot B3 + Peer 3-Cam (Sparta Gym)",
        "lot_code": "B3",
        "cameras": ["cam-area-b3-01", "cam-area-b3-02", "cam-area-b4-01"],
    },
    "B4_3CAM": {
        "id": "B4_3CAM",
        "label": "Lot B4 + Peer 3-Cam (Einstein Bldg)",
        "lot_code": "B4",
        "cameras": ["cam-area-b4-01", "cam-area-b4-02", "cam-area-b3-02"],
    },
}


def _bump_version_string(ver: str) -> str:
    """Increment trailing `-vN` version tag (e.g. `cctv-b2-cam01-v1` -> `cctv-b2-cam01-v2`)."""
    m = re.search(r"(-v)(\d+)$", ver)
    if m:
        return f"{ver[:m.start(2)]}{int(m.group(2)) + 1}"
    return f"{ver}-v2"


def _encode_jpg_data_url(img_bgr: np.ndarray, max_w: int = 1280, quality: int = 86) -> str:
    h, w = img_bgr.shape[:2]
    work = img_bgr
    if w > max_w:
        new_h = max(1, int(round(h * (max_w / float(w)))))
        work = cv2.resize(img_bgr, (max_w, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", work, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class CCTVStudioService:
    """Thread-safe backend service for the live 10-camera CCTV Studio in `ui/index.html`."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.cctv_dir = get_cctv_seed_dir(self.repo_root)
        self.svg_dir = get_svg_dir(self.repo_root)
        self.truth_path = self.repo_root / "configs" / "truth_checks.json"
        self.reviewed_jsonl = self.repo_root / "data" / "seed_v1" / "reviewed_feedback.jsonl"
        self.captured_dir = self.repo_root / "data" / "captured_cctv"
        self.rtsp_cfg_path = self.repo_root / "configs" / "site" / "rtsp_sources.json"

        self._lock = threading.Lock()
        self.truth_store = TruthCheckStore(self.truth_path)
        self.engine = CCTVEngine(self.repo_root, ema_alpha=1.0, truth_store=self.truth_store)
        self.health_monitor = CameraHealthMonitor()
        self.samplers: dict[str, AdaptiveFrameSampler] = {
            cid: AdaptiveFrameSampler(min_hamming_dist=6, min_interval_s=0.0, force_keep_on_lighting_change=True)
            for cid in self.engine.site.cameras_by_id
        }

        self.rtsp_urls: dict[str, str] = {}
        if self.rtsp_cfg_path.is_file():
            try:
                self.rtsp_urls = json.loads(self.rtsp_cfg_path.read_text(encoding="utf-8"))
            except Exception:
                self.rtsp_urls = {}

        # Cache latest raw frame & fast evaluation responses per camera/source
        self._last_frame_by_cam: dict[str, np.ndarray] = {}
        self._last_source_by_cam: dict[str, str] = {}
        self._eval_cache: dict[tuple[str, str, bool, str], dict[str, Any]] = {}
        self._latest_lot_csv_rows: dict[str, list[dict[str, Any]]] = {}
        self._svg_slots_by_lot: dict[str, list[dict[str, Any]]] = self._load_svg_blueprints()
        self._register_empty_references_for_health()

    def _load_svg_blueprints(self) -> dict[str, list[dict[str, Any]]]:
        """Parse official SENTRY SVG slot coordinates (1..4.svg) once for live View 3 2D map rendering."""
        out: dict[str, list[dict[str, Any]]] = {}
        for lot_code in ("B1", "B2", "B3", "B4"):
            svg_file = self.svg_dir / f"sentry_{lot_code.lower()}_slots.svg"
            if not svg_file.is_file():
                out[lot_code] = []
                continue
            try:
                slots = parse_sentry_svg(svg_file, lot_code=lot_code)
                out[lot_code] = [
                    {
                        "slot_id": s.slot_id,
                        "zone": s.zone,
                        "compatibility": s.compatibility,
                        "is_pwd": s.is_pwd,
                        "svg_bbox": [round(float(v), 1) for v in s.svg_bbox],
                    }
                    for s in slots
                ]
            except Exception:
                out[lot_code] = []
        return out

    def _invalidate_cache(self, lot_code: str | None = None) -> None:
        if lot_code is None:
            self._eval_cache.clear()
            return
        to_del = [
            k for k in self._eval_cache
            if self.engine.site.cameras_by_id.get(k[0]) and self.engine.site.cameras_by_id[k[0]].lot_code == lot_code
        ]
        for k in to_del:
            self._eval_cache.pop(k, None)

    def _register_empty_references_for_health(self) -> None:
        for cam_id, cam in sorted(self.engine.site.cameras_by_id.items()):
            emp_path = self.cctv_dir / "empty-parking" / f"{cam.dataset_name}.jpeg"
            if emp_path.is_file():
                emp_img = cv2.imread(str(emp_path))
                if emp_img is not None:
                    self.health_monitor.register_reference_frame(cam_id, emp_img, self.engine.poly_by_cam[cam_id])

    def _count_reviewed_frames(self, camera_id: str) -> int:
        base_seed = 2  # 2 seed frames per camera in seed_v1
        if not self.reviewed_jsonl.is_file():
            return base_seed
        extra = 0
        for line in self.reviewed_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                    if r.get("camera_id") == camera_id:
                        extra += 1
                except Exception:
                    pass
        return base_seed + extra

    def get_studio_state(self, active_camera_id: str = "cam-area-b2-01") -> dict[str, Any]:
        """Return full 10-camera registry, polygon geometry for `active_camera_id`, and model metadata."""
        with self._lock:
            if active_camera_id not in self.engine.site.cameras_by_id:
                active_camera_id = "cam-area-b2-01"
            cam = self.engine.site.cameras_by_id[active_camera_id]
            poly_cfg = self.engine.poly_by_cam[active_camera_id]

            cameras_list = []
            for cid, c in sorted(self.engine.site.cameras_by_id.items()):
                rev_cnt = self._count_reviewed_frames(cid)
                cameras_list.append({
                    "camera_id": cid,
                    "dataset_name": c.dataset_name,
                    "lot_code": c.lot_code,
                    "resolution": list(c.resolution),
                    "calibration_version": self.engine.poly_by_cam[cid].get("calibration_version", c.calibration_version),
                    "osd_reported_capacity": c.osd_reported_capacity,
                    "slots_count": len(self.engine.poly_by_cam[cid].get("spaces", [])),
                    "rtsp_url": self.rtsp_urls.get(cid, ""),
                    "reviewed_frames": rev_cnt,
                    "per_camera_head_gate": MIN_REVIEWED_FRAMES_FOR_PER_CAMERA_HEAD,
                    "per_camera_head_unlocked": rev_cnt >= MIN_REVIEWED_FRAMES_FOR_PER_CAMERA_HEAD,
                })

            return {
                "ok": True,
                "active_camera_id": active_camera_id,
                "active_camera": {
                    "camera_id": cam.camera_id,
                    "dataset_name": cam.dataset_name,
                    "lot_code": cam.lot_code,
                    "resolution": list(cam.resolution),
                    "calibration_version": poly_cfg.get("calibration_version", cam.calibration_version),
                    "rtsp_url": self.rtsp_urls.get(cam.camera_id, ""),
                    "polygon_config": poly_cfg,
                },
                "cameras": cameras_list,
                "three_camera_presets": list(THREE_CAMERA_PRESETS.values()),
                "svg_blueprints": self._svg_slots_by_lot,
                "fusion_model": self.engine.fusion_model.to_dict(),
                "slot_biases": {f"{lc}:{sid}": v for (lc, sid), v in self.truth_store._biases.items()},
            }

    def _acquire_frame(
        self,
        camera_id: str,
        source_mode: str,
        *,
        rtsp_url: str = "",
        image_base64: str = "",
    ) -> tuple[np.ndarray, str]:
        cam = self.engine.site.cameras_by_id[camera_id]

        if source_mode == "upload" and image_base64:
            b64 = image_base64.split(",", 1)[1] if ("," in image_base64 and image_base64.startswith("data:")) else image_base64
            raw = base64.b64decode(b64)
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Could not decode uploaded snapshot image.")
            return img, "uploaded_snapshot"

        if source_mode == "rtsp":
            url = (rtsp_url or self.rtsp_urls.get(camera_id, "")).strip()
            if not url:
                raise ValueError(f"No RTSP/stream URL configured for {camera_id}. Enter an RTSP URL or use Snapshot/Seed mode.")
            self.rtsp_urls[camera_id] = url
            self.rtsp_cfg_path.parent.mkdir(parents=True, exist_ok=True)
            self.rtsp_cfg_path.write_text(json.dumps(self.rtsp_urls, indent=2) + "\n", encoding="utf-8")

            # Support local video file path or RTSP/HTTP stream URL
            cap = cv2.VideoCapture(url)
            try:
                if not cap.isOpened():
                    raise RuntimeError(f"Could not open RTSP/video stream: {url}")
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f"Stream opened but returned empty frame: {url}")
                return frame, f"rtsp:{url}"
            finally:
                cap.release()

        if source_mode == "cached" and camera_id in self._last_frame_by_cam:
            return self._last_frame_by_cam[camera_id].copy(), self._last_source_by_cam.get(camera_id, "cached")

        split = "empty-parking" if source_mode == "empty-parking" else "with-vehicle"
        seed_path = self.cctv_dir / split / f"{cam.dataset_name}.jpeg"
        if not seed_path.is_file():
            raise FileNotFoundError(f"Seed CCTV frame not found: {seed_path}")
        img = cv2.imread(str(seed_path))
        if img is None:
            raise RuntimeError(f"Failed to read seed CCTV frame: {seed_path}")
        return img, f"seed:{split}/{cam.dataset_name}.jpeg"

    def evaluate_camera_live(
        self,
        camera_id: str,
        *,
        source_mode: str = "with-vehicle",
        rtsp_url: str = "",
        image_base64: str = "",
        include_peer_cameras: bool = True,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """
        Acquire frame for `camera_id`, run YOLO-anchored 4-model inference + multi-camera lot fusion
        + `CameraHealthMonitor`, and return interactive geometry, detections, slot scores, and health.
        """
        with self._lock:
            if camera_id not in self.engine.site.cameras_by_id:
                raise ValueError(f"Unknown camera_id: {camera_id}")
            cam = self.engine.site.cameras_by_id[camera_id]
            poly_cfg = self.engine.poly_by_cam[camera_id]
            cal_ver = str(poly_cfg.get("calibration_version", cam.calibration_version))

            cache_eligible = (
                not force_refresh
                and source_mode in ("with-vehicle", "empty-parking")
                and not rtsp_url
                and not image_base64
            )
            cache_key = (camera_id, source_mode, bool(include_peer_cameras), cal_ver)
            if cache_eligible and cache_key in self._eval_cache:
                cached = dict(self._eval_cache[cache_key])
                cached["cache_hit"] = True
                return cached

            frame_bgr, source_label = self._acquire_frame(
                camera_id, source_mode, rtsp_url=rtsp_url, image_base64=image_base64
            )
            ref_w, ref_h = cam.resolution
            if (frame_bgr.shape[1], frame_bgr.shape[0]) != (ref_w, ref_h):
                frame_bgr = cv2.resize(frame_bgr, (ref_w, ref_h), interpolation=cv2.INTER_LINEAR)

            self._last_frame_by_cam[camera_id] = frame_bgr.copy()
            self._last_source_by_cam[camera_id] = source_label

            # Build lot camera inputs (active camera + optionally peer cameras in the same lot)
            now_ts = 100.0
            lot_inputs: dict[str, CameraFrameInput] = {
                camera_id: CameraFrameInput(camera_id=camera_id, image_bgr=frame_bgr, captured_at=now_ts)
            }
            if include_peer_cameras:
                peer_split = "empty-parking" if source_mode == "empty-parking" else "with-vehicle"
                for peer_id, peer_cam in sorted(self.engine.site.cameras_by_id.items()):
                    if peer_cam.lot_code == cam.lot_code and peer_id != camera_id:
                        if peer_id in self._last_frame_by_cam and source_mode not in ("with-vehicle", "empty-parking"):
                            p_img = self._last_frame_by_cam[peer_id]
                        else:
                            p_path = self.cctv_dir / peer_split / f"{peer_cam.dataset_name}.jpeg"
                            p_img = cv2.imread(str(p_path)) if p_path.is_file() else None
                        if p_img is not None:
                            lot_inputs[peer_id] = CameraFrameInput(camera_id=peer_id, image_bgr=p_img, captured_at=now_ts)

            self.engine._trackers.clear()
            lot_res = self.engine.evaluate_lot(cam.lot_code, lot_inputs, now=now_ts + 0.5)

            # Extract single-camera YOLO detections & per-slot scores on `camera_id` for canvas rendering
            dets, det_meta = detect_yolo_anchored(frame_bgr, poly_cfg, self.engine.models_dir)
            cam_eval = self.engine.evaluate_camera_frame(camera_id, frame_bgr)

            sidecar_by_slot = {r["slot_id"]: r for r in lot_res.sidecar_rows}
            csv_by_slot = {r["slot_id"]: r for r in lot_res.csv_rows}

            # Evaluate CameraHealthMonitor
            certs = [
                r["wire_confidence"]
                for r in lot_res.sidecar_rows
                if r.get("active_camera") == camera_id and r.get("wire_confidence") is not None
            ]
            health_rep = self.health_monitor.evaluate(
                camera_id, cam.lot_code, frame_bgr, poly_cfg, certs
            )

            # Privacy-blurred display frame (SEC-02)
            veh_boxes = [d.bbox_xyxy for d in dets]
            display_bgr = blur_plates_and_faces(frame_bgr, veh_boxes)
            frame_data_url = _encode_jpg_data_url(display_bgr, max_w=1280, quality=86)

            cam_slots_payload = []
            for sp in poly_cfg.get("spaces", []):
                sid = sp["slot_number"]
                srow = sidecar_by_slot.get(sid, {})
                crow = csv_by_slot.get(sid, {})
                c_obs = cam_eval["slot_observations"].get(sid, {})
                cam_slots_payload.append({
                    "slot_id": sid,
                    "space_id": sp["space_id"],
                    "zone": sp.get("zone", "left"),
                    "compatibility": sp.get("compatibility", "car_only"),
                    "ownership_role": sp.get("ownership_role", "primary"),
                    "visibility_score": sp.get("visibility_score", 0.9),
                    "polygon_px": sp["polygon_px"],
                    "polygon_bev": sp["polygon_bev"],
                    "model_1": crow.get("model_1", c_obs.get("model_1", 0.0)),
                    "model_2": crow.get("model_2", c_obs.get("model_2", 0.0)),
                    "model_3": crow.get("model_3", c_obs.get("model_3", 0.0)),
                    "model_4": crow.get("model_4", c_obs.get("model_4", 0.0)),
                    "mean": srow.get("mean", 0.0),
                    "wire_status": srow.get("wire_status", "unknown"),
                    "wire_confidence": srow.get("wire_confidence"),
                    "internal_state": srow.get("internal_state", "vacant"),
                    "active_camera": srow.get("active_camera", camera_id),
                    "failover_used": srow.get("failover_used", False),
                    "occupant_type": srow.get("occupant_type"),
                    "compatibility_mismatch": srow.get("compatibility_mismatch", False),
                    "truth_bias": self.truth_store.get_bias(cam.lot_code, sid),
                })

            rev_cnt = self._count_reviewed_frames(camera_id)
            self._latest_lot_csv_rows[cam.lot_code] = lot_res.csv_rows
            svg_blueprint_live = []
            for sb in self._svg_slots_by_lot.get(cam.lot_code, []):
                sid = sb["slot_id"]
                sr = sidecar_by_slot.get(sid, {})
                cr = csv_by_slot.get(sid, {})
                svg_blueprint_live.append({
                    **sb,
                    "wire_status": sr.get("wire_status", "unknown"),
                    "wire_confidence": sr.get("wire_confidence"),
                    "internal_state": sr.get("internal_state", "uncalibrated"),
                    "active_camera": sr.get("active_camera"),
                    "failover_used": sr.get("failover_used", False),
                    "mean": sr.get("mean", 0.0),
                    "model_1": cr.get("model_1", 0.0),
                    "model_2": cr.get("model_2", 0.0),
                    "model_3": cr.get("model_3", 0.0),
                    "model_4": cr.get("model_4", 0.0),
                })

            result_doc = {
                "ok": True,
                "cache_hit": False,
                "camera_id": camera_id,
                "dataset_name": cam.dataset_name,
                "lot_code": cam.lot_code,
                "source_label": source_label,
                "reference_resolution": [ref_w, ref_h],
                "calibration_version": cal_ver,
                "model_version": self.engine.fusion_model.version,
                "frame_data_url": frame_data_url,
                "latency_ms": cam_eval["latency_ms"],
                "lot_total_latency_ms": round(sum(lot_res.latency_ms_by_camera.values()), 1),
                "osd_reading": cam_eval["osd_reading"],
                "yolo_meta": det_meta,
                "detections": [
                    {
                        "det_id": d.det_id,
                        "kind": d.kind,
                        "score": d.score,
                        "bbox_xyxy": list(d.bbox_xyxy),
                        "footprint_px": [list(pt) for pt in d.footprint_px],
                        "near_edge_truncated": d.near_edge_truncated,
                    }
                    for d in dets
                ],
                "misparked_aisle": cam_eval["misparked"],
                "camera_slots": cam_slots_payload,
                "valid_mask_polygon": poly_cfg.get("valid_mask_polygon", []),
                "osd_mask_boxes": poly_cfg.get("osd_mask_boxes", []),
                "vegetation_ignore_polygons": poly_cfg.get("vegetation_ignore_polygons", []),
                "lot_summary": {
                    "lot_code": cam.lot_code,
                    "total_canonical_slots": len(lot_res.csv_rows),
                    "occupied_count": sum(1 for r in lot_res.sidecar_rows if r["wire_status"] == "occupied"),
                    "available_count": sum(1 for r in lot_res.sidecar_rows if r["wire_status"] == "available"),
                    "unknown_count": sum(1 for r in lot_res.sidecar_rows if r["wire_status"] == "unknown"),
                    "csv_rows": lot_res.csv_rows,
                    "sidecar_rows": lot_res.sidecar_rows,
                    "svg_slots": svg_blueprint_live,
                    "sample_wire_event": lot_res.wire_events[0] if lot_res.wire_events else None,
                },
                "health": health_rep.to_dict(),
                "active_learning": {
                    "reviewed_frames_for_camera": rev_cnt,
                    "per_camera_head_gate": MIN_REVIEWED_FRAMES_FOR_PER_CAMERA_HEAD,
                    "per_camera_head_unlocked": rev_cnt >= MIN_REVIEWED_FRAMES_FOR_PER_CAMERA_HEAD,
                },
            }
            if cache_eligible:
                self._eval_cache[cache_key] = result_doc
            return result_doc

    def evaluate_three_camera_view(
        self,
        *,
        preset_id: str = "CAMPUS_3CAM",
        camera_ids: list[str] | None = None,
        source_mode: str = "with-vehicle",
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """
        Evaluate an optimized 3-camera synchronized triptych (either a preset like `CAMPUS_3CAM` / `B1_3CAM`
        or 3 custom camera IDs). Reuses per-camera inference cache for sub-20ms view switching.
        """
        t0 = time.perf_counter()
        if camera_ids and len(camera_ids) > 0:
            selected = [c for c in camera_ids if c in self.engine.site.cameras_by_id][:3]
            active_preset = "CUSTOM"
        else:
            preset = THREE_CAMERA_PRESETS.get(preset_id, THREE_CAMERA_PRESETS["CAMPUS_3CAM"])
            selected = list(preset["cameras"])[:3]
            active_preset = preset["id"]

        views: list[dict[str, Any]] = []
        for cid in selected:
            ev = self.evaluate_camera_live(
                cid,
                source_mode=source_mode,
                include_peer_cameras=True,
                force_refresh=force_refresh,
            )
            views.append(ev)

        return {
            "ok": True,
            "preset_id": active_preset,
            "source_mode": source_mode,
            "camera_ids": selected,
            "total_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "views": views,
        }

    def export_live_lot_csv(self, lot_code: str | None = None) -> tuple[str, str]:
        """Export exact 14-column SENTRY CSV from the live multi-camera CCTV engine."""
        import io
        import csv as _csv
        from parking_occupancy.cctv_engine import CSV_14_COLUMNS

        target_lots = [lot_code.upper()] if (lot_code and lot_code.upper() in ("B1", "B2", "B3", "B4")) else ["B1", "B2", "B3", "B4"]
        rows: list[dict[str, Any]] = []
        for lc in target_lots:
            if lc not in self._latest_lot_csv_rows:
                first_cam = next((cid for cid, c in sorted(self.engine.site.cameras_by_id.items()) if c.lot_code == lc), None)
                if first_cam:
                    self.evaluate_camera_live(first_cam, source_mode="with-vehicle", include_peer_cameras=True)
            rows.extend(self._latest_lot_csv_rows.get(lc, []))

        buf = io.StringIO()
        writer = _csv.DictWriter(buf, fieldnames=list(CSV_14_COLUMNS))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in CSV_14_COLUMNS})
        fname = f"sentry_cctv_{lot_code.lower()}_occupancy.csv" if lot_code else "sentry_cctv_b1_b4_occupancy.csv"
        return fname, buf.getvalue()

    def save_updated_geometry(
        self,
        camera_id: str,
        updated_spaces_px: dict[str, list[list[float]]],
        *,
        bump_version: bool = True,
    ) -> dict[str, Any]:
        """
        Validate and persist dragged slot polygons (`polygon_px`) for `camera_id`:
          - Reprojects `polygon_px` -> `polygon_bev` using `homography_matrix`
          - Validates via `validate_cctv_polygon_file` (canvas bounds, valid_mask >=88%, OSD <=15%, pairwise IoU <=0.22)
          - Bumps `calibration_version` and refreshes empty reference crops
          - Re-runs live evaluation immediately so UI reflects the improved geometry + AI scores.
        """
        with self._lock:
            if camera_id not in self.engine.site.cameras_by_id:
                raise ValueError(f"Unknown camera_id: {camera_id}")
            cam = self.engine.site.cameras_by_id[camera_id]
            poly_path = self.repo_root / cam.polygon_config
            candidate_doc = json.loads(poly_path.read_text(encoding="utf-8"))
            H_mat = np.array(candidate_doc["homography_matrix"], dtype=np.float64)

            updated_count = 0
            for sp in candidate_doc.get("spaces", []):
                sid = sp["slot_number"]
                if sid in updated_spaces_px:
                    pts_px = [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in updated_spaces_px[sid]]
                    if len(pts_px) < 3:
                        raise ValueError(f"Slot {sid} must have at least 3 vertices.")
                    sp["polygon_px"] = pts_px
                    pts_arr = np.array([[[x, y]] for x, y in pts_px], dtype=np.float64)
                    bev_pts = cv2.perspectiveTransform(pts_arr, H_mat)[:, 0, :]
                    sp["polygon_bev"] = [[round(float(bx), 1), round(float(by), 1)] for bx, by in bev_pts]
                    updated_count += 1

            old_ver = str(candidate_doc.get("calibration_version", cam.calibration_version))
            new_ver = _bump_version_string(old_ver) if (bump_version and updated_count > 0) else old_ver
            candidate_doc["calibration_version"] = new_ver

            # Validate candidate polygon file via temp file before overwriting
            tmp_validate_path = poly_path.with_suffix(".candidate.json")
            try:
                tmp_validate_path.write_text(json.dumps(candidate_doc, indent=2) + "\n", encoding="utf-8")
                errors = validate_cctv_polygon_file(tmp_validate_path)
                if errors:
                    return {
                        "ok": False,
                        "validation_errors": errors,
                        "error": "Geometry validation failed: " + "; ".join(errors[:3]),
                    }
                # Passed all geometry guardrails -> atomically save
                poly_path.write_text(json.dumps(candidate_doc, indent=2) + "\n", encoding="utf-8")

                # Keep configs/site/camera_registry.yaml calibration_version in sync so validate_site_model passes
                reg_path = self.repo_root / "configs" / "site" / "camera_registry.yaml"
                if reg_path.is_file():
                    import yaml
                    reg_doc = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
                    for c_entry in reg_doc.get("cameras", []):
                        if c_entry.get("camera_id") == camera_id:
                            c_entry["calibration_version"] = new_ver
                    reg_path.write_text(yaml.safe_dump(reg_doc, sort_keys=False), encoding="utf-8")
            finally:
                if tmp_validate_path.exists():
                    tmp_validate_path.unlink()

            # Reload in engine & refresh empty reference patches for this camera
            self.engine.poly_by_cam[camera_id] = candidate_doc
            self.engine._load_camera_configs_and_refs()
            self._register_empty_references_for_health()
            self._invalidate_cache(cam.lot_code)

        eval_res = self.evaluate_camera_live(camera_id, source_mode="cached")
        return {
            "ok": True,
            "camera_id": camera_id,
            "updated_slots_count": updated_count,
            "old_calibration_version": old_ver,
            "new_calibration_version": new_ver,
            "validation_errors": [],
            "evaluation": eval_res,
        }

    def apply_camera_truth_check(
        self,
        camera_id: str,
        slot_truths: dict[str, int],
        *,
        note: str = "",
    ) -> dict[str, Any]:
        """
        Apply operator slot Truth-Check corrections on `camera_id`:
          - Updates `TruthCheckStore` bounded per-slot bias (`|bias| <= 0.15`, strong evidence protected)
          - Logs reviewed frame to `data/seed_v1/reviewed_feedback.jsonl`
          - Re-evaluates `camera_id` and returns before/after slot accuracy on this frame.
        """
        if camera_id not in self.engine.site.cameras_by_id:
            raise ValueError(f"Unknown camera_id: {camera_id}")
        cam = self.engine.site.cameras_by_id[camera_id]

        before_eval = self.evaluate_camera_live(camera_id, source_mode="cached")
        before_slots = {s["slot_id"]: s for s in before_eval["camera_slots"]}

        checked = 0
        correct_before = 0
        bias_updates: dict[str, float] = {}
        with self._lock:
            for sid, gt_val in slot_truths.items():
                if sid not in before_slots:
                    continue
                s_info = before_slots[sid]
                gt_occ = int(gt_val) == 1
                pred_occ = s_info["wire_status"] == "occupied"
                checked += 1
                if pred_occ == gt_occ:
                    correct_before += 1
                new_b = self.truth_store.record_feedback(
                    cam.lot_code,
                    sid,
                    predicted_prob=float(s_info["mean"] or 0.5),
                    ground_truth_occupied=gt_occ,
                    step_size=0.07,
                )
                bias_updates[sid] = new_b

            self.reviewed_jsonl.parent.mkdir(parents=True, exist_ok=True)
            rec = {
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "camera_id": camera_id,
                "dataset_name": cam.dataset_name,
                "lot_code": cam.lot_code,
                "checked_slots": checked,
                "slot_truths": {k: int(v) for k, v in slot_truths.items()},
                "note": str(note or "")[:200],
            }
            with open(self.reviewed_jsonl, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            self._invalidate_cache(cam.lot_code)

        after_eval = self.evaluate_camera_live(camera_id, source_mode="cached")
        after_slots = {s["slot_id"]: s for s in after_eval["camera_slots"]}
        correct_after = sum(
            1
            for sid, gt_val in slot_truths.items()
            if sid in after_slots and (after_slots[sid]["wire_status"] == "occupied") == (int(gt_val) == 1)
        )

        acc_before = round(100.0 * correct_before / max(checked, 1), 1)
        acc_after = round(100.0 * correct_after / max(checked, 1), 1)
        return {
            "ok": True,
            "camera_id": camera_id,
            "lot_code": cam.lot_code,
            "checked_slots": checked,
            "accuracy_before_pct": acc_before,
            "accuracy_after_pct": acc_after,
            "updated_slot_biases": bias_updates,
            "reviewed_frames_for_camera": after_eval["active_learning"]["reviewed_frames_for_camera"],
            "per_camera_head_gate": MIN_REVIEWED_FRAMES_FOR_PER_CAMERA_HEAD,
            "evaluation": after_eval,
        }

    def capture_diverse_dataset_frame(
        self,
        camera_id: str,
        *,
        force_keep: bool = False,
        note: str = "",
    ) -> dict[str, Any]:
        """
        Run `AdaptiveFrameSampler` (64-bit dHash + lighting slice diversity) on the current
        camera frame, apply `SEC-02` `blur_plates_and_faces`, and store in `data/captured_cctv/`.
        """
        with self._lock:
            if camera_id not in self.engine.site.cameras_by_id:
                raise ValueError(f"Unknown camera_id: {camera_id}")
            cam = self.engine.site.cameras_by_id[camera_id]
            poly_cfg = self.engine.poly_by_cam[camera_id]
            frame_bgr, src_label = self._acquire_frame(camera_id, "cached")

            masked = apply_visual_model_mask(
                frame_bgr, poly_cfg.get("valid_mask_polygon", []), poly_cfg.get("osd_mask_boxes", [])
            )
            sampler = self.samplers[camera_id]
            kept, dhash_int, l_slice = sampler.should_keep(masked, time.monotonic())
            if force_keep and not kept:
                kept = True
                sampler._seen_hashes.append(dhash_int)
                sampler._seen_slices.add(l_slice)

            _, luma, sat, is_night = classify_lighting_slice(masked)
            dhash_hex = f"{dhash_int:016x}"

            saved_path_str = None
            if kept:
                dets, _ = detect_yolo_anchored(frame_bgr, poly_cfg, self.engine.models_dir)
                anon_bgr = blur_plates_and_faces(frame_bgr, [d.bbox_xyxy for d in dets])
                cam_dir = self.captured_dir / cam.dataset_name
                cam_dir.mkdir(parents=True, exist_ok=True)
                ts_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                fname = f"{ts_str}_{l_slice}_{dhash_hex[:8]}.jpg"
                fpath = cam_dir / fname
                cv2.imwrite(str(fpath), anon_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                saved_path_str = (
                    str(fpath.relative_to(self.repo_root))
                    if fpath.is_relative_to(self.repo_root)
                    else str(fpath)
                )

                manifest_jsonl = self.captured_dir / "captured_manifest.jsonl"
                with open(manifest_jsonl, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "camera_id": camera_id,
                        "dataset_name": cam.dataset_name,
                        "lot_code": cam.lot_code,
                        "source": src_label,
                        "lighting_slice": l_slice,
                        "mean_luma": luma,
                        "mean_saturation": sat,
                        "is_night": is_night,
                        "dhash_hex": dhash_hex,
                        "saved_file": saved_path_str,
                        "privacy_blurred_sec02": True,
                        "note": str(note or "")[:200],
                    }) + "\n")

            # Summarize captured slice diversity
            slice_counts = {"day": 0, "shadow": 0, "dusk": 0, "night": 0}
            manifest_jsonl = self.captured_dir / "captured_manifest.jsonl"
            total_captured = 0
            if manifest_jsonl.is_file():
                for line in manifest_jsonl.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        total_captured += 1
                        sl = r.get("lighting_slice", "day")
                        if sl in slice_counts:
                            slice_counts[sl] += 1

            return {
                "ok": True,
                "kept": kept,
                "reason": "Novel dHash / lighting slice saved with SEC-02 plate/face blur" if kept else "Duplicate static frame skipped by 64-bit dHash gate",
                "camera_id": camera_id,
                "lighting_slice": l_slice,
                "mean_luma": luma,
                "dhash_hex": dhash_hex,
                "saved_file": saved_path_str,
                "total_captured_frames": total_captured,
                "slice_counts": slice_counts,
            }

    def refresh_empty_reference_from_vacant(self, camera_id: str) -> dict[str, Any]:
        """
        One-click Empty Reference Refresh:
        Updates `engine.empty_refs_by_cam[camera_id]` for all currently vacant slots on the live
        frame and refreshes the static background anchor in `CameraHealthMonitor`.
        """
        eval_before = self.evaluate_camera_live(camera_id, source_mode="cached")
        with self._lock:
            poly_cfg = self.engine.poly_by_cam[camera_id]
            frame_bgr = self._last_frame_by_cam[camera_id]
            masked = apply_visual_model_mask(
                frame_bgr, poly_cfg.get("valid_mask_polygon", []), poly_cfg.get("osd_mask_boxes", [])
            )
            vacant_ids = {
                s["slot_id"]
                for s in eval_before["camera_slots"]
                if s["wire_status"] == "available"
            }
            refreshed = 0
            for sp in poly_cfg.get("spaces", []):
                sid = sp["slot_number"]
                if sid in vacant_ids:
                    self.engine.empty_refs_by_cam[camera_id][sid] = warp_slot_crop(masked, sp["polygon_px"])
                    refreshed += 1

            self.health_monitor.register_reference_frame(camera_id, frame_bgr, poly_cfg)
            self._invalidate_cache(self.engine.site.cameras_by_id[camera_id].lot_code)

        eval_after = self.evaluate_camera_live(camera_id, source_mode="cached")
        return {
            "ok": True,
            "camera_id": camera_id,
            "refreshed_vacant_slots_count": refreshed,
            "total_camera_slots": len(eval_after["camera_slots"]),
            "evaluation": eval_after,
        }
