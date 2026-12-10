"""
cctv_engine.py — Phase 5 Multi-Camera Footprint Occupancy Engine.

Unifies:
  - YOLO-anchored 4-model inference (`detect_yolo_anchored` + `SlotCropClassifier` + `CalibratedFusionModel`)
  - Multi-camera slot ownership, visibility-weighted score fusion, and secondary camera failover
  - Explicit internal-to-wire state mapping table (`occupied`, `vacant`, `blocked`, `misparked`,
    `short_occlusion`, `sustained_unreadable`, `uncalibrated`, `stale_frame`)
  - Temporal smoothing + configurable short-occlusion TTL hold (`occlusion_ttl_s = 60.0s`)
  - Bounded Truth-Check residual bias (`|bias| <= 0.15`, never flipping high-certainty evidence)
  - Exact 14-column CSV export + sidecar diagnostics JSONL + 1-POST-per-slot wire envelopes
"""

from __future__ import annotations

import csv
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from shapely.geometry import Polygon as ShapelyPolygon

from parking_occupancy.data_engine import apply_visual_model_mask, extract_osd_counter_band
from parking_occupancy.events import (
    build_heartbeat_event,
    build_occupancy_event,
    status_confidence,
)
from parking_occupancy.geometry import PhysicalStatus, SpaceCompatibility, SpaceState
from parking_occupancy.models.calibrated_fusion import MAX_TRUTH_BIAS_ABS, CalibratedFusionModel
from parking_occupancy.models.slot_classifier import (
    SlotCropClassifier,
    extract_slot_features,
    warp_slot_crop,
)
from parking_occupancy.models.yolo_anchor import (
    AnchorDetection,
    compute_yolo_anchored_slot_signals,
    detect_yolo_anchored,
)
from parking_occupancy.runtime_paths import get_cctv_seed_dir, get_models_dir
from parking_occupancy.site_model import SiteModel

CSV_14_COLUMNS = (
    "area",
    "slot_id",
    "zone",
    "compatibility",
    "space_id",
    "initial_state",
    "model_1",
    "model_2",
    "model_3",
    "model_4",
    "mean",
    "final_state",
    "final_id",
    "backend_display_code",
)

# Explicit internal state -> wire physical_status mapping contract (CANDIDATE-2026-10-30.2)
INTERNAL_STATE_MAPPING_DOC: dict[str, dict[str, str]] = {
    "occupied": {
        "wire_physical_status": "occupied",
        "confidence_rule": "round(mean, 4)",
        "notes": "Any motor vehicle footprint (car/motorcycle/van/truck) in bay; compatibility_mismatch logged in sidecar.",
    },
    "vacant": {
        "wire_physical_status": "available",
        "confidence_rule": "round(1.0 - mean, 4)",
        "notes": "No motor vehicle footprint; pedestrians/bicycles ignored.",
    },
    "blocked": {
        "wire_physical_status": "available (default) | unknown (when report_cone_blocked_status=true)",
        "confidence_rule": "round(1.0 - mean, 4) | null",
        "notes": "Traffic cone / movable barrier detected in empty stall (CCR-03).",
    },
    "misparked": {
        "wire_physical_status": "none (sidecar diagnostic only)",
        "confidence_rule": "n/a",
        "notes": "Off-slot vehicle parked in aisle outside calibrated bays.",
    },
    "short_occlusion": {
        "wire_physical_status": "holds last confirmed state (< occlusion_ttl_s)",
        "confidence_rule": "last confirmed confidence",
        "notes": "Transient frond/truck occlusion shorter than occlusion_ttl_s (default 60s).",
    },
    "sustained_unreadable": {
        "wire_physical_status": "unknown (when emit_unknown_on_sustained_unreadable=true) | held/calibrated",
        "confidence_rule": "null when unknown",
        "notes": "Sustained occlusion or zero-visibility night frame beyond TTL (CCR-02).",
    },
    "uncalibrated": {
        "wire_physical_status": "unknown",
        "confidence_rule": "null",
        "notes": "Uncovered blind-spot slot in coverage_matrix.json (e.g. B1 M7-M10, B2 L11/R1).",
    },
    "stale_frame": {
        "wire_physical_status": "unknown",
        "confidence_rule": "null",
        "notes": "All covering cameras exceeded freshness_threshold_s (default 30.0s).",
    },
}


def detect_orange_cone_in_crop(crop_bgr: np.ndarray) -> bool:
    """Lightweight HSV detector for bright orange traffic cones inside an otherwise vacant bay."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    orange1 = (hsv[:, :, 0] <= 16) & (hsv[:, :, 1] >= 145) & (hsv[:, :, 2] >= 135)
    orange2 = (hsv[:, :, 0] >= 168) & (hsv[:, :, 1] >= 145) & (hsv[:, :, 2] >= 135)
    frac = float(np.mean(orange1 | orange2))
    return 0.025 <= frac <= 0.22


@dataclass
class TemporalSlotTracker:
    last_confirmed_status: PhysicalStatus | None = None
    last_confirmed_mean: float = 0.05
    unreadable_since: float | None = None
    smoothed_mean: float | None = None


@dataclass
class CameraFrameInput:
    camera_id: str
    image_bgr: np.ndarray
    captured_at: float


@dataclass
class LotEvaluationResult:
    lot_code: str
    evaluated_at: float
    csv_rows: list[dict[str, Any]]
    sidecar_rows: list[dict[str, Any]]
    space_states: list[SpaceState]
    wire_events: list[dict[str, Any]]
    misparked_aisle_detections: list[dict[str, Any]] = field(default_factory=list)
    latency_ms_by_camera: dict[str, float] = field(default_factory=dict)


class TruthCheckStore:
    """Stores operator Truth-Check feedback and exposes bounded per-slot bias (`|bias| <= 0.15`)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._biases: dict[tuple[str, str], float] = {}
        self._history: list[dict[str, Any]] = []
        if path and path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            for k, v in raw.get("slot_biases", {}).items():
                if ":" in k:
                    lc, sid = k.split(":", 1)
                    self._biases[(lc, sid)] = float(np.clip(float(v), -MAX_TRUTH_BIAS_ABS, MAX_TRUTH_BIAS_ABS))
            self._history = list(raw.get("history", []))

    def record_feedback(
        self,
        lot_code: str,
        slot_id: str,
        predicted_prob: float,
        ground_truth_occupied: bool,
        step_size: float = 0.06,
    ) -> float:
        target = 1.0 if ground_truth_occupied else 0.0
        err = target - float(predicted_prob)
        prev = self._biases.get((lot_code, slot_id), 0.0)
        updated = float(np.clip(prev + step_size * err, -MAX_TRUTH_BIAS_ABS, MAX_TRUTH_BIAS_ABS))
        self._biases[(lot_code, slot_id)] = round(updated, 4)
        self._history.append({
            "lot_code": lot_code,
            "slot_id": slot_id,
            "predicted_prob": round(float(predicted_prob), 4),
            "ground_truth_occupied": bool(ground_truth_occupied),
            "new_bounded_bias": round(updated, 4),
        })
        if self.path:
            self.save()
        return self._biases[(lot_code, slot_id)]

    def get_bias(self, lot_code: str, slot_id: str) -> float:
        return self._biases.get((lot_code, slot_id), 0.0)

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "max_abs_bias": MAX_TRUTH_BIAS_ABS,
            "slot_biases": {f"{lc}:{sid}": v for (lc, sid), v in sorted(self._biases.items())},
            "history": self._history[-500:],
        }
        self.path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


class CCTVEngine:
    """
    Production multi-camera YOLO-anchored parking occupancy engine for SENTRY Lots B1..B4.
    Guarantees:
      - Exact 1 POST per canonical `space_id` per cycle
      - Visibility-weighted multi-camera score fusion & automatic secondary failover on stale owner
      - Explicit internal -> wire state mapping + short-occlusion TTL hold
      - Bounded Truth-Check bias (`|bias| <= 0.15`) that cannot flip strong slot evidence
    """

    def __init__(
        self,
        repo_root: Path,
        *,
        freshness_threshold_s: float = 30.0,
        occlusion_ttl_s: float = 60.0,
        ema_alpha: float = 0.75,
        truth_store: TruthCheckStore | None = None,
        boot_id: str | None = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.site = SiteModel.load(self.repo_root)
        local_models = self.repo_root / "models"
        self.models_dir = local_models if (local_models.is_dir() and any(local_models.glob("*.onnx"))) else get_models_dir()
        self.freshness_threshold_s = float(freshness_threshold_s)
        self.occlusion_ttl_s = float(occlusion_ttl_s)
        self.ema_alpha = float(ema_alpha)
        self.truth_store = truth_store or TruthCheckStore()
        self.boot_id = boot_id or str(uuid.uuid4())
        self._seq_by_producer: dict[str, int] = {}
        self._trackers: dict[tuple[str, str], TemporalSlotTracker] = {}

        clf_path = self.repo_root / "configs" / "models" / "slot_crop_classifier_v1.json"
        fus_path = self.repo_root / "configs" / "models" / "calibrated_fusion_v1.json"
        self.slot_clf = SlotCropClassifier.from_json(clf_path)
        self.fusion_model = CalibratedFusionModel.from_json(fus_path)

        # Preload camera polygon configs & empty-parking reference patches when available
        self.poly_by_cam: dict[str, dict[str, Any]] = {}
        self.empty_refs_by_cam: dict[str, dict[str, np.ndarray]] = {}
        self._load_camera_configs_and_refs()

    def _load_camera_configs_and_refs(self) -> None:
        labels_path = self.repo_root / "data" / "seed_v1" / "slot_labels.jsonl"
        known_occ_empty: set[tuple[str, str]] = set()
        if labels_path.is_file():
            for line in labels_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r["frame_id"].startswith("empty-parking/") and int(r["occupied"]) == 1:
                        known_occ_empty.add((r["dataset_camera"], r["slot_id"]))

        for cam_id, cam in self.site.cameras_by_id.items():
            poly_raw = json.loads((self.repo_root / cam.polygon_config).read_text(encoding="utf-8"))
            self.poly_by_cam[cam_id] = poly_raw
            self.empty_refs_by_cam[cam_id] = {}

            emp_rel = cam.dataset_frames.get("empty")
            if emp_rel:
                seed_root = get_cctv_seed_dir(self.repo_root)
                emp_candidates = [
                    self.repo_root / emp_rel,
                    self.repo_root.parent.parent / emp_rel,
                    seed_root / "empty-parking" / f"{cam.dataset_name}.jpeg",
                ]
                emp_file = next((p for p in emp_candidates if p.is_file()), None)
                if emp_file is not None:
                    emp_img = cv2.imread(str(emp_file))
                    if emp_img is not None:
                        emp_masked = apply_visual_model_mask(
                            emp_img, poly_raw["valid_mask_polygon"], poly_raw["osd_mask_boxes"]
                        )
                        for sp in poly_raw["spaces"]:
                            sid = sp["slot_number"]
                            if (cam.dataset_name, sid) not in known_occ_empty:
                                self.empty_refs_by_cam[cam_id][sid] = warp_slot_crop(emp_masked, sp["polygon_px"])

    def _next_seq(self, producer_id: str) -> int:
        nxt = self._seq_by_producer.get(producer_id, 0) + 1
        self._seq_by_producer[producer_id] = nxt
        return nxt

    def evaluate_camera_frame(
        self,
        camera_id: str,
        image_bgr: np.ndarray,
    ) -> dict[str, Any]:
        """Run YOLO-anchored 4-model per-slot feature & score extraction on a single camera frame."""
        t0 = time.perf_counter()
        cam = self.site.cameras_by_id[camera_id]
        poly_raw = self.poly_by_cam[camera_id]

        dets, det_meta = detect_yolo_anchored(image_bgr, poly_raw, self.models_dir)
        yolo_sigs = compute_yolo_anchored_slot_signals(poly_raw["spaces"], dets)
        masked_live = apply_visual_model_mask(
            image_bgr, poly_raw["valid_mask_polygon"], poly_raw["osd_mask_boxes"]
        )

        cbx = next((b["bbox_px"] for b in poly_raw.get("osd_mask_boxes", []) if b.get("role") == "counter_band"), None)
        osd_reading = extract_osd_counter_band(image_bgr, cbx) if cbx else None

        # Identify misparked aisle vehicles (detections not matched to any calibrated slot)
        matched_det_ids = {v["matched_det_id"] for v in yolo_sigs.values() if v["matched_det_id"]}
        all_slot_polys = [ShapelyPolygon([(float(x), float(y)) for x, y in sp["polygon_px"]]) for sp in poly_raw["spaces"]]
        misparked: list[dict[str, Any]] = []
        for d in dets:
            if d.det_id not in matched_det_ids and d.score >= 0.42:
                f_poly = ShapelyPolygon(d.footprint_px)
                max_ov = max((f_poly.intersection(sp_p).area / max(f_poly.area, 1.0) for sp_p in all_slot_polys), default=0.0)
                if max_ov < 0.12:
                    misparked.append({
                        "camera_id": camera_id,
                        "det_id": d.det_id,
                        "kind": d.kind,
                        "score": d.score,
                        "bbox_xyxy": list(d.bbox_xyxy),
                    })

        # Compute vegetation/frond occlusion ratio per slot if camera has vegetation_ignore_polygons
        veg_polys = []
        for vp in poly_raw.get("vegetation_ignore_polygons", []):
            vpts = vp.get("polygon_px", []) if isinstance(vp, dict) else vp
            if len(vpts) >= 3:
                veg_polys.append(ShapelyPolygon([(float(x), float(y)) for x, y in vpts]))

        slot_obs: dict[str, dict[str, Any]] = {}
        for sp in poly_raw["spaces"]:
            sid = sp["slot_number"]
            ysig = yolo_sigs[sid]
            live_crop = warp_slot_crop(masked_live, sp["polygon_px"])
            ref_crop = self.empty_refs_by_cam[camera_id].get(sid)
            # Guard against exact-same-frame identity when evaluating the empty-parking seed image itself
            if ref_crop is not None and np.mean(np.abs(live_crop.astype(np.float32) - ref_crop.astype(np.float32))) < 0.5:
                ref_crop = np.clip(ref_crop.astype(np.float32) * 0.80, 0, 255).astype(np.uint8)

            feat = extract_slot_features(live_crop, ysig, sp["compatibility"], ref_crop)
            m2 = self.slot_clf.predict_proba(feat, camera_id=camera_id)

            sp_poly = ShapelyPolygon([(float(x), float(y)) for x, y in sp["polygon_px"]])
            veg_occ = sum(sp_poly.intersection(vp).area for vp in veg_polys) / max(sp_poly.area, 1.0) if veg_polys else 0.0
            has_cone = (ysig["model_3"] < 0.12 and m2 < 0.45 and detect_orange_cone_in_crop(live_crop))

            slot_obs[sid] = {
                "camera_id": camera_id,
                "visibility_score": float(sp.get("visibility_score", 0.90)),
                "model_1": ysig["model_1"],
                "model_2": m2,
                "model_3": ysig["model_3"],
                "model_4": ysig["model_4"],
                "occupant_type": ysig["occupant_type"],
                "compatibility_mismatch": ysig["compatibility_mismatch"],
                "cone_detected": has_cone,
                "veg_occlusion_ratio": round(float(veg_occ), 3),
                "night_boosted": det_meta["night_boosted"],
            }

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "camera_id": camera_id,
            "lot_code": cam.lot_code,
            "slot_observations": slot_obs,
            "misparked": misparked,
            "osd_reading": {
                "parking_num": osd_reading.parking_num,
                "used_parking_num": osd_reading.used_parking_num,
                "remain_parking_num": osd_reading.remain_parking_num,
                "consistent": osd_reading.is_consistent,
            } if osd_reading else None,
            "latency_ms": latency_ms,
        }

    def evaluate_lot(
        self,
        lot_code: str,
        camera_frames: Mapping[str, CameraFrameInput],
        *,
        now: float | None = None,
        occurred_at_iso: str | None = None,
    ) -> LotEvaluationResult:
        """
        Evaluate all canonical slots of `lot_code` (`B1`..`B4`) across its cameras:
          - Fuses overlapping camera scores weighted by `visibility_score`
          - Fails over automatically to `secondary_camera_ids` when `owner_camera_id` is stale/absent
          - Applies temporal smoothing + short-occlusion TTL hold + bounded Truth-Check bias
          - Produces 1 wire `occupancy_observation` event per canonical `space_id`
        """
        eval_ts = time.monotonic() if now is None else float(now)
        lot_slots = [rec for (lc, _), rec in self.site.coverage.items() if lc == lot_code]

        # Run per-camera inference only on fresh camera frames belonging to this lot
        fresh_cam_evals: dict[str, dict[str, Any]] = {}
        latency_by_cam: dict[str, float] = {}
        misparked_all: list[dict[str, Any]] = []

        for cam_id, finp in camera_frames.items():
            if cam_id not in self.site.cameras_by_id:
                continue
            if self.site.cameras_by_id[cam_id].lot_code != lot_code:
                continue
            age_s = eval_ts - float(finp.captured_at)
            if age_s <= self.freshness_threshold_s and finp.image_bgr is not None:
                ev = self.evaluate_camera_frame(cam_id, finp.image_bgr)
                fresh_cam_evals[cam_id] = ev
                latency_by_cam[cam_id] = ev["latency_ms"]
                misparked_all.extend(ev["misparked"])

        emit_sustained_unknown = self.site.feature_flags.get("emit_unknown_on_sustained_unreadable", False)
        report_cone_blocked = self.site.feature_flags.get("report_cone_blocked_status", False)

        csv_rows: list[dict[str, Any]] = []
        sidecar_rows: list[dict[str, Any]] = []
        space_states: list[SpaceState] = []
        wire_events: list[dict[str, Any]] = []

        # Default lot-level producer & calibration when emitting uncovered/stale slots
        lot_cam_ids = [cid for cid, c in self.site.cameras_by_id.items() if c.lot_code == lot_code]
        default_cam_id = sorted(lot_cam_ids)[0]

        for rec in lot_slots:
            tkey = (lot_code, rec.slot_id)
            tracker = self._trackers.setdefault(tkey, TemporalSlotTracker())

            # Case 1: Uncalibrated / Uncovered slot (e.g. B1 M7-M10, B2 L11/R1)
            if rec.status == "uncovered_unknown" or not rec.owner_camera_id:
                st = SpaceState(
                    space_id=rec.space_id,
                    lot_code=lot_code,
                    compatibility=rec.compatibility,
                    physical_status=PhysicalStatus.UNKNOWN,
                    confidence=None,
                )
                prod_id = self.site.effective_producer_id(default_cam_id)
                cal_ver = self.site.cameras_by_id[default_cam_id].calibration_version
                wire_ev = build_occupancy_event(
                    producer_id=prod_id,
                    space_state=st,
                    boot_id=self.boot_id,
                    sequence_number=self._next_seq(prod_id),
                    calibration_version=cal_ver,
                    model_version=self.fusion_model.version,
                    occurred_at=occurred_at_iso,
                )
                space_states.append(st)
                wire_events.append(wire_ev)
                csv_rows.append(self._make_csv_row(rec, "unknown", 0.0, 0.0, 0.0, 0.0, 0.0, "unknown", -1))
                sidecar_rows.append({
                    "lot_code": lot_code,
                    "slot_id": rec.slot_id,
                    "space_id": rec.space_id,
                    "internal_state": "uncalibrated",
                    "wire_status": "unknown",
                    "wire_confidence": None,
                    "owning_camera": None,
                    "active_camera": None,
                    "secondary_cameras_used": [],
                    "failover_used": False,
                    "uncovered_reason": rec.uncovered_reason,
                })
                continue

            # Case 2: Covered slot -> check owner & secondary camera freshness
            candidate_cams = [rec.owner_camera_id, *rec.secondary_camera_ids]
            avail_obs = [
                fresh_cam_evals[cid]["slot_observations"][rec.slot_id]
                for cid in candidate_cams
                if cid in fresh_cam_evals and rec.slot_id in fresh_cam_evals[cid]["slot_observations"]
            ]

            if not avail_obs:
                # All covering cameras are stale (> freshness_threshold_s) -> wire unknown / null
                st = SpaceState(
                    space_id=rec.space_id,
                    lot_code=lot_code,
                    compatibility=rec.compatibility,
                    physical_status=PhysicalStatus.UNKNOWN,
                    confidence=None,
                )
                prod_id = self.site.effective_producer_id(rec.owner_camera_id)
                cal_ver = self.site.cameras_by_id[rec.owner_camera_id].calibration_version
                wire_ev = build_occupancy_event(
                    producer_id=prod_id,
                    space_state=st,
                    boot_id=self.boot_id,
                    sequence_number=self._next_seq(prod_id),
                    calibration_version=cal_ver,
                    model_version=self.fusion_model.version,
                    occurred_at=occurred_at_iso,
                )
                space_states.append(st)
                wire_events.append(wire_ev)
                csv_rows.append(self._make_csv_row(rec, "unknown", 0.0, 0.0, 0.0, 0.0, 0.0, "unknown", -1))
                sidecar_rows.append({
                    "lot_code": lot_code,
                    "slot_id": rec.slot_id,
                    "space_id": rec.space_id,
                    "internal_state": "stale_frame",
                    "wire_status": "unknown",
                    "wire_confidence": None,
                    "owning_camera": rec.owner_camera_id,
                    "active_camera": None,
                    "secondary_cameras_used": [],
                    "failover_used": False,
                })
                continue

            active_cam_id = avail_obs[0]["camera_id"]
            failover_used = active_cam_id != rec.owner_camera_id
            sec_used = [o["camera_id"] for o in avail_obs if o["camera_id"] != rec.owner_camera_id]

            # Visibility-weighted multi-camera score fusion across all fresh covering views
            w_sum = sum(max(0.05, o["visibility_score"]) for o in avail_obs)
            m1 = sum(o["model_1"] * o["visibility_score"] for o in avail_obs) / w_sum
            m2 = sum(o["model_2"] * o["visibility_score"] for o in avail_obs) / w_sum
            m3 = sum(o["model_3"] * o["visibility_score"] for o in avail_obs) / w_sum
            m4 = sum(o["model_4"] * o["visibility_score"] for o in avail_obs) / w_sum

            slot_bias = self.truth_store.get_bias(lot_code, rec.slot_id)
            pred = self.fusion_model.predict_slot(m1, m2, m3, m4, slot_bias=slot_bias)

            # Temporal EMA smoothing across rapid polling cycles
            raw_mean = pred["mean"]
            if tracker.smoothed_mean is None:
                smoothed = raw_mean
            else:
                smoothed = self.ema_alpha * raw_mean + (1.0 - self.ema_alpha) * tracker.smoothed_mean
            tracker.smoothed_mean = round(float(smoothed), 4)
            mean_prob = tracker.smoothed_mean

            # Check heavy palm-frond / unreadable condition (`veg_occlusion >= 0.45` with ambiguous score)
            min_veg_occ = min(o["veg_occlusion_ratio"] for o in avail_obs)
            is_unreadable_now = (min_veg_occ >= 0.45 and 0.25 <= mean_prob <= 0.75)

            if is_unreadable_now:
                if tracker.unreadable_since is None:
                    tracker.unreadable_since = eval_ts
                elapsed_unreadable = eval_ts - tracker.unreadable_since
                if elapsed_unreadable < self.occlusion_ttl_s and tracker.last_confirmed_status is not None:
                    internal_state = "short_occlusion"
                    wire_phys = tracker.last_confirmed_status
                    mean_prob = tracker.last_confirmed_mean
                elif emit_sustained_unknown:
                    internal_state = "sustained_unreadable"
                    wire_phys = PhysicalStatus.UNKNOWN
                else:
                    internal_state = "sustained_unreadable"
                    wire_phys = PhysicalStatus.OCCUPIED if mean_prob >= self.fusion_model.threshold else PhysicalStatus.AVAILABLE
            else:
                tracker.unreadable_since = None
                if mean_prob >= self.fusion_model.threshold:
                    internal_state = "occupied"
                    wire_phys = PhysicalStatus.OCCUPIED
                elif any(o["cone_detected"] for o in avail_obs):
                    internal_state = "blocked"
                    wire_phys = PhysicalStatus.UNKNOWN if report_cone_blocked else PhysicalStatus.AVAILABLE
                else:
                    internal_state = "vacant"
                    wire_phys = PhysicalStatus.AVAILABLE

                if wire_phys != PhysicalStatus.UNKNOWN:
                    tracker.last_confirmed_status = wire_phys
                    tracker.last_confirmed_mean = mean_prob

            wire_conf = status_confidence(wire_phys, mean_prob)
            st = SpaceState(
                space_id=rec.space_id,
                lot_code=lot_code,
                compatibility=rec.compatibility,
                physical_status=wire_phys,
                confidence=wire_conf,
            )

            prod_id = self.site.effective_producer_id(active_cam_id)
            cal_ver = self.site.cameras_by_id[active_cam_id].calibration_version
            wire_ev = build_occupancy_event(
                producer_id=prod_id,
                space_state=st,
                boot_id=self.boot_id,
                sequence_number=self._next_seq(prod_id),
                calibration_version=cal_ver,
                model_version=self.fusion_model.version,
                occurred_at=occurred_at_iso,
            )
            space_states.append(st)
            wire_events.append(wire_ev)

            init_state = "occupied" if pred["raw_prob"] >= self.fusion_model.threshold else "available"
            final_str = wire_phys.value
            final_id = 1 if wire_phys == PhysicalStatus.OCCUPIED else (0 if wire_phys == PhysicalStatus.AVAILABLE else -1)
            csv_rows.append(
                self._make_csv_row(rec, init_state, m1, m2, m3, m4, mean_prob, final_str, final_id)
            )

            occ_type = next((o["occupant_type"] for o in avail_obs if o["occupant_type"]), None)
            compat_mis = any(o["compatibility_mismatch"] for o in avail_obs)
            sidecar_rows.append({
                "lot_code": lot_code,
                "slot_id": rec.slot_id,
                "space_id": rec.space_id,
                "internal_state": internal_state,
                "wire_status": final_str,
                "wire_confidence": wire_conf,
                "mean": round(mean_prob, 4),
                "occupant_type": occ_type if wire_phys == PhysicalStatus.OCCUPIED else None,
                "compatibility_mismatch": bool(compat_mis and wire_phys == PhysicalStatus.OCCUPIED),
                "owning_camera": rec.owner_camera_id,
                "active_camera": active_cam_id,
                "secondary_cameras_used": sec_used,
                "failover_used": failover_used,
                "applied_truth_bias": pred["applied_bias"],
                "bias_flipped": pred["bias_flipped"],
                "osd_reading": fresh_cam_evals[active_cam_id].get("osd_reading"),
            })

        return LotEvaluationResult(
            lot_code=lot_code,
            evaluated_at=eval_ts,
            csv_rows=csv_rows,
            sidecar_rows=sidecar_rows,
            space_states=space_states,
            wire_events=wire_events,
            misparked_aisle_detections=misparked_all,
            latency_ms_by_camera=latency_by_cam,
        )

    def build_lot_heartbeat(self, lot_code: str, camera_id: str | None = None, occurred_at_iso: str | None = None) -> dict[str, Any]:
        lot_cam_ids = [cid for cid, c in self.site.cameras_by_id.items() if c.lot_code == lot_code]
        cid = camera_id or sorted(lot_cam_ids)[0]
        prod_id = self.site.effective_producer_id(cid)
        hb_seq = self._next_seq(f"{prod_id}:__hb__")
        return build_heartbeat_event(
            producer_id=prod_id,
            boot_id=self.boot_id,
            lot_code=lot_code,
            sequence_number=hb_seq,
            occurred_at=occurred_at_iso,
        )

    @staticmethod
    def _make_csv_row(
        rec: Any,
        init_state: str,
        m1: float,
        m2: float,
        m3: float,
        m4: float,
        mean: float,
        final_state: str,
        final_id: int,
    ) -> dict[str, Any]:
        return {
            "area": rec.lot_code,
            "slot_id": rec.slot_id,
            "zone": rec.zone,
            "compatibility": rec.compatibility.value,
            "space_id": rec.space_id,
            "initial_state": init_state,
            "model_1": round(float(m1), 4),
            "model_2": round(float(m2), 4),
            "model_3": round(float(m3), 4),
            "model_4": round(float(m4), 4),
            "mean": round(float(mean), 4),
            "final_state": final_state,
            "final_id": int(final_id),
            "backend_display_code": f"TBD ({rec.lot_code}-P...)",
        }

    @staticmethod
    def write_14col_csv(rows: Sequence[Mapping[str, Any]], out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(CSV_14_COLUMNS))
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r[k] for k in CSV_14_COLUMNS})

    @staticmethod
    def write_sidecar_jsonl(rows: Sequence[Mapping[str, Any]], out_path: Path, append: bool = False) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with open(out_path, mode, encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
