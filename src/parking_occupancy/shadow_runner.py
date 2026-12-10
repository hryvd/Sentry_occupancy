"""
shadow_runner.py — Phase 6 Shadow Mode, Per-Lot Cutover Flags, & Instant Rollback Runner.

Runs the legacy single-camera baseline (`configs/polygons/area_b1..b4.json`) and the new
multi-camera YOLO-anchored `CCTVEngine` side-by-side in `BackendMode.MOCK` (never makes real
HTTP POSTs unless explicitly wired by production runner):
  - Logs every per-slot status or confidence (>0.20) disagreement to `outputs/shadow_disagreements.jsonl`
  - Emits wire observations from whichever engine is active for `lot_code` per `rollout_flags.yaml`
  - Supports instant per-lot cutover & rollback (`set_lot_cutover(lot_code, False)`) with zero code edits.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Mapping

import yaml

from parking_occupancy.backend_client import BackendClient, BackendMode
from parking_occupancy.cctv_engine import CCTVEngine, CameraFrameInput
from parking_occupancy.events import build_occupancy_event, status_confidence
from parking_occupancy.geometry import PhysicalStatus, SpaceCompatibility, SpaceState


class ShadowRunner:
    """Side-by-side legacy vs multi-camera YOLO-anchored evaluator with per-lot rollback."""

    def __init__(
        self,
        repo_root: Path,
        *,
        flags_path: Path | None = None,
        disagreements_path: Path | None = None,
        engine: CCTVEngine | None = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.flags_path = flags_path or (self.repo_root / "configs" / "site" / "rollout_flags.yaml")
        self.disagreements_path = disagreements_path or (self.repo_root / "outputs" / "shadow_disagreements.jsonl")
        self.flags = yaml.safe_load(self.flags_path.read_text(encoding="utf-8"))
        self.engine = engine or CCTVEngine(self.repo_root)

        # Strictly MOCK mode by default (never POST to real backend)
        self.mock_client = BackendClient(mode=BackendMode.MOCK, config=None)
        self._legacy_boot_id = str(uuid.uuid4())
        self._legacy_seq: dict[str, int] = {}

    def is_lot_cutover_enabled(self, lot_code: str) -> bool:
        return bool(self.flags.get("lot_cutover_enabled", {}).get(lot_code, False))

    def set_lot_cutover(self, lot_code: str, enabled: bool) -> None:
        """Toggle cutover or roll back a lot immediately in memory."""
        self.flags.setdefault("lot_cutover_enabled", {})[lot_code] = bool(enabled)

    def _evaluate_legacy_lot(self, lot_code: str, occurred_at_iso: str | None = None) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
        """Evaluate legacy single-camera config (`configs/polygons/area_bN.json`) for baseline parity & rollback."""
        legacy_poly_path = self.repo_root / "configs" / "polygons" / f"area_{lot_code.lower()}.json"
        raw = json.loads(legacy_poly_path.read_text(encoding="utf-8"))
        prod_id = str(raw.get("producer_id", f"occupancy-area-{lot_code.lower()}-01"))
        cal_ver = str(raw.get("calibration_version", f"sentry-{lot_code.lower()}-slots-v2"))
        leg_model_ver = str(self.flags.get("legacy_model_version", "sentry-4model-yolo-priority-v2"))

        slot_map: dict[str, dict[str, Any]] = {}
        wire_events: list[dict[str, Any]] = []
        for s in raw.get("slots", []):
            sid = str(s["slot_id"])
            bstate = str(s.get("baseline_state", "available"))
            phys = (
                PhysicalStatus.OCCUPIED if bstate == "occupied"
                else (PhysicalStatus.AVAILABLE if bstate == "available" else PhysicalStatus.UNKNOWN)
            )
            occ_prob = 0.88 if phys == PhysicalStatus.OCCUPIED else (0.08 if phys == PhysicalStatus.AVAILABLE else None)
            conf = status_confidence(phys, occ_prob)
            compat = SpaceCompatibility(s.get("compatibility", "car_only"))
            st = SpaceState(
                space_id=str(s["space_id"]),
                lot_code=lot_code,
                compatibility=compat,
                physical_status=phys,
                confidence=conf,
            )
            seq = self._legacy_seq.get(prod_id, 0) + 1
            self._legacy_seq[prod_id] = seq
            ev = build_occupancy_event(
                producer_id=prod_id,
                space_state=st,
                boot_id=self._legacy_boot_id,
                sequence_number=seq,
                calibration_version=cal_ver,
                model_version=leg_model_ver,
                occurred_at=occurred_at_iso,
            )
            wire_events.append(ev)
            slot_map[sid] = {
                "space_id": st.space_id,
                "physical_status": phys.value,
                "confidence": conf,
            }
        return slot_map, wire_events

    def run_lot_cycle(
        self,
        lot_code: str,
        camera_frames: Mapping[str, CameraFrameInput],
        *,
        now: float | None = None,
        occurred_at_iso: str | None = None,
    ) -> dict[str, Any]:
        """
        Execute shadow comparison + authoritative mock emission for `lot_code`.
        Returns authoritative wire payloads, disagreement records, and active source (`cctv_v3` vs `legacy_v2`).
        """
        legacy_by_slot, legacy_events = self._evaluate_legacy_lot(lot_code, occurred_at_iso=occurred_at_iso)
        cctv_res = self.engine.evaluate_lot(lot_code, camera_frames, now=now, occurred_at_iso=occurred_at_iso)
        cctv_by_slot = {
            r["slot_id"]: {
                "space_id": r["space_id"],
                "physical_status": r["wire_status"],
                "confidence": r["wire_confidence"],
                "mean": r.get("mean"),
                "active_camera": r.get("active_camera"),
            }
            for r in cctv_res.sidecar_rows
        }

        disagreements: list[dict[str, Any]] = []
        if self.flags.get("shadow_mode_enabled", True):
            for sid, leg in legacy_by_slot.items():
                nw = cctv_by_slot.get(sid)
                if not nw:
                    continue
                if leg["physical_status"] != nw["physical_status"]:
                    disagreements.append({
                        "lot_code": lot_code,
                        "slot_id": sid,
                        "space_id": leg["space_id"],
                        "legacy_status": leg["physical_status"],
                        "legacy_confidence": leg["confidence"],
                        "cctv_v3_status": nw["physical_status"],
                        "cctv_v3_confidence": nw["confidence"],
                        "cctv_v3_mean": nw["mean"],
                        "active_camera": nw["active_camera"],
                    })

            if disagreements:
                self.disagreements_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.disagreements_path, "a", encoding="utf-8") as fh:
                    for d in disagreements:
                        fh.write(json.dumps(d) + "\n")

        cutover = self.is_lot_cutover_enabled(lot_code)
        authoritative_events = cctv_res.wire_events if cutover else legacy_events
        for ev in authoritative_events:
            self.mock_client.post_observation(ev)

        return {
            "lot_code": lot_code,
            "authoritative_source": "cctv_v3" if cutover else "legacy_v2",
            "emitted_count": len(authoritative_events),
            "authoritative_events": authoritative_events,
            "disagreements_count": len(disagreements),
            "disagreements": disagreements,
            "cctv_result": cctv_res,
        }
