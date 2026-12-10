"""
events.py — Occupancy observation and heartbeat event serialization.

Produces OCCUPANCY_OBSERVATION and DEVICE_HEARTBEAT events matching the
CANDIDATE-2026-10-30.2 provisional schema (schema_version: "1.0.0").

Wire contract (provisional — not yet approved):
  POST /api/v1/observations/occupancy
  {
    "schema_version": "1.0.0",
    "event_id": "<uuid4>",
    "event_type": "occupancy_observation",
    "occurred_at": "<ISO8601 UTC>",
    "producer_id": "<device_id>",
    "correlation_id": null,          ← ALWAYS null for occupancy
    "data": {
      "lot_code": "B2",              ← area code ("B1"|"B2"|"B3"|"B4"), NOT "B"
      "space_id": "<uuid>",
      "physical_status": "occupied|available|unknown",
      "confidence": 0.92,            ← certainty in physical_status; null when unknown
      "boot_id": "<uuid4>",
      "sequence_number": 17,
      "calibration_version": "sentry-b2-slots-v2",
      "model_version": "sentry-4model-yolo-priority-v2"
    }
  }

Important:
  - correlation_id is ALWAYS null — occupancy is not tied to an access attempt.
  - confidence is certainty in the reported physical_status (e.g. 1 - P(occupied) when available).
  - Original event_id/body/occurred_at are preserved on retry (no new UUID on resend).
  - Heartbeat events use event_type: "device_heartbeat" with boot_id, lot_code, and sequence_number.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Sequence

from parking_occupancy.geometry import PhysicalStatus, SpaceState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Payload builders
# ---------------------------------------------------------------------------

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def status_confidence(
    physical_status: PhysicalStatus,
    occupancy_probability: float | None,
) -> float | None:
    """
    Convert fused occupancy probability P(occupied) in [0, 1] to certainty in
    the reported physical_status, per backend wire contract:
      - occupied  -> round(P(occupied), 4)
      - available -> round(1.0 - P(occupied), 4)
      - unknown   -> None
    """
    if physical_status == PhysicalStatus.UNKNOWN or occupancy_probability is None:
        return None
    p = max(0.0, min(1.0, float(occupancy_probability)))
    certainty = p if physical_status == PhysicalStatus.OCCUPIED else (1.0 - p)
    return round(certainty, 4)


def build_occupancy_event(
    *,
    producer_id: str,
    space_state: SpaceState,
    boot_id: str,
    sequence_number: int,
    calibration_version: str,
    model_version: str,
    occurred_at: str | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    """Build a provisional occupancy_observation event payload."""
    return {
        "schema_version": "1.0.0",
        "event_id": event_id or str(uuid.uuid4()),
        "event_type": "occupancy_observation",
        "occurred_at": occurred_at or _utc_now_iso(),
        "producer_id": producer_id,
        "correlation_id": None,  # Always null for occupancy
        "data": {
            "lot_code": space_state.lot_code,
            "space_id": space_state.space_id,
            "physical_status": space_state.physical_status.value,
            "confidence": space_state.confidence
                if space_state.physical_status != PhysicalStatus.UNKNOWN
                else None,
            "boot_id": boot_id,
            "sequence_number": sequence_number,
            "calibration_version": calibration_version,
            "model_version": model_version,
        },
    }


def build_heartbeat_event(
    *,
    producer_id: str,
    boot_id: str,
    lot_code: str,
    sequence_number: int = 1,
    occurred_at: str | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    """Build a provisional device_heartbeat event payload."""
    return {
        "schema_version": "1.0.0",
        "event_id": event_id or str(uuid.uuid4()),
        "event_type": "device_heartbeat",
        "occurred_at": occurred_at or _utc_now_iso(),
        "producer_id": producer_id,
        "correlation_id": None,
        "data": {
            "boot_id": boot_id,
            "lot_code": lot_code,
            "sequence_number": sequence_number,
        },
    }


# ---------------------------------------------------------------------------
# Event emitter (tracks changes and periodic refreshes)
# ---------------------------------------------------------------------------

@dataclass
class _SpaceRecord:
    last_emitted_status: PhysicalStatus | None = None
    last_emitted_at: float = 0.0


class EventEmitter:
    """
    Tracks per-space state and emits events on:
      1. State changes (occupied ↔ available ↔ unknown)
      2. Periodic heartbeat / refresh observations

    Preserves original event_id + occurred_at on retry.
    """

    def __init__(
        self,
        *,
        producer_id: str,
        model_version: str,
        calibration_version: str,
        client,  # BackendClient (injected)
        lot_code: str | None = None,
        heartbeat_interval_s: float = 60.0,
        refresh_interval_s: float = 300.0,
    ) -> None:
        self._producer_id = producer_id
        self._model_version = model_version
        self._calibration_version = calibration_version
        self._client = client
        self._lot_code = lot_code
        self._heartbeat_interval = heartbeat_interval_s
        self._refresh_interval = refresh_interval_s
        self._records: dict[str, _SpaceRecord] = {}
        self._last_heartbeat_at: float = 0.0
        self._heartbeat_seq: int = 0

    def emit_changes(
        self,
        timestamp: float,
        states: Sequence[SpaceState],
    ) -> None:
        """Emit events for changed states and periodic refreshes."""
        boot_id = self._client.boot_id if hasattr(self._client, "boot_id") else "unknown"

        for state in states:
            rec = self._records.setdefault(state.space_id, _SpaceRecord())
            changed = rec.last_emitted_status != state.physical_status
            due_refresh = (timestamp - rec.last_emitted_at) >= self._refresh_interval

            if changed or due_refresh:
                seq = self._client.next_sequence(state.space_id)
                payload = build_occupancy_event(
                    producer_id=self._producer_id,
                    space_state=state,
                    boot_id=boot_id,
                    sequence_number=seq,
                    calibration_version=self._calibration_version,
                    model_version=self._model_version,
                )
                self._client.post_observation(payload)
                rec.last_emitted_status = state.physical_status
                rec.last_emitted_at = timestamp

        # Periodic heartbeat (every 60 s; backend marks camera offline after ~180 s)
        if (timestamp - self._last_heartbeat_at) >= self._heartbeat_interval:
            lot_code = states[0].lot_code if states else (self._lot_code or "?")
            if hasattr(self._client, "next_sequence"):
                hb_seq = self._client.next_sequence("__heartbeat__")
            else:
                self._heartbeat_seq += 1
                hb_seq = self._heartbeat_seq
            hb = build_heartbeat_event(
                producer_id=self._producer_id,
                boot_id=boot_id,
                lot_code=lot_code,
                sequence_number=hb_seq,
            )
            self._client.post_heartbeat(hb)
            self._last_heartbeat_at = timestamp

    def flush(self) -> None:
        """Flush any pending retries in the client queue."""
        self._client.flush()

