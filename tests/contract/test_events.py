"""
tests/contract/test_events.py — Contract tests for events.py

Verifies that occupancy_observation and device_heartbeat payloads
conform to CANDIDATE-2026-10-30.2 provisional schema:
  - All required fields present
  - correlation_id is ALWAYS null
  - confidence is null when status is unknown
  - schema_version is "1.0.0"
  - Retry preserves original event_id and occurred_at
"""

from __future__ import annotations

import re
import uuid

import pytest

from parking_occupancy.backend_client import BackendClient, BackendMode
from parking_occupancy.capture import CaptureConfig
from parking_occupancy.events import (
    EventEmitter,
    build_heartbeat_event,
    build_occupancy_event,
    status_confidence,
)
from parking_occupancy.geometry import PhysicalStatus, SpaceCompatibility, SpaceState


UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}.*Z$")


def occupied_state() -> SpaceState:
    return SpaceState(
        space_id="30000000-0000-4000-8000-000000000001",
        lot_code="A",
        compatibility=SpaceCompatibility.CAR_ONLY,
        physical_status=PhysicalStatus.OCCUPIED,
        confidence=0.94,
    )


def unknown_state() -> SpaceState:
    return SpaceState(
        space_id="30000000-0000-4000-8000-000000000001",
        lot_code="A",
        compatibility=SpaceCompatibility.CAR_ONLY,
        physical_status=PhysicalStatus.UNKNOWN,
        confidence=None,
    )


# ---------------------------------------------------------------------------
# Occupancy observation
# ---------------------------------------------------------------------------

def test_occupancy_event_required_fields():
    evt = build_occupancy_event(
        producer_id="occupancy-lot-a-01",
        space_state=occupied_state(),
        boot_id=str(uuid.uuid4()),
        sequence_number=1,
        calibration_version="lot-a-polygons-1",
        model_version="occupancy-demo-1",
    )
    assert evt["schema_version"] == "1.0.0"
    assert evt["event_type"] == "occupancy_observation"
    assert evt["correlation_id"] is None   # ALWAYS null
    assert UUID_RE.match(evt["event_id"])
    assert ISO_UTC_RE.match(evt["occurred_at"])

    data = evt["data"]
    assert data["lot_code"] == "A"
    assert data["space_id"] == "30000000-0000-4000-8000-000000000001"
    assert data["physical_status"] == "occupied"
    assert data["confidence"] == pytest.approx(0.94)
    assert data["sequence_number"] == 1
    assert data["calibration_version"] == "lot-a-polygons-1"
    assert data["model_version"] == "occupancy-demo-1"


def test_correlation_id_always_null():
    """correlation_id MUST be null for occupancy events — never set to an access attempt ID."""
    for status in [PhysicalStatus.OCCUPIED, PhysicalStatus.AVAILABLE, PhysicalStatus.UNKNOWN]:
        state = SpaceState("sp-1", "A", SpaceCompatibility.CAR_ONLY, status,
                           None if status == PhysicalStatus.UNKNOWN else 0.8)
        evt = build_occupancy_event(
            producer_id="dev-01",
            space_state=state,
            boot_id=str(uuid.uuid4()),
            sequence_number=1,
            calibration_version="v1",
            model_version="v1",
        )
        assert evt["correlation_id"] is None, f"correlation_id must be null for status={status}"


def test_confidence_null_when_unknown():
    """confidence MUST be null when physical_status is unknown."""
    evt = build_occupancy_event(
        producer_id="dev-01",
        space_state=unknown_state(),
        boot_id=str(uuid.uuid4()),
        sequence_number=5,
        calibration_version="v1",
        model_version="v1",
    )
    assert evt["data"]["physical_status"] == "unknown"
    assert evt["data"]["confidence"] is None


def test_confidence_present_when_occupied():
    evt = build_occupancy_event(
        producer_id="dev-01",
        space_state=occupied_state(),
        boot_id=str(uuid.uuid4()),
        sequence_number=1,
        calibration_version="v1",
        model_version="v1",
    )
    assert evt["data"]["confidence"] is not None
    assert 0.0 <= evt["data"]["confidence"] <= 1.0


def test_retry_preserves_event_id_and_timestamp():
    """
    On retry, the original event_id and occurred_at MUST be preserved.
    A retry is NOT a new event — it must be idempotent.
    """
    original = build_occupancy_event(
        producer_id="dev-01",
        space_state=occupied_state(),
        boot_id=str(uuid.uuid4()),
        sequence_number=3,
        calibration_version="v1",
        model_version="v1",
    )
    # Simulate retry by passing same event_id and occurred_at
    retry = build_occupancy_event(
        producer_id="dev-01",
        space_state=occupied_state(),
        boot_id=original["data"]["boot_id"],
        sequence_number=3,
        calibration_version="v1",
        model_version="v1",
        event_id=original["event_id"],        # preserved
        occurred_at=original["occurred_at"],  # preserved
    )
    assert retry["event_id"] == original["event_id"]
    assert retry["occurred_at"] == original["occurred_at"]


def test_sequence_numbers_differ_per_emission():
    state = occupied_state()
    boot_id = str(uuid.uuid4())
    evt1 = build_occupancy_event(
        producer_id="dev-01", space_state=state, boot_id=boot_id,
        sequence_number=10, calibration_version="v1", model_version="v1",
    )
    evt2 = build_occupancy_event(
        producer_id="dev-01", space_state=state, boot_id=boot_id,
        sequence_number=11, calibration_version="v1", model_version="v1",
    )
    assert evt2["data"]["sequence_number"] == evt1["data"]["sequence_number"] + 1


# ---------------------------------------------------------------------------
# Heartbeat & Backend Contract Alignment (B1-B4, status certainty, sequences)
# ---------------------------------------------------------------------------

def test_heartbeat_required_fields():
    hb = build_heartbeat_event(
        producer_id="occupancy-area-b2-01",
        boot_id=str(uuid.uuid4()),
        lot_code="B2",
        sequence_number=7,
    )
    assert hb["schema_version"] == "1.0.0"
    assert hb["event_type"] == "device_heartbeat"
    assert hb["correlation_id"] is None
    assert UUID_RE.match(hb["event_id"])
    assert ISO_UTC_RE.match(hb["occurred_at"])
    assert hb["data"]["lot_code"] == "B2"
    assert UUID_RE.match(hb["data"]["boot_id"])
    assert hb["data"]["sequence_number"] == 7


def test_heartbeat_retry_preserves_event_id_and_timestamp():
    boot_id = str(uuid.uuid4())
    original = build_heartbeat_event(
        producer_id="occupancy-area-b3-01",
        boot_id=boot_id,
        lot_code="B3",
        sequence_number=2,
    )
    retry = build_heartbeat_event(
        producer_id="occupancy-area-b3-01",
        boot_id=boot_id,
        lot_code="B3",
        sequence_number=2,
        event_id=original["event_id"],
        occurred_at=original["occurred_at"],
    )
    assert retry["event_id"] == original["event_id"]
    assert retry["occurred_at"] == original["occurred_at"]
    assert retry["data"]["sequence_number"] == 2


@pytest.mark.parametrize("area_code", ["B1", "B2", "B3", "B4"])
def test_sentry_area_lot_codes_not_generic_b(area_code: str):
    """Backend requires lot_code B1/B2/B3/B4 (the area), never generic 'B'."""
    state = SpaceState(
        space_id="30000000-0000-4000-8000-000000000101",
        lot_code=area_code,
        compatibility=SpaceCompatibility.CAR_ONLY,
        physical_status=PhysicalStatus.OCCUPIED,
        confidence=0.88,
    )
    evt = build_occupancy_event(
        producer_id=f"occupancy-area-{area_code.lower()}-01",
        space_state=state,
        boot_id=str(uuid.uuid4()),
        sequence_number=1,
        calibration_version=f"sentry-{area_code.lower()}-slots-v2",
        model_version="sentry-4model-yolo-priority-v2",
    )
    assert evt["data"]["lot_code"] == area_code
    assert evt["data"]["lot_code"] != "B"


def test_status_confidence_reports_certainty_in_status():
    """Backend expects certainty in the reported status (e.g. 0.92 for an empty slot with P(occ)=0.08)."""
    assert status_confidence(PhysicalStatus.AVAILABLE, 0.08) == pytest.approx(0.92)
    assert status_confidence(PhysicalStatus.OCCUPIED, 0.8663) == pytest.approx(0.8663)
    assert status_confidence(PhysicalStatus.UNKNOWN, 0.50) is None
    assert status_confidence(PhysicalStatus.AVAILABLE, None) is None


def test_event_emitter_increments_heartbeat_sequence_every_60s(tmp_path):
    cfg_file = tmp_path / "cam_b2.yaml"
    cfg_file.write_text(
        "camera_id: cam-area-b2-01\n"
        "lot_code: B2\n"
        "device_id: occupancy-area-b2-01\n"
        "model_version: sentry-4model-yolo-priority-v2\n"
        "source: ''\n"
        "reference_resolution: [2048, 1536]\n"
        "polygon_config: configs/polygons/area_b2.json\n"
        "heartbeat_interval_s: 60.0\n",
        encoding="utf-8",
    )
    cfg = CaptureConfig.from_yaml(cfg_file)
    inner = BackendClient(mode=BackendMode.MOCK, config=cfg)
    heartbeats: list[dict] = []

    class _SpyClient:
        boot_id = inner.boot_id
        next_sequence = inner.next_sequence
        post_observation = inner.post_observation
        flush = inner.flush

        @staticmethod
        def post_heartbeat(payload: dict) -> None:
            heartbeats.append(payload)

    emitter = EventEmitter(
        producer_id=cfg.device_id,
        model_version=cfg.model_version,
        calibration_version="sentry-b2-slots-v2",
        client=_SpyClient(),
        lot_code="B2",
        heartbeat_interval_s=60.0,
    )
    states = [
        SpaceState(
            space_id="30000000-0000-4000-8000-000000000103",
            lot_code="B2",
            compatibility=SpaceCompatibility.CAR_ONLY,
            physical_status=PhysicalStatus.AVAILABLE,
            confidence=status_confidence(PhysicalStatus.AVAILABLE, 0.0558),
        )
    ]
    emitter.emit_changes(60.0, states)
    emitter.emit_changes(90.0, states)   # < 60s elapsed -> no second heartbeat yet
    emitter.emit_changes(120.0, states)  # >= 60s elapsed -> second heartbeat
    assert len(heartbeats) == 2
    assert [hb["data"]["sequence_number"] for hb in heartbeats] == [1, 2]
    assert all(hb["data"]["lot_code"] == "B2" for hb in heartbeats)


