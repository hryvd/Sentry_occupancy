"""
data_engine.py — Phase 3 Data Engine:
  - Adaptive stream/recording frame sampler (hour, brightness/night, motion diversity)
  - 64-bit dHash perceptual deduplication
  - Per-camera OSD masking (identical at train & inference) and OSD counter-band OCR
  - Privacy anonymization (Gaussian blur on license-plate / face candidate regions; never reads plates)
  - Camera-and-time-block dataset splitting (never random frame splits)
  - COCO/YOLOX detection export + per-slot ground-truth review queue
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class OSDReading:
    """Parsed weak-supervision counter values from a camera's burned-in OSD band."""
    parking_num: int | None
    used_parking_num: int | None
    remain_parking_num: int | None
    raw_text: str
    ocr_confidence: float
    is_consistent: bool  # True when parking_num == used + remain


@dataclass(frozen=True)
class FrameMetadata:
    frame_id: str
    camera_id: str
    dataset_camera: str
    lot_code: str
    session_block: str  # e.g. "2026-11-02_morning" or "2026-11-18_night"
    lighting_slice: str  # "day" | "shadow" | "dusk" | "night"
    dhash_hex: str
    mean_luma: float
    mean_saturation: float
    is_ir_or_night: bool
    osd: OSDReading


# ---------------------------------------------------------------------------
# 1. Perceptual Hash (64-bit dHash) & Adaptive Stream Sampler
# ---------------------------------------------------------------------------

def compute_dhash(image_bgr: np.ndarray, hash_size: int = 8) -> int:
    """Compute 64-bit horizontal gradient perceptual hash (dHash)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance_64(h1: int, h2: int) -> int:
    return int((h1 ^ h2).bit_count())


def classify_lighting_slice(image_bgr: np.ndarray) -> tuple[str, float, float, bool]:
    """Classify frame into day / shadow / dusk / night from luminance & HSV contrast."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    luma = float(hsv[:, :, 2].mean())
    sat = float(hsv[:, :, 1].mean())
    p90 = float(np.percentile(hsv[:, :, 2], 90))
    p20 = float(np.percentile(hsv[:, :, 2], 20))

    if luma < 42.0 or sat < 12.0:
        return "night", round(luma, 2), round(sat, 2), True
    if luma < 72.0:
        return "dusk", round(luma, 2), round(sat, 2), False
    if (p90 - p20) > 135.0:
        return "shadow", round(luma, 2), round(sat, 2), False
    return "day", round(luma, 2), round(sat, 2), False


class AdaptiveFrameSampler:
    """
    Samples diverse frames from video clips/streams while deduplicating static periods via dHash.
    Ensures representation across lighting slices (day, shadow, dusk, night) and visual changes.
    """

    def __init__(
        self,
        *,
        min_hamming_dist: int = 6,
        min_interval_s: float = 10.0,
        force_keep_on_lighting_change: bool = True,
    ) -> None:
        self.min_hamming_dist = min_hamming_dist
        self.min_interval_s = min_interval_s
        self.force_keep_on_lighting_change = force_keep_on_lighting_change
        self._seen_hashes: list[int] = []
        self._seen_slices: set[str] = set()
        self._last_kept_ts: float = -1e9

    def should_keep(self, image_bgr: np.ndarray, timestamp_s: float, mask: np.ndarray | None = None) -> tuple[bool, int, str]:
        work = cv2.bitwise_and(image_bgr, image_bgr, mask=mask) if mask is not None else image_bgr
        dh = compute_dhash(work)
        l_slice, _, _, _ = classify_lighting_slice(work)

        if timestamp_s - self._last_kept_ts < self.min_interval_s:
            if not (self.force_keep_on_lighting_change and l_slice not in self._seen_slices):
                return False, dh, l_slice

        is_novel_slice = self.force_keep_on_lighting_change and (l_slice not in self._seen_slices)
        is_novel_hash = all(hamming_distance_64(dh, prev) >= self.min_hamming_dist for prev in self._seen_hashes)

        if is_novel_slice or is_novel_hash:
            self._seen_hashes.append(dh)
            self._seen_slices.add(l_slice)
            self._last_kept_ts = timestamp_s
            return True, dh, l_slice
        return False, dh, l_slice


# ---------------------------------------------------------------------------
# 2. Identical Train/Inference Image Masking (OSD + Vignette) & Privacy Blur
# ---------------------------------------------------------------------------

def build_visual_model_mask(
    width: int,
    height: int,
    valid_mask_polygon: Sequence[Sequence[float]],
    osd_mask_boxes: Sequence[dict[str, Any]],
) -> np.ndarray:
    """
    Build binary uint8 mask (255 = visible valid pixels, 0 = black vignette or burned-in OSD).
    MUST be applied identically before any visual detector or classifier at train and inference.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    if valid_mask_polygon:
        pts = np.array(valid_mask_polygon, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
    else:
        mask[:, :] = 255

    for obx in osd_mask_boxes:
        x0, y0, x1, y1 = [int(round(float(v))) for v in obx["bbox_px"]]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(width, x1), min(height, y1)
        mask[y0:y1, x0:x1] = 0
    return mask


def apply_visual_model_mask(
    image_bgr: np.ndarray,
    valid_mask_polygon: Sequence[Sequence[float]],
    osd_mask_boxes: Sequence[dict[str, Any]],
    fill_value: int = 114,
) -> np.ndarray:
    """Mask out OSD text and fisheye vignette corners with neutral grey (114) for YOLOX/crop models."""
    h, w = image_bgr.shape[:2]
    mask = build_visual_model_mask(w, h, valid_mask_polygon, osd_mask_boxes)
    out = np.full_like(image_bgr, fill_value)
    out[mask > 0] = image_bgr[mask > 0]
    return out


def blur_plates_and_faces(
    image_bgr: np.ndarray,
    vehicle_boxes_xyxy: Sequence[Sequence[float]] = (),
    explicit_blur_boxes: Sequence[Sequence[float]] = (),
) -> np.ndarray:
    """
    Privacy guardrail (SEC-02): blur lower bumper/plate zones of near-field vehicle boxes
    plus any explicit pedestrian/plate boxes before saving retained/review images.
    Never runs OCR on plates.
    """
    out = image_bgr.copy()
    h, w = out.shape[:2]

    def _blur_rect(x0: float, y0: float, x1: float, y1: float) -> None:
        ix0, iy0 = max(0, int(round(x0))), max(0, int(round(y0)))
        ix1, iy1 = min(w, int(round(x1))), min(h, int(round(y1)))
        if ix1 - ix0 >= 6 and iy1 - iy0 >= 6:
            out[iy0:iy1, ix0:ix1] = cv2.GaussianBlur(out[iy0:iy1, ix0:ix1], (25, 25), 9)

    for bx in explicit_blur_boxes:
        _blur_rect(bx[0], bx[1], bx[2], bx[3])

    # Automatically blur potential plate bands on any large/near-field vehicle detection
    for vb in vehicle_boxes_xyxy:
        x0, y0, x1, y1 = float(vb[0]), float(vb[1]), float(vb[2]), float(vb[3])
        bw, bh = x1 - x0, y1 - y0
        if bw >= 95.0 and bh >= 75.0:
            # Lower 28% central 60% of vehicle box (bumper/plate band)
            px0 = x0 + 0.20 * bw
            px1 = x1 - 0.20 * bw
            py0 = y0 + 0.68 * bh
            py1 = y0 + 0.96 * bh
            _blur_rect(px0, py0, px1, py1)

    return out


# ---------------------------------------------------------------------------
# 3. OSD Counter-Band OCR (Weak Supervision Only — Never Reads Plates)
# ---------------------------------------------------------------------------

def _build_bitmap_digit_templates() -> dict[int, np.ndarray]:
    """Build normalized 20x32 synthetic glyph templates for 0..9 matching CCTV OSD serif/mono digits."""
    templates: dict[int, np.ndarray] = {}
    for d in range(10):
        canvas = np.zeros((40, 28), dtype=np.uint8)
        cv2.putText(canvas, str(d), (3, 33), cv2.FONT_HERSHEY_TRIPLEX, 1.05, 255, 2, cv2.LINE_AA)
        ys, xs = np.where(canvas > 40)
        crop = canvas[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        templates[d] = cv2.resize(crop, (20, 32), interpolation=cv2.INTER_AREA)
    return templates


_DIGIT_TEMPLATES: dict[int, np.ndarray] | None = None


def extract_osd_counter_band(
    image_bgr: np.ndarray,
    counter_bbox_px: Sequence[float],
    known_Templates: dict[str, np.ndarray] | None = None,
) -> OSDReading:
    """
    Crop ONLY the `counter_band` box (`parkingNum: X usedParkingNum: Y remainParkingNum: Z`)
    and parse the 3 integer counters via white-glyph connected-component segmentation + template matching.
    """
    global _DIGIT_TEMPLATES
    if _DIGIT_TEMPLATES is None:
        _DIGIT_TEMPLATES = _build_bitmap_digit_templates()
    tmpls = known_Templates or _DIGIT_TEMPLATES

    h, w = image_bgr.shape[:2]
    x0, y0, x1, y1 = [int(round(float(v))) for v in counter_bbox_px]
    x0, y0 = max(0, x0), max(0, y0)
    # Read full horizontal counter strip up to x0+1230 even when visual osd_mask_box is tightened around nearby stalls
    x1 = min(w, max(x1, x0 + 1230))
    y1 = min(h, y1)
    crop = image_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return OSDReading(None, None, None, "", 0.0, False)

    # White OSD glyphs have high luminance (>200) AND low saturation (<=58)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white_mask = ((hsv[:, :, 2] >= 200) & (hsv[:, :, 1] <= 58)).astype(np.uint8) * 255

    # Three post-colon numeric windows in the standard 1920-wide camera OSD counter band:
    #   parkingNum: [248..312], usedParkingNum: [652..720], remainParkingNum: [1130..1218]
    num_windows = [(248, 312), (652, 720), (1130, 1218)]
    parsed_nums: list[int | None] = []
    confs: list[float] = []

    for wx0, wx1 in num_windows:
        if wx0 >= crop.shape[1]:
            parsed_nums.append(None)
            continue
        sub = white_mask[:, wx0:min(crop.shape[1], wx1)]
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        glyphs: list[tuple[int, np.ndarray]] = []
        for lbl_idx in range(1, num_labels):
            gx, gy, gw, gh, garea = stats[lbl_idx]
            # Digits sit near top of crop (gy <= 10) with full cap-height (25 <= gh <= 42), excluding colons/lowercase
            if gy <= 10 and 25 <= gh <= 42 and 6 <= gw <= 28 and garea >= 60:
                patch = (labels[gy:gy + gh, gx:gx + gw] == lbl_idx).astype(np.uint8) * 255
                norm_p = cv2.resize(patch, (20, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
                glyphs.append((gx, norm_p))

        if not glyphs:
            parsed_nums.append(None)
            continue

        glyphs.sort(key=lambda item: item[0])
        digits_str = ""
        for _, gpatch in glyphs[:2]:
            best_d, best_sc = 0, -1.0
            g0 = gpatch - gpatch.mean()
            gn = float(np.linalg.norm(g0)) + 1e-6
            for d_key, tmpl in tmpls.items():
                t0 = tmpl.astype(np.float32) - float(tmpl.mean())
                sc = float(np.dot(g0.ravel(), t0.ravel()) / (gn * (float(np.linalg.norm(t0)) + 1e-6)))
                if sc > best_sc:
                    best_sc = sc
                    best_d = int(d_key)
            digits_str += str(best_d)
            confs.append(max(0.0, best_sc))

        parsed_nums.append(int(digits_str) if digits_str.isdigit() else None)

    p_tot, p_used, p_rem = (parsed_nums + [None, None, None])[:3]
    consistent = (
        p_tot is not None
        and p_used is not None
        and p_rem is not None
        and (p_used + p_rem == p_tot)
    )
    raw_txt = f"parkingNum:{p_tot} usedParkingNum:{p_used} remainParkingNum:{p_rem}"
    mean_conf = round(float(np.mean(confs)), 3) if confs else 0.0
    return OSDReading(p_tot, p_used, p_rem, raw_txt, mean_conf, consistent)


# ---------------------------------------------------------------------------
# 4. Strict Camera & Session-Block Splitter (Never Random Frame Split)
# ---------------------------------------------------------------------------

def assign_dataset_split(
    dataset_camera: str,
    session_block: str,
    rehearsal_cameras: Sequence[str] = ("B2_CAMERA2", "B3_CAMERA2"),
) -> str:
    """
    Deterministic split by camera + time/session block (NEVER by random frame):
      - `rehearsal_smoke`: held-out session block on designated secondary cameras
      - `val_block`: held-out camera/time block for early stopping & calibration check
      - `train_seed`: primary seed frames
    """
    if dataset_camera in rehearsal_cameras and "with-vehicle" in session_block:
        return "rehearsal_smoke"
    if dataset_camera in ("B1_CAMERA3", "B4_CAMERA2") and "empty-parking" in session_block:
        return "val_block"
    return "train_seed"


def deterministic_manifest_hash(records: Sequence[dict[str, Any]]) -> str:
    payload = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]
