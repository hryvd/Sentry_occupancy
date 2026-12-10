"""
health_monitors.py — Phase 6 Operational Camera Health Monitors.

Monitors each CCTV camera for:
  1. Camera Shift / Knock (`camera_shifted`): phase-correlation translation `(dx, dy)` and
     static-background (non-bay curb/building) NCC drop vs calibrated empty reference.
  2. Lens Obstruction / Heavy Frond Block (`lens_obstructed`): fraction of valid visual mask
     tiles with near-zero Laplacian texture or dark occlusion.
  3. IR / Night Mode Switch (`ir_or_night_mode`, `lighting_slice`): detects monochrome IR or
     dark night RGB without IR (`mean_luma < 42` or `mean_sat < 12`).
  4. Confidence Drift (`confidence_drift`): rolling status-certainty average across slots
     dropping below `min_rolling_certainty` (default `0.68`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraHealthReport:
    camera_id: str
    lot_code: str
    healthy: bool
    camera_shifted: bool
    shift_dx_px: float
    shift_dy_px: float
    static_bg_ncc: float
    lens_obstructed: bool
    obstructed_tile_ratio: float
    ir_or_night_mode: bool
    lighting_slice: str
    mean_luma: float
    mean_saturation: float
    confidence_drift: bool
    rolling_mean_certainty: float
    alerts: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "lot_code": self.lot_code,
            "healthy": self.healthy,
            "camera_shifted": self.camera_shifted,
            "shift_dx_px": self.shift_dx_px,
            "shift_dy_px": self.shift_dy_px,
            "static_bg_ncc": self.static_bg_ncc,
            "lens_obstructed": self.lens_obstructed,
            "obstructed_tile_ratio": self.obstructed_tile_ratio,
            "ir_or_night_mode": self.ir_or_night_mode,
            "lighting_slice": self.lighting_slice,
            "mean_luma": self.mean_luma,
            "mean_saturation": self.mean_saturation,
            "confidence_drift": self.confidence_drift,
            "rolling_mean_certainty": self.rolling_mean_certainty,
            "alerts": list(self.alerts),
        }


class CameraHealthMonitor:
    """Stateful per-camera health monitor with static-anchor shift detection & drift window."""

    def __init__(
        self,
        *,
        shift_px_threshold: float = 9.0,
        min_static_ncc: float = 0.15,
        max_obstructed_tile_ratio: float = 0.48,
        min_rolling_certainty: float = 0.68,
        drift_window_size: int = 50,
    ) -> None:
        self.shift_px_threshold = float(shift_px_threshold)
        self.min_static_ncc = float(min_static_ncc)
        self.max_obstructed_tile_ratio = float(max_obstructed_tile_ratio)
        self.min_rolling_certainty = float(min_rolling_certainty)
        self.drift_window_size = int(drift_window_size)

        self._ref_static_gray: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._certainty_windows: dict[str, deque[float]] = {}

    @staticmethod
    def _build_static_bg_mask(poly_config: Mapping[str, Any], w: int, h: int) -> np.ndarray:
        """Mask of static curbs/walls/aisles: inside valid_mask, excluding OSD, bays, and waving fronds."""
        mask = np.zeros((h, w), dtype=np.uint8)
        vpoly = poly_config.get("valid_mask_polygon", [])
        if vpoly:
            cv2.fillPoly(mask, [np.array(vpoly, dtype=np.int32)], 255)
        else:
            mask[:, :] = 255

        for obx in poly_config.get("osd_mask_boxes", []):
            x0, y0, x1, y1 = [int(round(float(v))) for v in obx["bbox_px"]]
            mask[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = 0

        for sp in poly_config.get("spaces", []):
            pts = np.array(sp["polygon_px"], dtype=np.int32)
            cv2.fillPoly(mask, [pts], 0)

        for vp in poly_config.get("vegetation_ignore_polygons", []):
            vpts = vp.get("polygon_px", []) if isinstance(vp, dict) else vp
            if len(vpts) >= 3:
                cv2.fillPoly(mask, [np.array(vpts, dtype=np.int32)], 0)

        return mask

    def register_reference_frame(
        self,
        camera_id: str,
        ref_bgr: np.ndarray,
        poly_config: Mapping[str, Any],
    ) -> None:
        """Store downsampled static-structure reference image & mask for shift detection."""
        h, w = ref_bgr.shape[:2]
        bg_mask = self._build_static_bg_mask(poly_config, w, h)
        small_gray = cv2.resize(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), (320, 200), interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(bg_mask, (320, 200), interpolation=cv2.INTER_NEAREST) > 0
        self._ref_static_gray[camera_id] = (small_gray.astype(np.float32), small_mask)

    def evaluate(
        self,
        camera_id: str,
        lot_code: str,
        live_bgr: np.ndarray,
        poly_config: Mapping[str, Any],
        slot_certainties: Sequence[float] = (),
    ) -> CameraHealthReport:
        h, w = live_bgr.shape[:2]
        hsv = cv2.cvtColor(live_bgr, cv2.COLOR_BGR2HSV)
        v_mask = np.zeros((h, w), dtype=np.uint8)
        if poly_config.get("valid_mask_polygon"):
            cv2.fillPoly(v_mask, [np.array(poly_config["valid_mask_polygon"], dtype=np.int32)], 255)
        else:
            v_mask[:, :] = 255
        for obx in poly_config.get("osd_mask_boxes", []):
            x0, y0, x1, y1 = [int(round(float(v))) for v in obx["bbox_px"]]
            v_mask[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = 0

        valid_bool = v_mask > 0
        mean_luma = float(hsv[:, :, 2][valid_bool].mean()) if np.any(valid_bool) else 0.0
        mean_sat = float(hsv[:, :, 1][valid_bool].mean()) if np.any(valid_bool) else 0.0
        ir_or_night = (mean_luma < 42.0) or (mean_sat < 12.0)
        lighting_slice = "night" if ir_or_night else ("dusk" if mean_luma < 72.0 else "day")

        # 1. Camera shift check against static background reference
        dx_px, dy_px, bg_ncc = 0.0, 0.0, 1.0
        shifted = False
        if camera_id in self._ref_static_gray:
            ref_g, ref_m = self._ref_static_gray[camera_id]
            live_g = cv2.resize(cv2.cvtColor(live_bgr, cv2.COLOR_BGR2GRAY), (320, 200), interpolation=cv2.INTER_AREA).astype(np.float32)

            # High-pass edge image for illumination-invariant phase correlation
            ref_hp = cv2.Sobel(ref_g, cv2.CV_32F, 1, 1, ksize=3) * ref_m.astype(np.float32)
            live_hp = cv2.Sobel(live_g, cv2.CV_32F, 1, 1, ksize=3) * ref_m.astype(np.float32)
            (shift_x, shift_y), _ = cv2.phaseCorrelate(ref_hp, live_hp)
            scale_x = w / 320.0
            scale_y = h / 200.0
            dx_px = round(float(shift_x * scale_x), 2)
            dy_px = round(float(shift_y * scale_y), 2)

            a = live_g[ref_m]
            b = ref_g[ref_m]
            if a.size >= 20:
                a0, b0 = a - a.mean(), b - b.mean()
                denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
                bg_ncc = round(float(np.dot(a0, b0) / max(denom, 1e-6)), 4) if denom > 10.0 else 1.0

            # In extreme dark night frames, static_bg_ncc naturally drops due to darkness; rely on shift vector
            shift_mag = float(np.hypot(dx_px, dy_px))
            shifted = (shift_mag > self.shift_px_threshold) or (not ir_or_night and bg_ncc < self.min_static_ncc)

        # 2. Lens obstruction / blur / heavy cover check over 32x32 tiles inside valid mask
        gray_small = cv2.resize(cv2.cvtColor(live_bgr, cv2.COLOR_BGR2GRAY), (320, 192), interpolation=cv2.INTER_AREA)
        mask_small = cv2.resize(v_mask, (320, 192), interpolation=cv2.INTER_NEAREST)
        valid_tiles, obstructed_tiles = 0, 0
        for ty in range(0, 192, 32):
            for tx in range(0, 320, 32):
                m_tile = mask_small[ty:ty + 32, tx:tx + 32]
                if float(np.mean(m_tile > 0)) < 0.70:
                    continue
                valid_tiles += 1
                g_tile = gray_small[ty:ty + 32, tx:tx + 32]
                lap_var = float(cv2.Laplacian(g_tile, cv2.CV_32F).var())
                # Uniformly smeared/covered lens tile (excluding normal night sky/asphalt unless nearly whole lens is flat)
                if lap_var < (3.5 if ir_or_night else 8.0) and float(g_tile.std()) < (4.0 if ir_or_night else 6.5):
                    obstructed_tiles += 1

        obs_ratio = round(obstructed_tiles / max(valid_tiles, 1), 4)
        obstructed = obs_ratio >= self.max_obstructed_tile_ratio

        # 3. Rolling confidence drift check
        win = self._certainty_windows.setdefault(camera_id, deque(maxlen=self.drift_window_size))
        for c in slot_certainties:
            if c is not None:
                win.append(float(c))
        rolling_cert = round(float(np.mean(win)), 4) if win else 1.0
        drift = (len(win) >= 8) and (rolling_cert < self.min_rolling_certainty)

        alerts: list[str] = []
        if shifted:
            alerts.append(f"camera_shifted(dx={dx_px:.1f}px,dy={dy_px:.1f}px,ncc={bg_ncc:.2f})")
        if obstructed:
            alerts.append(f"lens_obstructed(tile_ratio={obs_ratio:.2f})")
        if ir_or_night:
            alerts.append(f"low_light_or_ir(luma={mean_luma:.1f},sat={mean_sat:.1f})")
        if drift:
            alerts.append(f"confidence_drift(rolling_certainty={rolling_cert:.3f})")

        healthy = not (shifted or obstructed or drift)
        return CameraHealthReport(
            camera_id=camera_id,
            lot_code=lot_code,
            healthy=healthy,
            camera_shifted=shifted,
            shift_dx_px=dx_px,
            shift_dy_px=dy_px,
            static_bg_ncc=bg_ncc,
            lens_obstructed=obstructed,
            obstructed_tile_ratio=obs_ratio,
            ir_or_night_mode=ir_or_night,
            lighting_slice=lighting_slice,
            mean_luma=round(mean_luma, 2),
            mean_saturation=round(mean_sat, 2),
            confidence_drift=drift,
            rolling_mean_certainty=rolling_cert,
            alerts=tuple(alerts),
        )
