"""
slot_classifier.py — YOLO-Conditioned Per-Slot Crop Classifier (`model_2`).

Acts as YOLO's specialist verifier for:
  - Severely edge-truncated foreground vehicles (e.g. B1_CAMERA4 L1)
  - Shadowed / clustered motorcycle bays (e.g. B4_CAMERA2 M1-M9, B1_CAMERA4 M1-M6)
  - Palm-frond partially occluded bays (e.g. B3_CAMERA2 foreground scooters)
  - Suppressing hard tree/building shadows on bare pavement via empty-reference NCC + chroma delta.

Enforces the >=200 reviewed-frames gate before enabling per-camera head overrides;
otherwise uses the shared L2-regularized logistic model (`seed=42`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

MIN_REVIEWED_FRAMES_FOR_PER_CAMERA_HEAD = 200


def warp_slot_crop(image_bgr: np.ndarray, polygon_px: Sequence[Sequence[float]], size: int = 48) -> np.ndarray:
    """Perspective-rectify a 4-vertex (or N-vertex min-box) slot polygon into a `size x size` BGR patch."""
    pts = np.array(polygon_px, dtype=np.float32)
    if len(pts) != 4:
        rect = cv2.minAreaRect(pts)
        pts = cv2.boxPoints(rect).astype(np.float32)
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(image_bgr, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))


def extract_slot_features(
    live_crop_bgr: np.ndarray,
    yolo_signal: dict[str, Any],
    compatibility: str,
    ref_empty_crop_bgr: np.ndarray | None = None,
) -> np.ndarray:
    """
    Build 12-feature vector conditioned on YOLO anchor signals + shadow-robust visual appearance:
      [0]  m3_yolo          (primary YOLO anchor score)
      [1]  m1_geom          (YOLO ground footprint overlap)
      [2]  m4_bev           (YOLO 1-to-1 BEV lock)
      [3]  yolo_nonzero     (indicator: YOLO detected a vehicle on this slot)
      [4]  is_moto_slot     (1.0 if motorcycle_only else 0.0)
      [5]  trunc_flag       (near-edge truncation indicator)
      [6]  ref_1_minus_ncc  (shadow-invariant structural change vs empty reference, or 0.5 if no ref)
      [7]  ref_chroma_delta (shadow-invariant LAB a/b color shift vs empty reference)
      [8]  ref_edge_delta   (Sobel gradient magnitude increase vs empty reference)
      [9]  crop_grad_norm   (intrinsic internal edge density of vehicle body/windshield/wheels)
      [10] crop_sat_std     (paint/trim color variance inside bay)
      [11] crop_int_cv      (local contrast std / mean, robust to global darkening)
    """
    m3 = float(yolo_signal.get("model_3", 0.0))
    m1 = float(yolo_signal.get("model_1", 0.0))
    m4 = float(yolo_signal.get("model_4", 0.0))
    yolo_nz = 1.0 if m3 >= 0.12 else 0.0
    is_moto = 1.0 if compatibility == "motorcycle_only" else 0.0
    trunc = 1.0 if yolo_signal.get("near_edge_truncated") else 0.0

    # Inner 80% core of slot crop (avoids painted white border lines dominating statistics)
    s = live_crop_bgr.shape[0]
    pad = max(3, int(0.10 * s))
    core = live_crop_bgr[pad : s - pad, pad : s - pad]
    gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)

    crop_grad_norm = float(np.clip(grad_mag.mean() / 65.0, 0.0, 1.5))
    hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV).astype(np.float32)
    crop_sat_std = float(np.clip(hsv[:, :, 1].std() / 55.0, 0.0, 1.5))
    crop_int_cv = float(np.clip(gray.std() / max(float(gray.mean()), 18.0), 0.0, 1.5))

    if ref_empty_crop_bgr is not None and ref_empty_crop_bgr.shape == live_crop_bgr.shape:
        ref_core = ref_empty_crop_bgr[pad : s - pad, pad : s - pad]
        ref_gray = cv2.cvtColor(ref_core, cv2.COLOR_BGR2GRAY).astype(np.float32)

        a0 = gray - gray.mean()
        b0 = ref_gray - ref_gray.mean()
        na = float(np.linalg.norm(a0))
        nb = float(np.linalg.norm(b0))
        if na < 3.0 and nb < 3.0:
            ncc_diff = 0.0
        elif na < 3.0 or nb < 3.0:
            ncc_diff = 0.65
        else:
            ncc_diff = float(np.clip(1.0 - np.dot(a0.ravel(), b0.ravel()) / (na * nb), 0.0, 1.5))

        lab_live = cv2.cvtColor(core, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_ref = cv2.cvtColor(ref_core, cv2.COLOR_BGR2LAB).astype(np.float32)
        # Only use a,b chrominance channels -> invariant to cast tree shadows!
        chroma_delta = float(np.clip(np.abs(lab_live[:, :, 1:] - lab_ref[:, :, 1:]).mean() / 18.0, 0.0, 1.5))

        rgx = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
        rgy = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
        rgrad = np.hypot(rgx, rgy)
        edge_delta = float(np.clip((grad_mag.mean() - rgrad.mean()) / 45.0, -0.5, 1.5))
    else:
        ncc_diff = 0.35 * crop_grad_norm
        chroma_delta = 0.35 * crop_sat_std
        edge_delta = 0.35 * (crop_grad_norm - 0.25)

    return np.array(
        [
            0.35 * m3,          # damped YOLO context prior so visual specialist features stay orthogonal in fusion
            0.25 * m1,
            0.25 * m4,
            yolo_nz * crop_grad_norm,
            is_moto * max(ncc_diff, crop_grad_norm),
            trunc * max(ncc_diff, crop_grad_norm),
            ncc_diff,
            chroma_delta,
            edge_delta,
            crop_grad_norm,
            crop_sat_std,
            crop_int_cv,
        ],
        dtype=np.float64,
    )


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class SlotCropClassifier:
    """Shared L2-regularized logistic per-slot classifier with gated per-camera head support."""

    FEATURE_NAMES = (
        "m3_yolo",
        "m1_geom",
        "m4_bev",
        "yolo_nonzero",
        "is_moto_slot",
        "trunc_flag",
        "ref_1_minus_ncc",
        "ref_chroma_delta",
        "ref_edge_delta",
        "crop_grad_norm",
        "crop_sat_std",
        "crop_int_cv",
    )

    def __init__(
        self,
        weights: Sequence[float],
        bias: float,
        *,
        version: str = "slot-crop-clf-v1",
        min_frames_per_camera_gate: int = MIN_REVIEWED_FRAMES_FOR_PER_CAMERA_HEAD,
        camera_heads: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.weights = np.array(weights, dtype=np.float64)
        self.bias = float(bias)
        self.version = version
        self.min_frames_gate = int(min_frames_per_camera_gate)
        self.camera_heads = dict(camera_heads or {})

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        *,
        l2_reg: float = 1.5,
        lr: float = 0.45,
        steps: int = 700,
        seed: int = 42,
        version: str = "slot-crop-clf-v1",
    ) -> "SlotCropClassifier":
        """Deterministic L2-regularized logistic regression fit (pinned seed)."""
        _ = np.random.default_rng(seed)
        n, d = X.shape
        w = np.zeros(d, dtype=np.float64)
        b = 0.0
        for _ in range(steps):
            p = _sigmoid(X @ w + b)
            err = p - y
            grad_w = (X.T @ err) / max(n, 1) + (l2_reg / max(n, 1)) * w
            grad_b = float(err.mean())
            w -= lr * grad_w
            b -= lr * grad_b
        return cls(weights=w.tolist(), bias=b, version=version)

    def predict_proba(self, features: np.ndarray, camera_id: str | None = None) -> float:
        w, b = self.weights, self.bias
        if camera_id and camera_id in self.camera_heads:
            head = self.camera_heads[camera_id]
            if int(head.get("reviewed_frames", 0)) >= self.min_frames_gate:
                w = np.array(head["weights"], dtype=np.float64)
                b = float(head["bias"])
        prob = float(_sigmoid(float(np.dot(features, w) + b)))
        return round(prob, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "feature_names": list(self.FEATURE_NAMES),
            "weights": [round(float(v), 6) for v in self.weights],
            "bias": round(self.bias, 6),
            "min_reviewed_frames_for_camera_head": self.min_frames_gate,
            "camera_heads": self.camera_heads,
        }

    @classmethod
    def from_json(cls, path: Path) -> "SlotCropClassifier":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            weights=raw["weights"],
            bias=raw["bias"],
            version=raw.get("version", "slot-crop-clf-v1"),
            min_frames_per_camera_gate=raw.get("min_reviewed_frames_for_camera_head", MIN_REVIEWED_FRAMES_FOR_PER_CAMERA_HEAD),
            camera_heads=raw.get("camera_heads", {}),
        )
