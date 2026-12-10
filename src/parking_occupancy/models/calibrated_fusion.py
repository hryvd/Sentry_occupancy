"""
calibrated_fusion.py — YOLO-Anchored Logistic Stacking + Platt Calibration (`mean = P(occupied)`).

Replaces hand-set weights and unbounded YOLO count-flip biases with:
  1. Fitted non-negative YOLO-anchored logistic stacking weights over `(model_1..model_4)`
  2. Platt probability calibration (`P(occ) = sigmoid(a * logit + b)`) fitted on out-of-fold predictions
  3. Bounded Truth-Check residual bias (`|bias| <= 0.15`), forbidden from flipping strong per-slot
     evidence (`p >= 0.82` or `p <= 0.12`), with explicit audit logging of every flip.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

MAX_TRUTH_BIAS_ABS = 0.15


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 5) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and reliability curve bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(probs), 1)
    curve: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            curve.append({"bin": f"[{lo:.1f},{hi:.1f}]", "count": 0, "mean_pred": None, "frac_pos": None})
            continue
        mp = float(probs[mask].mean())
        fp = float(labels[mask].mean())
        ece += (cnt / n) * abs(mp - fp)
        curve.append({
            "bin": f"[{lo:.1f},{hi:.1f}]",
            "count": cnt,
            "mean_pred": round(mp, 4),
            "frac_pos": round(fp, 4),
        })
    return round(float(ece), 4), curve


class CalibratedFusionModel:
    """YOLO-anchored 4-model stacker + Platt probability calibrator."""

    def __init__(
        self,
        weights: dict[str, float],
        intercept: float,
        platt_a: float = 1.0,
        platt_b: float = 0.0,
        threshold: float = 0.50,
        version: str = "sentry-4model-yolo-anchored-v3",
    ) -> None:
        self.weights = {k: float(v) for k, v in weights.items()}
        self.intercept = float(intercept)
        self.platt_a = float(platt_a)
        self.platt_b = float(platt_b)
        self.threshold = float(threshold)
        self.version = version

    @classmethod
    def fit_stacked_and_calibrated(
        cls,
        M_train: np.ndarray,
        y_train: np.ndarray,
        oof_raw_logits: np.ndarray | None = None,
        oof_labels: np.ndarray | None = None,
        *,
        version: str = "sentry-4model-yolo-anchored-v3",
    ) -> "CalibratedFusionModel":
        """
        Fit logistic stacker over M = [m1, m2, m3, m4] with positive constraints and YOLO anchor prior,
        then fit Platt scaling (a, b) on out-of-fold logits so `mean` is a calibrated probability.
        """
        n = max(len(y_train), 1)
        w = np.array([1.2, 2.8, 3.8, 2.2], dtype=np.float64)  # initialization with strong m3 YOLO anchor
        b = -4.2
        lr = 0.55
        l2 = 0.8

        for _ in range(800):
            p = _sigmoid(M_train @ w + b)
            err = p - y_train
            gw = (M_train.T @ err) / n + (l2 / n) * w
            gb = float(err.mean())
            w = np.maximum(0.45, w - lr * gw)  # non-negative monotone model contributions
            # Enforce YOLO-as-basis architectural priority: YOLO (`model_3`) remains the #1 highest-weighted anchor
            w[2] = max(w[2], 1.15 * max(w[0], w[1], w[3]))
            b -= lr * gb

        # Platt scaling on out-of-fold logits (prevents overconfident calibration on train set)
        logits_cal = oof_raw_logits if oof_raw_logits is not None else (M_train @ w + b)
        y_cal = oof_labels if oof_labels is not None else y_train
        # Target smoothing (Platt's N+ / N- Bayesian target regularization)
        n_pos = float((y_cal == 1).sum())
        n_neg = float((y_cal == 0).sum())
        t_pos = (n_pos + 1.0) / (n_pos + 2.0)
        t_neg = 1.0 / (n_neg + 2.0)
        targets = np.where(y_cal == 1, t_pos, t_neg)

        pa, pb = 1.0, 0.0
        for _ in range(500):
            pc = _sigmoid(pa * logits_cal + pb)
            diff = pc - targets
            pa = max(0.2, pa - 0.15 * float(np.mean(diff * logits_cal)))
            pb -= 0.15 * float(np.mean(diff))

        return cls(
            weights={
                "model_1": round(float(w[0]), 4),
                "model_2": round(float(w[1]), 4),
                "model_3": round(float(w[2]), 4),
                "model_4": round(float(w[3]), 4),
            },
            intercept=round(float(b), 4),
            platt_a=round(float(pa), 4),
            platt_b=round(float(pb), 4),
            threshold=0.50,
            version=version,
        )

    def raw_logit(self, m1: float, m2: float, m3: float, m4: float) -> float:
        return (
            self.weights["model_1"] * float(m1)
            + self.weights["model_2"] * float(m2)
            + self.weights["model_3"] * float(m3)
            + self.weights["model_4"] * float(m4)
            + self.intercept
        )

    def predict_slot(
        self,
        m1: float,
        m2: float,
        m3: float,
        m4: float,
        *,
        slot_bias: float = 0.0,
    ) -> dict[str, Any]:
        """
        Compute calibrated `mean = P(occupied)` and apply bounded Truth-Check bias.
        Never allows Truth-Check bias to flip high-certainty per-slot evidence (`>=0.82` or `<=0.12`).
        """
        z = self.raw_logit(m1, m2, m3, m4)
        base_prob = float(_sigmoid(self.platt_a * z + self.platt_b))
        base_state = "occupied" if base_prob >= self.threshold else "available"

        bounded_bias = float(np.clip(slot_bias, -MAX_TRUTH_BIAS_ABS, MAX_TRUTH_BIAS_ABS))
        # Guardrail: never override strong per-slot evidence
        if base_prob >= 0.82 or base_prob <= 0.12:
            adj_prob = base_prob
        else:
            adj_prob = float(np.clip(base_prob + bounded_bias, 0.001, 0.999))

        final_state = "occupied" if adj_prob >= self.threshold else "available"
        flipped = final_state != base_state
        return {
            "raw_prob": round(base_prob, 4),
            "mean": round(adj_prob, 4),
            "final_state": final_state,
            "final_id": 1 if final_state == "occupied" else 0,
            "applied_bias": round(bounded_bias if adj_prob != base_prob else 0.0, 4),
            "bias_flipped": flipped,
        }

    def normalized_linear_weights(self) -> dict[str, float]:
        """Normalized relative weights summing to 1.0 for interpretability & telemetry."""
        tot = sum(self.weights.values()) or 1.0
        return {k: round(v / tot, 4) for k, v in self.weights.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "weights_logit": self.weights,
            "weights_normalized_share": self.normalized_linear_weights(),
            "intercept": self.intercept,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
            "threshold": self.threshold,
            "max_truth_bias_abs": MAX_TRUTH_BIAS_ABS,
        }

    @classmethod
    def from_json(cls, path: Path) -> "CalibratedFusionModel":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            weights=raw["weights_logit"],
            intercept=raw["intercept"],
            platt_a=raw.get("platt_a", 1.0),
            platt_b=raw.get("platt_b", 0.0),
            threshold=raw.get("threshold", 0.50),
            version=raw.get("version", "sentry-4model-yolo-anchored-v3"),
        )
