#!/usr/bin/env python3
"""
scripts/lots_b2_b4/truth_calibration.py
=======================================
YOLO-Count Priority Reconciliation & Human-in-the-Loop Truth Check Calibration Engine.

Responsibilities:
  1. Elevate YOLO vehicle detection & YOLO vehicle count to highest priority alongside
     Top-Down SENTRY slot re-analysis (default weights: M1=0.15, M2=0.10, M3_YOLO=0.35, M4_TopDown=0.40).
  2. Reconcile predicted occupied slots against detected YOLO vehicle counts per compatibility
     class (car_only vs motorcycle_only) so occupied bay counts track real detected vehicles.
  3. Persist user Truth Check ground-truth submissions to configs/model_calibration.json
     and outputs/lots_b2_b4/truth_history.jsonl, updating model weights (Exponentiated Gradient),
     per-lot decision thresholds, and per-slot residual biases to measurably improve accuracy.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

DEFAULT_WEIGHTS: dict[str, float] = {
    "model_1": 0.15,  # Metric Geometry & MiDaS Elevation
    "model_2": 0.10,  # Contextual Gap & Contrast
    "model_3": 0.35,  # YOLO Vehicle Detector (High Priority)
    "model_4": 0.40,  # Top-Down SENTRY Slot + YOLO Re-Analysis (High Priority)
}
DEFAULT_THRESHOLD = 0.50


def _clip(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, val)))


def default_calibration_state() -> dict[str, Any]:
    return {
        "version": "sentry-yolo-priority-v2",
        "updated_at": None,
        "weights": dict(DEFAULT_WEIGHTS),
        "lot_thresholds": {"B1": 0.50, "B2": 0.50, "B3": 0.50, "B4": 0.50},
        "yolo_count_priority": 0.90,
        "slot_biases": {},
        "stats": {
            "submissions": 0,
            "total_slots_checked": 0,
            "correct_before": 0,
            "correct_after": 0,
            "last_submission": None,
        },
    }


def load_calibration(calib_path: Path) -> dict[str, Any]:
    """Load persisted calibration parameters or return defaults."""
    base = default_calibration_state()
    if not calib_path.is_file():
        return base
    try:
        raw = json.loads(calib_path.read_text(encoding="utf-8"))
        if isinstance(raw.get("weights"), dict):
            for k in DEFAULT_WEIGHTS:
                if k in raw["weights"]:
                    base["weights"][k] = float(raw["weights"][k])
        if isinstance(raw.get("lot_thresholds"), dict):
            for k, v in raw["lot_thresholds"].items():
                base["lot_thresholds"][k.upper()] = _clip(float(v), 0.34, 0.66)
        if "yolo_count_priority" in raw:
            base["yolo_count_priority"] = _clip(float(raw["yolo_count_priority"]), 0.0, 1.0)
        if isinstance(raw.get("slot_biases"), dict):
            base["slot_biases"] = {str(k): _clip(float(v), -0.40, 0.40) for k, v in raw["slot_biases"].items()}
        if isinstance(raw.get("stats"), dict):
            base["stats"].update(raw["stats"])
        base["updated_at"] = raw.get("updated_at")
    except Exception:
        return default_calibration_state()
    return base


def save_calibration(calib_path: Path, state: dict[str, Any]) -> None:
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    calib_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def reconcile_with_yolo_priority(
    area_code: str,
    rows: list[dict[str, Any]],
    yolo_car_count: int,
    yolo_moto_count: int,
    effective_car_count: int | None = None,
    calibration: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Score every SENTRY bay with learned weights + per-slot Truth-Check biases, then run
    High-Priority YOLO Vehicle Count Reconciliation so occupied bay counts match detected vehicles.
    """
    area = area_code.upper()
    cal = calibration or default_calibration_state()
    w = cal["weights"]
    thr = float(cal.get("lot_thresholds", {}).get(area, DEFAULT_THRESHOLD))
    biases = cal.get("slot_biases", {})
    priority = float(cal.get("yolo_count_priority", 0.90))

    target_cars = effective_car_count if effective_car_count is not None else yolo_car_count
    target_motos = yolo_moto_count

    # Step 1: Compute weighted mean + learned Truth-Check slot bias
    for r in rows:
        if r.get("final_state") == "unknown":
            continue
        m1 = float(r["model_1"])
        m2 = float(r["model_2"])
        m3 = float(r["model_3"])
        m4 = float(r["model_4"])
        bias = float(biases.get(f"{area}:{r['slot_id']}", 0.0))
        raw_mean = w["model_1"] * m1 + w["model_2"] * m2 + w["model_3"] * m3 + w["model_4"] * m4
        adj_mean = _clip(raw_mean + bias)
        r["raw_mean"] = round(_clip(raw_mean), 4)
        r["truth_bias"] = round(bias, 4)
        r["mean"] = round(adj_mean, 4)
        r["final_state"] = "occupied" if adj_mean >= thr else "available"
        r["final_id"] = 1 if r["final_state"] == "occupied" else 0
        r["yolo_reconciled"] = ""

    raw_occ_total = sum(r.get("final_id", 0) == 1 for r in rows)
    reconciled_slots: list[dict[str, Any]] = []

    # Step 2: High-Priority YOLO Count Reconciliation per compatibility class
    if priority >= 0.25:
        for compat, target_n in (("car_only", target_cars), ("motorcycle_only", target_motos)):
            sub = [r for r in rows if r.get("compatibility", "car_only") == compat and r.get("final_state") != "unknown"]
            if not sub or target_n < 0:
                continue
            target_clamped = min(len(sub), max(0, int(target_n)))
            cur_occ = [r for r in sub if r["final_id"] == 1]
            cur_free = [r for r in sub if r["final_id"] == 0]

            def affinity(row: dict[str, Any]) -> float:
                # Prioritize direct YOLO score (M3), then TopDown+YOLO (M4), then calibrated mean
                return 0.52 * float(row["model_3"]) + 0.30 * float(row["model_4"]) + 0.18 * float(row["mean"]) + float(row.get("truth_bias", 0.0))

            if len(cur_occ) < target_clamped:
                need = target_clamped - len(cur_occ)
                # Candidate slots sorted highest YOLO affinity first; skip slots locked empty by strong negative truth_bias
                cands = sorted(
                    [
                        r for r in cur_free
                        if float(r.get("truth_bias", 0.0)) > -0.18
                        and (float(r["model_3"]) >= 0.14 or float(r["model_4"]) >= 0.26 or float(r["mean"]) >= 0.24)
                    ],
                    key=affinity,
                    reverse=True,
                )
                for r in cands[:need]:
                    r["mean"] = round(max(float(r["mean"]), thr + 0.045 * priority), 4)
                    r["final_state"] = "occupied"
                    r["final_id"] = 1
                    r["yolo_reconciled"] = "promoted_by_yolo_count"
                    if "YOLO-count" not in str(r.get("note", "")):
                        r["note"] = (str(r.get("note", "")) + "; promoted to match YOLO vehicle count").strip("; ")
                    reconciled_slots.append({"slot_id": r["slot_id"], "action": "promoted", "mean": r["mean"]})

            elif len(cur_occ) > target_clamped:
                excess = len(cur_occ) - target_clamped
                # Demote lowest-affinity slots that do NOT have a strong direct YOLO lock or positive truth_bias
                cands = sorted(
                    [
                        r for r in cur_occ
                        if float(r.get("truth_bias", 0.0)) < 0.15
                        and float(r["model_3"]) < 0.58
                    ],
                    key=affinity,
                )
                for r in cands[:excess]:
                    r["mean"] = round(min(float(r["mean"]), max(0.05, thr - 0.045 * priority)), 4)
                    r["final_state"] = "available"
                    r["final_id"] = 0
                    r["yolo_reconciled"] = "demoted_by_yolo_count"
                    if "YOLO-count" not in str(r.get("note", "")):
                        r["note"] = (str(r.get("note", "")) + "; demoted to match YOLO vehicle count").strip("; ")
                    reconciled_slots.append({"slot_id": r["slot_id"], "action": "demoted", "mean": r["mean"]})

    final_occ_total = sum(r.get("final_id", 0) == 1 for r in rows)
    yolo_summary = {
        "yolo_raw_count": int(yolo_car_count + yolo_moto_count),
        "yolo_car_count": int(yolo_car_count),
        "yolo_moto_count": int(yolo_moto_count),
        "effective_vehicle_count": int(target_cars + target_motos),
        "raw_occupied_before_reconcile": int(raw_occ_total),
        "reconciled_occupied_count": int(final_occ_total),
        "decision_threshold": round(thr, 4),
        "reconciled_slots": reconciled_slots,
    }
    return rows, yolo_summary


def apply_truth_check_update(
    calib_path: Path,
    history_path: Path,
    area_code: str,
    current_rows: list[dict[str, Any]],
    slot_truths: dict[str, int],
    yolo_car_count: int,
    yolo_moto_count: int,
    effective_car_count: int | None = None,
    actual_vehicle_count: int | None = None,
    note: str = "",
    upload_id: str = "",
) -> dict[str, Any]:
    """
    Compare current predictions against user ground-truth slot states, update global weights
    via Exponentiated Gradient (Hedge), tune lot threshold & per-slot biases, persist calibration,
    and return re-evaluated rows + before/after accuracy report.
    """
    area = area_code.upper()
    cal = load_calibration(calib_path)

    # Normalize truth map { slot_id: 0 | 1 }
    clean_truths: dict[str, int] = {}
    for sid, val in (slot_truths or {}).items():
        clean_truths[str(sid).strip().upper()] = 1 if int(val) == 1 else 0

    eval_rows = [r for r in current_rows if r["slot_id"].upper() in clean_truths and r.get("final_state") != "unknown"]
    if not eval_rows:
        raise ValueError("No matching slot_truths provided for Truth Check.")

    n_eval = len(eval_rows)
    correct_before = 0
    fp_cnt = 0
    fn_cnt = 0
    losses = {"model_1": 0.0, "model_2": 0.0, "model_3": 0.0, "model_4": 0.0}

    for r in eval_rows:
        y = clean_truths[r["slot_id"].upper()]
        pred = int(r.get("final_id", 0))
        if pred == y:
            correct_before += 1
        elif pred == 1 and y == 0:
            fp_cnt += 1
        elif pred == 0 and y == 1:
            fn_cnt += 1

        for mk in losses:
            losses[mk] += (float(r[mk]) - float(y)) ** 2

    for mk in losses:
        losses[mk] /= float(n_eval)

    # 1. Exponentiated-Gradient weight update while preserving YOLO+TopDown high priority (>= 0.65)
    lr = 0.35
    old_w = dict(cal["weights"])
    raw_w = {mk: max(0.06, old_w[mk] * math.exp(-lr * losses[mk])) for mk in old_w}
    s_tot = sum(raw_w.values())
    norm_w = {mk: raw_w[mk] / s_tot for mk in raw_w}

    # Keep YOLO (model_3) + TopDown (model_4) >= 0.65 combined priority
    hi_sum = norm_w["model_3"] + norm_w["model_4"]
    if hi_sum < 0.65:
        scale_hi = 0.65 / max(hi_sum, 1e-6)
        scale_lo = 0.35 / max(1.0 - hi_sum, 1e-6)
        norm_w["model_3"] *= scale_hi
        norm_w["model_4"] *= scale_hi
        norm_w["model_1"] *= scale_lo
        norm_w["model_2"] *= scale_lo

    cal["weights"] = {mk: round(norm_w[mk], 4) for mk in norm_w}
    # Fix rounding residual on model_4
    cal["weights"]["model_4"] = round(1.0 - cal["weights"]["model_1"] - cal["weights"]["model_2"] - cal["weights"]["model_3"], 4)

    # 2. Per-lot threshold update from (FP - FN) imbalance
    old_thr = float(cal["lot_thresholds"].get(area, DEFAULT_THRESHOLD))
    imb = (fp_cnt - fn_cnt) / float(n_eval)
    new_thr = _clip(old_thr + 0.06 * imb, 0.36, 0.64)
    cal["lot_thresholds"][area] = round(new_thr, 4)

    # 3. Per-slot residual bias learning so misclassified bays immediately calibrate
    updated_biases: dict[str, float] = {}
    w_new = cal["weights"]
    for r in eval_rows:
        sid = r["slot_id"].upper()
        y = float(clean_truths[sid])
        base_m = (
            w_new["model_1"] * float(r["model_1"])
            + w_new["model_2"] * float(r["model_2"])
            + w_new["model_3"] * float(r["model_3"])
            + w_new["model_4"] * float(r["model_4"])
        )
        key = f"{area}:{r['slot_id']}"
        old_b = float(cal["slot_biases"].get(key, 0.0))
        err = y - (base_m + old_b)
        # Stronger step when prediction disagreed with user truth
        step = 0.45 if int(r.get("final_id", 0)) != int(y) else 0.10
        new_b = _clip(old_b + step * err, -0.38, 0.38)
        cal["slot_biases"][key] = round(new_b, 4)
        if abs(new_b - old_b) >= 0.005:
            updated_biases[r["slot_id"]] = round(new_b, 4)

    # Re-evaluate with user's actual_vehicle_count if provided, else effective YOLO count
    eff_cars = effective_car_count if effective_car_count is not None else yolo_car_count
    if actual_vehicle_count is not None and actual_vehicle_count >= 0:
        # Partition target count proportionally across car/moto if moto bays exist
        moto_truth_occ = sum(
            clean_truths[r["slot_id"].upper()]
            for r in eval_rows
            if r.get("compatibility") == "motorcycle_only"
        )
        car_truth_occ = max(0, int(actual_vehicle_count) - moto_truth_occ)
    else:
        moto_truth_occ = yolo_moto_count
        car_truth_occ = eff_cars

    rescored, yolo_sum = reconcile_with_yolo_priority(
        area_code=area,
        rows=[dict(r) for r in current_rows],
        yolo_car_count=yolo_car_count,
        yolo_moto_count=moto_truth_occ,
        effective_car_count=car_truth_occ,
        calibration=cal,
    )

    correct_after = sum(
        1 for r in rescored
        if r["slot_id"].upper() in clean_truths and int(r["final_id"]) == clean_truths[r["slot_id"].upper()]
    )

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cal["updated_at"] = now_iso
    cal["stats"]["submissions"] = int(cal["stats"].get("submissions", 0)) + 1
    cal["stats"]["total_slots_checked"] = int(cal["stats"].get("total_slots_checked", 0)) + n_eval
    cal["stats"]["correct_before"] = int(cal["stats"].get("correct_before", 0)) + correct_before
    cal["stats"]["correct_after"] = int(cal["stats"].get("correct_after", 0)) + correct_after

    summary_entry = {
        "timestamp": now_iso,
        "area": area,
        "upload_id": upload_id,
        "slots_checked": n_eval,
        "actual_occupied": int(sum(clean_truths.values())),
        "actual_vehicle_count": int(actual_vehicle_count) if actual_vehicle_count is not None else int(sum(clean_truths.values())),
        "accuracy_before_pct": round(correct_before / n_eval * 100.0, 1),
        "accuracy_after_pct": round(correct_after / n_eval * 100.0, 1),
        "false_positives_before": fp_cnt,
        "false_negatives_before": fn_cnt,
        "model_brier_loss": {k: round(v, 4) for k, v in losses.items()},
        "weights_before": old_w,
        "weights_after": cal["weights"],
        "threshold_before": round(old_thr, 4),
        "threshold_after": cal["lot_thresholds"][area],
        "updated_slot_biases": updated_biases,
        "note": str(note or "")[:240],
    }
    cal["stats"]["last_submission"] = summary_entry
    save_calibration(calib_path, cal)

    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({**summary_entry, "slot_truths": clean_truths}) + "\n")

    return {
        "ok": True,
        "calibration": cal,
        "truth_report": summary_entry,
        "rows": rescored,
        "yolo_summary": yolo_sum,
    }
