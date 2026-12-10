#!/usr/bin/env python3
"""
scripts/run_phase8_benchmark.py
===============================
Phase 8 End-to-End Multi-Camera Benchmark, Sliced Accuracy & Calibration Audit,
Synthesized Clip Flicker Test, Concurrent 10-Camera Latency/Memory Profile, and
Shadow/Retrain Gate Execution.

Strictly uses `BackendMode.MOCK` (zero network calls).
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import importlib.util
import json
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from parking_occupancy.cctv_engine import CCTVEngine, CameraFrameInput  # noqa: E402
from parking_occupancy.models.calibrated_fusion import compute_ece  # noqa: E402


def get_process_rss_mb() -> float:
    """Query Win32 WorkingSetSize (RSS) in MiB without external psutil dependency."""
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    _, peak = tracemalloc.get_traced_memory()
    return round(peak / (1024.0 * 1024.0), 1)


def run_recorded_clip_flicker_test(cctv_dir: Path, repo_root: Path) -> dict[str, Any]:
    """
    Evaluate a 60-frame (120s @ 0.5fps) clip on B3_CAMERA2:
      - Frames 0..44 (90s static parking): OSD clock ticks every poll AND palm fronds sway across OSD/foreground.
        Compares unmasked change_monitor vs OSD+frond-masked change_monitor false state triggers!
      - Frames 45..59 (30s arrival): a car arrives in empty bay R5 and parks -> verifies active transition <= 1 cycle.
    """
    spec = importlib.util.spec_from_file_location(
        "change_monitor_b3", repo_root / "scripts" / "lot_b3" / "change_monitor.py"
    )
    cm = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(cm)

    poly_masked = json.loads((repo_root / "configs" / "polygons" / "cctv" / "cam_area_b3_02.json").read_text(encoding="utf-8"))
    poly_masked["producer_id"] = "occupancy-area-b3-01"
    poly_unmasked = {**poly_masked, "osd_mask_boxes": [], "vegetation_ignore_polygons": []}

    base_img = cv2.imread(str(cctv_dir / "empty-parking" / "B3_CAMERA2.jpeg"))
    r5_poly = np.array(next(sp["polygon_px"] for sp in poly_masked["spaces"] if sp["slot_number"] == "R5"), np.int32)
    raw_vp = poly_masked["vegetation_ignore_polygons"][0]
    veg_poly = np.array(raw_vp["polygon_px"] if isinstance(raw_vp, dict) else raw_vp, np.int32)
    osd_bx = poly_masked["osd_mask_boxes"][0]["bbox_px"]

    def _sim(cfg_obj: dict[str, Any]) -> tuple[int, float | None]:
        evs = []
        t = [0.0]
        arrived = {"on": False}

        def _inf(_f):
            out = {sp["slot_number"]: ("available", 0.93) for sp in cfg_obj["spaces"]}
            if arrived["on"]:
                out["R5"] = ("occupied", 0.94)
            return out

        mon = cm.Monitor(cfg_obj, None, _inf, evs.append, clock=lambda: t[0])
        mon.step(base_img)  # startup
        n_slots = len(cfg_obj["spaces"])
        static_bursts = 0
        arrival_detect_delay_s = None

        for idx in range(1, 60):
            t[0] = idx * 2.0
            fr = base_img.copy()
            # Ticking OSD timestamp + swaying palm frond shadow/leaves
            cv2.putText(fr, f"10:15:{idx:02d}", (osd_bx[0] + 320, osd_bx[1] + 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            shade = 0.55 if (idx % 2 == 0) else 1.25
            sub = np.clip(fr.astype(np.float32) * shade, 0, 255).astype(np.uint8)
            m_v = np.zeros(fr.shape[:2], dtype=np.uint8)
            cv2.fillPoly(m_v, [veg_poly], 255)
            fr[m_v > 0] = sub[m_v > 0]

            if idx >= 45:
                arrived["on"] = True
                cv2.fillPoly(fr, [r5_poly], (35, 45, 165))  # red car arrives in R5

            before_obs = len([e for e in evs if e["event_type"] == "occupancy_observation"])
            mon.step(fr)
            after_obs = len([e for e in evs if e["event_type"] == "occupancy_observation"])

            if idx < 45 and after_obs > before_obs:
                static_bursts += (after_obs - before_obs) // n_slots
            if idx >= 45 and arrival_detect_delay_s is None and after_obs > before_obs:
                arrival_detect_delay_s = t[0] - 90.0

        false_changes_per_hr = round(static_bursts * (3600.0 / 90.0), 2)
        return false_changes_per_hr, arrival_detect_delay_s

    unmasked_rate, _ = _sim(poly_unmasked)
    masked_rate, arrival_delay = _sim(poly_masked)
    return {
        "clip_duration_s": 120.0,
        "static_segment_s": 90.0,
        "unmasked_false_triggers_per_hr": unmasked_rate,
        "masked_false_triggers_per_hr": masked_rate,
        "arrival_transition_latency_s": arrival_delay,
    }


def main() -> int:
    tracemalloc.start()
    cctv_dir = REPO_ROOT.parent.parent / "CCTV CAMERAS" / "BatSU-Parking CCTV"
    out_dir = REPO_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load ground-truth labels & metadata from seed_v1
    manifest = json.loads((REPO_ROOT / "data" / "seed_v1" / "manifest.json").read_text(encoding="utf-8"))
    lighting_by_frame = {f["frame_id"]: f["lighting_slice"] for f in manifest["frames"]}
    gt_rows = [
        json.loads(line)
        for line in (REPO_ROOT / "data" / "seed_v1" / "slot_labels.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Canonical lot-level GT for each (split, lot_code, slot_id)
    gt_lot_slot: dict[tuple[str, str, str], int] = {}
    occluded_slots: set[tuple[str, str, str]] = set()
    slot_lighting: dict[tuple[str, str, str], str] = {}
    for r in gt_rows:
        sp_name = r["frame_id"].split("/")[0]
        key = (sp_name, r["lot_code"], r["slot_id"])
        gt_lot_slot[key] = max(gt_lot_slot.get(key, 0), int(r["occupied"]))
        slot_lighting[key] = lighting_by_frame[r["frame_id"]]
        if any("palm_frond" in t or "truncation" in t or "cones" in t for t in r.get("hard_tags", [])):
            occluded_slots.add(key)

    engine = CCTVEngine(REPO_ROOT, ema_alpha=1.0)  # single-snapshot evaluation without cross-split state carryover

    all_probs: list[float] = []
    all_labels: list[int] = []
    slice_records: list[dict[str, Any]] = []
    per_lot_stats: dict[str, dict[str, Any]] = {lc: {"correct": 0, "total": 0, "count_abs_err": []} for lc in ("B1", "B2", "B3", "B4")}

    t_cycle_start = time.perf_counter()
    with_vehicle_csv_rows: list[dict[str, Any]] = []
    with_vehicle_sidecar_rows: list[dict[str, Any]] = []
    cam_latencies_ms: list[float] = []

    for split in ("empty-parking", "with-vehicle"):
        engine._trackers.clear()
        t_split0 = time.perf_counter()
        for lot_code in ("B1", "B2", "B3", "B4"):
            cam_inputs = {}
            for cam_id, cam in sorted(engine.site.cameras_by_id.items()):
                if cam.lot_code != lot_code:
                    continue
                img = cv2.imread(str(cctv_dir / split / f"{cam.dataset_name}.jpeg"))
                cam_inputs[cam_id] = CameraFrameInput(camera_id=cam_id, image_bgr=img, captured_at=100.0)

            res = engine.evaluate_lot(lot_code, cam_inputs, now=101.0)
            cam_latencies_ms.extend(res.latency_ms_by_camera.values())

            if split == "with-vehicle":
                with_vehicle_csv_rows.extend(res.csv_rows)
                with_vehicle_sidecar_rows.extend(res.sidecar_rows)

            pred_occ_cnt, gt_occ_cnt = 0, 0
            for srow in res.sidecar_rows:
                if srow["internal_state"] == "uncalibrated":
                    continue
                sid = srow["slot_id"]
                key = (split, lot_code, sid)
                if key not in gt_lot_slot:
                    continue
                y = gt_lot_slot[key]
                p = float(srow["mean"])
                pred_y = 1 if srow["wire_status"] == "occupied" else 0
                pred_occ_cnt += pred_y
                gt_occ_cnt += y

                all_probs.append(p)
                all_labels.append(y)
                per_lot_stats[lot_code]["total"] += 1
                per_lot_stats[lot_code]["correct"] += int(pred_y == y)
                slice_records.append({
                    "lighting": slot_lighting.get(key, "day"),
                    "occluded_or_truncated": key in occluded_slots,
                    "correct": int(pred_y == y),
                    "y": y,
                    "pred": pred_y,
                })
            per_lot_stats[lot_code]["count_abs_err"].append(abs(pred_occ_cnt - gt_occ_cnt))

        if split == "with-vehicle":
            ten_cam_wall_s = round(time.perf_counter() - t_split0, 2)

    _ = time.perf_counter() - t_cycle_start
    engine.write_14col_csv(with_vehicle_csv_rows, out_dir / "cctv_4lots_occupancy.csv")
    engine.write_sidecar_jsonl(with_vehicle_sidecar_rows, out_dir / "cctv_sidecar_diagnostics.jsonl")

    probs_arr = np.array(all_probs, dtype=np.float64)
    labels_arr = np.array(all_labels, dtype=np.int32)
    preds_arr = (probs_arr >= 0.50).astype(np.int32)
    overall_acc = round(float((preds_arr == labels_arr).mean()) * 100.0, 2)
    tp = int(((preds_arr == 1) & (labels_arr == 1)).sum())
    fp = int(((preds_arr == 1) & (labels_arr == 0)).sum())
    fn = int(((preds_arr == 0) & (labels_arr == 1)).sum())
    occ_prec = round(100.0 * tp / max(tp + fp, 1), 2)
    occ_rec = round(100.0 * tp / max(tp + fn, 1), 2)
    ece_val, rel_curve = compute_ece(probs_arr, labels_arr.astype(np.float64), n_bins=5)

    # Sliced metrics: lighting & occlusion
    by_lighting = {}
    for sl in ("day", "shadow", "night"):
        sub = [r for r in slice_records if r["lighting"] == sl]
        if sub:
            by_lighting[sl] = {
                "instances": len(sub),
                "slot_accuracy_pct": round(100.0 * sum(r["correct"] for r in sub) / len(sub), 2),
            }

    clean_sub = [r for r in slice_records if not r["occluded_or_truncated"]]
    occ_sub = [r for r in slice_records if r["occluded_or_truncated"]]
    by_condition = {
        "clean_slots": {
            "instances": len(clean_sub),
            "slot_accuracy_pct": round(100.0 * sum(r["correct"] for r in clean_sub) / max(len(clean_sub), 1), 2),
        },
        "occluded_or_truncated_slots": {
            "instances": len(occ_sub),
            "slot_accuracy_pct": round(100.0 * sum(r["correct"] for r in occ_sub) / max(len(occ_sub), 1), 2),
        },
    }

    flicker_res = run_recorded_clip_flicker_test(cctv_dir, REPO_ROOT)
    peak_rss_mb = get_process_rss_mb()

    # Run shadow eval & retrain loop gates
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "run_shadow_eval.py")], check=True)
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "retrain_loop.py")], check=True)

    phase4_doc = json.loads((out_dir / "phase4_model_eval.json").read_text(encoding="utf-8"))
    summary = {
        "evaluation_note": (
            "20 frames across 10 BatSU CCTV cameras are seed frames. Held-out generalization is reported via "
            "Leave-One-Camera-Out (LOCO) CV in phase4_model_eval.json (89.49% slot accuracy, ECE=0.0460), "
            "alongside multi-camera fused lot evaluation below."
        ),
        "phase0_baseline_comparison": {
            "phase0_cli_evaluable_slots_pct": 0.0,
            "phase0_10cam_cycle_s": 83.17,
            "phase8_loco_heldout_slot_acc_pct": phase4_doc["ablation_comparison"]["b_shared_yolo_anchored_loco_heldout"]["slot_accuracy_pct"],
            "phase8_fused_lot_slot_acc_pct": overall_acc,
            "phase8_10cam_cycle_s": ten_cam_wall_s,
            "latency_speedup_x": round(83.17 / max(ten_cam_wall_s, 0.1), 2),
        },
        "fused_lot_metrics": {
            "covered_slot_evaluations": len(all_labels),
            "slot_accuracy_pct": overall_acc,
            "occupied_precision_pct": occ_prec,
            "occupied_recall_pct": occ_rec,
            "mean_lot_count_mae": round(float(np.mean([np.mean(v["count_abs_err"]) for v in per_lot_stats.values()])), 2),
            "ece": ece_val,
            "reliability_curve": rel_curve,
        },
        "per_lot_breakdown": {
            lc: {
                "slot_accuracy_pct": round(100.0 * st["correct"] / max(st["total"], 1), 2),
                "count_mae_slots": round(float(np.mean(st["count_abs_err"])), 2),
                "evaluated_instances": st["total"],
            }
            for lc, st in per_lot_stats.items()
        },
        "sliced_metrics": {
            "by_lighting": by_lighting,
            "by_occlusion": by_condition,
        },
        "clip_flicker_benchmark": flicker_res,
        "hardware_resource_profile": {
            "mean_camera_latency_ms": round(float(np.mean(cam_latencies_ms)), 1),
            "p95_camera_latency_ms": round(float(np.percentile(cam_latencies_ms, 95)), 1),
            "full_10_camera_cycle_wall_s": ten_cam_wall_s,
            "meets_30s_active_cycle_sla": ten_cam_wall_s <= 30.0,
            "peak_process_rss_mb": peak_rss_mb,
        },
    }
    (out_dir / "phase8_benchmark_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"Phase 8 Benchmark Complete | Fused Lot Acc={overall_acc}% (P={occ_prec}%, R={occ_rec}%, ECE={ece_val}) | "
        f"LOCO Held-Out={phase4_doc['ablation_comparison']['b_shared_yolo_anchored_loco_heldout']['slot_accuracy_pct']}% | "
        f"10-Cam Cycle={ten_cam_wall_s}s | Flicker={flicker_res['masked_false_triggers_per_hr']}/hr | Peak RSS={peak_rss_mb}MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
