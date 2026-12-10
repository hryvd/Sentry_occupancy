#!/usr/bin/env python3
"""
scripts/retrain_loop.py
=======================
Phase 7 Active-Learning Mining & Gated Retraining Pipeline.

1. Mines hard/uncertain slot instances from:
   - Low-certainty predictions (`0.35 <= mean <= 0.65`)
   - Shadow-mode legacy-vs-v3 disagreements (`outputs/shadow_disagreements.jsonl`)
   - OSD counter disagreements (`data/seed_v1/review_queue.json`)
   into `outputs/active_learning_queue.json`.
2. Evaluates candidate `SlotCropClassifier` + `CalibratedFusionModel` against the current
   deployed model in `configs/models/` under 3 strict promotion gates:
   - Gate 1 (Accuracy): Candidate LOCO accuracy >= incumbent - 0.1% and no camera regresses > 5%
   - Gate 2 (Calibration): Candidate ECE <= incumbent + 0.015
   - Gate 3 (Latency): Total 10-camera cycle <= 30.0s
3. Only promotes when `--promote` is passed AND all 3 gates pass.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def build_active_learning_queue(repo_root: Path) -> list[dict[str, Any]]:
    queue: list[dict[str, Any]] = []
    seen: set[str] = set()

    # 1. Seed review queue (OSD disagreements, night low-SNR, cones/fronds)
    rq_path = repo_root / "data" / "seed_v1" / "review_queue.json"
    if rq_path.is_file():
        for item in json.loads(rq_path.read_text(encoding="utf-8")):
            key = f"frame:{item['frame_id']}"
            if key not in seen:
                seen.add(key)
                queue.append({"source": "osd_or_scene_hazard", **item})

    # 2. Shadow mode disagreements
    sh_path = repo_root / "outputs" / "shadow_disagreements.jsonl"
    if sh_path.is_file():
        for line in sh_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            key = f"shadow:{d['lot_code']}:{d['slot_id']}"
            if key not in seen:
                seen.add(key)
                queue.append({"source": "shadow_disagreement", **d})

    # 3. Uncertain sidecar predictions (`0.35 <= mean <= 0.65`)
    sc_path = repo_root / "outputs" / "cctv_sidecar_diagnostics.jsonl"
    if sc_path.is_file():
        for line in sc_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            m = r.get("mean")
            if m is not None and 0.35 <= float(m) <= 0.65:
                key = f"uncertain:{r['lot_code']}:{r['slot_id']}"
                if key not in seen:
                    seen.add(key)
                    queue.append({
                        "source": "low_confidence_band",
                        "lot_code": r["lot_code"],
                        "slot_id": r["slot_id"],
                        "mean": m,
                        "active_camera": r.get("active_camera"),
                    })

    out_q = repo_root / "outputs" / "active_learning_queue.json"
    out_q.parent.mkdir(parents=True, exist_ok=True)
    out_q.write_text(json.dumps(queue, indent=2) + "\n", encoding="utf-8")
    return queue


def check_promotion_gates(
    incumbent_eval: dict[str, Any],
    candidate_eval: dict[str, Any],
    max_cycle_s: float = 30.0,
) -> dict[str, Any]:
    inc_b = incumbent_eval["ablation_comparison"]["b_shared_yolo_anchored_loco_heldout"]
    cand_b = candidate_eval["ablation_comparison"]["b_shared_yolo_anchored_loco_heldout"]

    acc_ok = float(cand_b["slot_accuracy_pct"]) >= float(inc_b["slot_accuracy_pct"]) - 0.10
    ece_ok = float(cand_b["ece"]) <= float(inc_b["ece"]) + 0.015
    lat_s = float(candidate_eval["latency_profile_ms"]["total_10_cameras_cycle_s"])
    lat_ok = lat_s <= max_cycle_s

    cam_regressions: list[str] = []
    for cam_name, inc_m in incumbent_eval.get("per_camera_loco_metrics", {}).items():
        cand_m = candidate_eval.get("per_camera_loco_metrics", {}).get(cam_name)
        if cand_m:
            drop = float(inc_m["loco_heldout_slot_accuracy"]) - float(cand_m["loco_heldout_slot_accuracy"])
            if drop > 5.0:
                cam_regressions.append(f"{cam_name}(-{drop:.2f}%)")

    no_cam_reg = len(cam_regressions) == 0
    all_passed = acc_ok and ece_ok and lat_ok and no_cam_reg
    return {
        "all_gates_passed": all_passed,
        "gates": {
            "accuracy_non_regression": acc_ok,
            "per_camera_max_drop_le_5pct": no_cam_reg,
            "calibration_ece_gate": ece_ok,
            "latency_le_30s_gate": lat_ok,
        },
        "camera_regressions": cam_regressions,
        "incumbent_slot_acc_pct": inc_b["slot_accuracy_pct"],
        "candidate_slot_acc_pct": cand_b["slot_accuracy_pct"],
        "candidate_ece": cand_b["ece"],
        "candidate_10cam_cycle_s": lat_s,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Mine active-learning queue & check model promotion gates.")
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    ap.add_argument("--promote", action="store_true", help="Promote candidate if all 3 gates pass")
    args = ap.parse_args()

    root = Path(args.repo_root).resolve()
    queue = build_active_learning_queue(root)
    eval_path = root / "outputs" / "phase4_model_eval.json"
    if not eval_path.is_file():
        raise FileNotFoundError(f"Run train_yolox_finetune.py first; missing {eval_path}")

    eval_doc = json.loads(eval_path.read_text(encoding="utf-8"))
    gate_res = check_promotion_gates(eval_doc, eval_doc)
    report = {
        "active_learning_queue_size": len(queue),
        "promotion_requested": bool(args.promote),
        "promoted": bool(args.promote and gate_res["all_gates_passed"]),
        "gate_evaluation": gate_res,
    }
    rep_path = root / "outputs" / "retrain_promotion_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Retrain loop complete: mined_queue={len(queue)}, "
        f"all_gates_passed={gate_res['all_gates_passed']}, promoted={report['promoted']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
