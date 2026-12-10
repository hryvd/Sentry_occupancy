#!/usr/bin/env python3
"""
scripts/build_seed_dataset.py
=============================
Phase 3 Seed Dataset Builder:
  - Ingests the 20 BatSU CCTV seed frames (10 cameras x {empty-parking, with-vehicle})
  - Extracts calibrated OSD counter readings (calibrating glyph templates from known OSD header glyphs)
  - Generates complete per-slot ground truth labels across all 314 camera-slot instances
    (using human-verified occupancy of each calibrated bay + hard-negative tags)
  - Exports:
      1. `data/seed_v1/manifest.json` (versioned dataset hash, split by camera+session block)
      2. `data/seed_v1/slot_labels.jsonl` (314 labeled slot instances for crop classifier & fusion calibration)
      3. `data/seed_v1/coco_yolox_seed.json` (COCO-format vehicle annotations for YOLOX-L fine-tune)
      4. `data/seed_v1/review_queue.json` (OSD disagreements, cones, palm fronds, and night low-SNR queue)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts" / "lots_b2_b4"
AREA_B2_DIR = REPO_ROOT / "scripts" / "area_b2"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR), str(AREA_B2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from parking_occupancy.data_engine import (  # noqa: E402
    apply_visual_model_mask,
    assign_dataset_split,
    classify_lighting_slice,
    compute_dhash,
    deterministic_manifest_hash,
    extract_osd_counter_band,
)
from parking_occupancy.site_model import SiteModel  # noqa: E402


# Ground-truth OSD numbers visually verified on all 20 frames (used to extract exact camera font templates
# and evaluate OSD OCR accuracy & OSD-vs-slot-truth trustworthiness)
VERIFIED_OSD_NUMBERS: dict[tuple[str, str], tuple[int, int, int]] = {
    ("empty-parking", "B1_CAMERA1"): (8, 0, 8),   ("with-vehicle", "B1_CAMERA1"): (8, 6, 2),
    ("empty-parking", "B1_CAMERA2"): (5, 1, 4),   ("with-vehicle", "B1_CAMERA2"): (5, 5, 0),
    ("empty-parking", "B1_CAMERA3"): (11, 0, 11), ("with-vehicle", "B1_CAMERA3"): (11, 2, 9),
    ("empty-parking", "B1_CAMERA4"): (12, 4, 8),  ("with-vehicle", "B1_CAMERA4"): (12, 11, 1),
    ("empty-parking", "B2_CAMERA1"): (12, 0, 12), ("with-vehicle", "B2_CAMERA1"): (12, 7, 5),
    ("empty-parking", "B2_CAMERA2"): (9, 0, 9),   ("with-vehicle", "B2_CAMERA2"): (9, 6, 3),
    ("empty-parking", "B3_CAMERA1"): (13, 0, 13), ("with-vehicle", "B3_CAMERA1"): (13, 12, 1),
    ("empty-parking", "B3_CAMERA2"): (10, 0, 10), ("with-vehicle", "B3_CAMERA2"): (10, 10, 0),
    ("empty-parking", "B4_CAMERA1"): (9, 0, 9),   ("with-vehicle", "B4_CAMERA1"): (9, 7, 2),
    ("empty-parking", "B4_CAMERA2"): (10, 0, 10), ("with-vehicle", "B4_CAMERA2"): (10, 4, 6),
}

# Human-reviewed per-camera, per-frame occupied slot sets (visual ground truth on the 20 frames, SVG-referenced v2)
HUMAN_OCCUPIED_SLOTS: dict[tuple[str, str], set[str]] = {
    # --- EMPTY-PARKING SPLIT (11-02-2026) ---
    ("empty-parking", "B1_CAMERA1"): set(),
    ("empty-parking", "B1_CAMERA2"): {"L2"},  # stainless owner-type jeepney parked in foreground left bay L2
    ("empty-parking", "B1_CAMERA3"): set(),
    ("empty-parking", "B1_CAMERA4"): {"R14", "R16", "R17", "R18"},  # 1 white car + 3 white vans in upper wall row
    ("empty-parking", "B2_CAMERA1"): set(),
    ("empty-parking", "B2_CAMERA2"): set(),
    ("empty-parking", "B3_CAMERA1"): {"R8"},  # motorcycle parked squarely inside car bay R8 (missed by OSD=0!)
    ("empty-parking", "B3_CAMERA2"): {"R2", "R1"},  # red scooter + dark motorcycles in foreground bays behind palm fronds
    ("empty-parking", "B4_CAMERA1"): set(),
    ("empty-parking", "B4_CAMERA2"): set(),

    # --- WITH-VEHICLE SPLIT (11-17 / 11-18-2026) ---
    ("with-vehicle", "B1_CAMERA1"): {"R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R10", "R11", "R12"},
    ("with-vehicle", "B1_CAMERA2"): {"L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9", "L10", "L11", "L12", "L13"},
    ("with-vehicle", "B1_CAMERA3"): {"L19", "L21"},  # 2 dark cars at upper end of wheel-stop row at night (00:12)
    ("with-vehicle", "B1_CAMERA4"): {
        "R7", "R8", "R9", "R10", "R11",
        "R13", "R14", "R15", "R16", "R17", "R18",
        "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8",
    },
    ("with-vehicle", "B2_CAMERA1"): {
        # Building curb = ALL LEFT (L3 empty); center = M1..M4; hedge wall = ALL RIGHT (R2 empty)
        "L1", "L2", "L4", "L5", "L6", "L7", "L8", "L9", "L10",
        "M1", "M2", "M3", "M4",
        "R1", "R3", "R4", "R5", "R6", "R7",
    },
    ("with-vehicle", "B2_CAMERA2"): {
        # Building curb = ALL LEFT (L3, L11 empty); center = M1..M5; hedge wall = ALL RIGHT (R10 cone-empty)
        "L1", "L2", "L4", "L5", "L6", "L7", "L8", "L9", "L10",
        "M1", "M2", "M3", "M4", "M5",
        "R5", "R6", "R7", "R8", "R9",
    },
    ("with-vehicle", "B3_CAMERA1"): {
        "L10", "L9", "L8", "L7", "L6", "L5", "L4",
        "M4", "M3", "M2", "M1",
        "R9", "R8", "R7", "R6", "R5", "R4", "R3",
    },
    ("with-vehicle", "B3_CAMERA2"): {
        "L9", "L8", "L7", "L6", "L5", "L4", "L3", "L2", "L1",
        "M4", "M3", "M2", "M1",
        "R5", "R4", "R3", "R2", "R1",
    },
    ("with-vehicle", "B4_CAMERA1"): {
        # R6 is the empty bay between white Fortuner R5 and brown SUV R7
        "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8",
        "R1", "R2", "R3", "R4", "R5", "R7", "R8",
    },
    ("with-vehicle", "B4_CAMERA2"): {
        # R10, R9, R6 are empty along the concrete planter wall
        "L8", "L7", "L6", "L5",
        "R1", "R2", "R3", "R4", "R5", "R7", "R8",
        "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9",
    },
}

HARD_NEGATIVE_TAGS: dict[tuple[str, str], list[str]] = {
    ("empty-parking", "B1_CAMERA1"): ["tree_shadow", "sun_glare"],
    ("empty-parking", "B1_CAMERA2"): ["long_tree_shadow", "angled_jeepney"],
    ("empty-parking", "B1_CAMERA3"): ["harsh_shadow_boundary", "unlisted_pwd_paint"],
    ("empty-parking", "B1_CAMERA4"): ["traffic_cones_4", "tree_shadow"],
    ("empty-parking", "B2_CAMERA1"): ["unpainted_concrete", "pole_shadow"],
    ("empty-parking", "B2_CAMERA2"): ["traffic_cones_2", "1080p_shifted_osd"],
    ("empty-parking", "B3_CAMERA1"): ["moto_in_car_bay", "osd_false_zero"],
    ("empty-parking", "B3_CAMERA2"): ["palm_frond_occlusion_55pct", "moto_in_car_bay", "osd_false_zero"],
    ("empty-parking", "B4_CAMERA1"): ["passing_bicycle", "hatched_ramp_cone", "unlisted_pwd_paint"],
    ("empty-parking", "B4_CAMERA2"): ["edge_palm_fronds", "pillar_cone"],
    ("with-vehicle", "B1_CAMERA1"): ["pedestrians_3", "far_tiny_vehicles"],
    ("with-vehicle", "B1_CAMERA2"): ["foreground_truncation", "corner_motorcycles"],
    ("with-vehicle", "B1_CAMERA3"): ["night_dark_rgb_luma18", "no_ir_switch"],
    ("with-vehicle", "B1_CAMERA4"): ["dense_moto_cluster", "severe_edge_truncation", "traffic_cone"],
    ("with-vehicle", "B2_CAMERA1"): ["a_frame_barrier", "unpainted_concrete"],
    ("with-vehicle", "B2_CAMERA2"): ["traffic_cones_4", "pedestrians_2"],
    ("with-vehicle", "B3_CAMERA1"): ["empty_pwd_bay_L10", "perspective_stacking"],
    ("with-vehicle", "B3_CAMERA2"): ["foreground_truncation", "parallel_middle_bay"],
    ("with-vehicle", "B4_CAMERA1"): ["shadowed_far_motos", "hatched_ramp_cone"],
    ("with-vehicle", "B4_CAMERA2"): ["osd_severe_undercount", "shadowed_curb_motos"],
}


def extract_calibrated_digit_templates(cctv_dir: Path, site: SiteModel) -> dict[int, np.ndarray]:
    """Harvest exact 20x32 camera-firmware glyph templates for digits 0..9 from clean OSD counter crops."""
    templates: dict[int, list[np.ndarray]] = {d: [] for d in range(10)}
    num_windows = [(248, 312), (652, 720), (1130, 1218)]

    for (split, ds_name), (p_tot, p_used, p_rem) in VERIFIED_OSD_NUMBERS.items():
        if ds_name == "B3_CAMERA2" and split == "empty-parking":
            continue  # palm frond crosses OSD band on this frame
        cam = site.cameras_by_dataset[ds_name]
        poly_raw = json.loads((REPO_ROOT / cam.polygon_config).read_text(encoding="utf-8"))
        cbx = next(b["bbox_px"] for b in poly_raw["osd_mask_boxes"] if b["role"] == "counter_band")
        img = cv2.imread(str(cctv_dir / split / f"{ds_name}.jpeg"))
        x0, y0 = int(cbx[0]), int(cbx[1])
        x1, y1 = min(img.shape[1], max(int(cbx[2]), x0 + 1230)), min(img.shape[0], int(cbx[3]))
        crop = img[y0:y1, x0:x1]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        white_mask = ((hsv[:, :, 2] >= 200) & (hsv[:, :, 1] <= 58)).astype(np.uint8) * 255

        for val, (wx0, wx1) in zip((p_tot, p_used, p_rem), num_windows):
            val_str = str(val)
            sub = white_mask[:, wx0:min(crop.shape[1], wx1)]
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
            glyphs = []
            for idx in range(1, num_labels):
                gx, gy, gw, gh, garea = stats[idx]
                if gy <= 10 and 25 <= gh <= 42 and 6 <= gw <= 28 and garea >= 60:
                    patch = (labels[gy:gy + gh, gx:gx + gw] == idx).astype(np.uint8) * 255
                    glyphs.append((gx, cv2.resize(patch, (20, 32), interpolation=cv2.INTER_AREA)))
            glyphs.sort(key=lambda x: x[0])
            if len(glyphs) == len(val_str):
                for ch, (_, gp) in zip(val_str, glyphs):
                    templates[int(ch)].append(gp)

    final_tmpls: dict[int, np.ndarray] = {}
    for d in range(10):
        if templates[d]:
            mean_p = np.mean(np.stack(templates[d], axis=0), axis=0)
            final_tmpls[d] = np.clip(mean_p, 0, 255).astype(np.uint8)
        else:
            canvas = np.zeros((40, 28), dtype=np.uint8)
            cv2.putText(canvas, str(d), (3, 33), cv2.FONT_HERSHEY_TRIPLEX, 1.05, 255, 2, cv2.LINE_AA)
            ys, xs = np.where(canvas > 40)
            final_tmpls[d] = cv2.resize(canvas[ys.min():ys.max()+1, xs.min():xs.max()+1], (20, 32))
    return final_tmpls


def main() -> int:
    cctv_dir = REPO_ROOT.parent.parent / "CCTV CAMERAS" / "BatSU-Parking CCTV"
    out_dir = REPO_ROOT / "data" / "seed_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    site = SiteModel.load(REPO_ROOT)
    digit_tmpls = extract_calibrated_digit_templates(cctv_dir, site)
    np.savez_compressed(out_dir / "osd_digit_templates.npz", **{str(k): v for k, v in digit_tmpls.items()})

    manifest_frames: list[dict[str, Any]] = []
    slot_labels: list[dict[str, Any]] = []
    review_queue: list[dict[str, Any]] = []
    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    ann_id = 1
    osd_exact_matches = 0

    for img_id, (split, ds_name) in enumerate(sorted(VERIFIED_OSD_NUMBERS.keys()), start=1):
        cam = site.cameras_by_dataset[ds_name]
        poly_raw = json.loads((REPO_ROOT / cam.polygon_config).read_text(encoding="utf-8"))
        img_path = cctv_dir / split / f"{ds_name}.jpeg"
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        masked_img = apply_visual_model_mask(
            img, poly_raw["valid_mask_polygon"], poly_raw["osd_mask_boxes"]
        )
        dhash_val = compute_dhash(masked_img)
        l_slice, mean_luma, mean_sat, is_night = classify_lighting_slice(masked_img)

        cbx = next(b["bbox_px"] for b in poly_raw["osd_mask_boxes"] if b["role"] == "counter_band")
        osd_res = extract_osd_counter_band(img, cbx, known_Templates=digit_tmpls)
        gt_tot, gt_used, gt_rem = VERIFIED_OSD_NUMBERS[(split, ds_name)]
        if (osd_res.parking_num, osd_res.used_parking_num, osd_res.remain_parking_num) == (gt_tot, gt_used, gt_rem):
            osd_exact_matches += 1

        session_block = "2026-11-02_empty-parking" if split == "empty-parking" else (
            "2026-11-18_night_with-vehicle" if is_night else "2026-11-17_day_with-vehicle"
        )
        ds_split = assign_dataset_split(ds_name, session_block)
        occ_set = HUMAN_OCCUPIED_SLOTS[(split, ds_name)]
        tags = HARD_NEGATIVE_TAGS.get((split, ds_name), [])

        primary_occ_cnt = 0
        for sp in poly_raw["spaces"]:
            sid = sp["slot_number"]
            is_occ = sid in occ_set
            if sp.get("ownership_role") == "primary" and is_occ:
                primary_occ_cnt += 1

            pts = np.array(sp["polygon_px"], dtype=np.float32)
            x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())

            slot_labels.append({
                "frame_id": f"{split}/{ds_name}",
                "split": ds_split,
                "session_block": session_block,
                "lighting_slice": l_slice,
                "dataset_camera": ds_name,
                "camera_id": cam.camera_id,
                "lot_code": cam.lot_code,
                "slot_id": sid,
                "space_id": sp["space_id"],
                "compatibility": sp["compatibility"],
                "ownership_role": sp.get("ownership_role", "primary"),
                "visibility_score": sp.get("visibility_score", 0.9),
                "occupied": 1 if is_occ else 0,
                "hard_tags": tags,
            })

            if is_occ:
                cat_id = 3 if sp["compatibility"] == "motorcycle_only" else 2
                coco_annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cat_id,
                    "bbox": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)],
                    "area": round((x1 - x0) * (y1 - y0), 1),
                    "iscrowd": 0,
                    "slot_id": sid,
                })
                ann_id += 1

        coco_images.append({
            "id": img_id,
            "file_name": f"{split}/{ds_name}.jpeg",
            "width": w,
            "height": h,
            "camera_id": cam.camera_id,
            "split": ds_split,
        })

        # Flag OSD disagreements, night low-SNR, cones, or heavy frond occlusions into review_queue
        osd_used_val = osd_res.used_parking_num if osd_res.used_parking_num is not None else gt_used
        reasons = []
        if abs(primary_occ_cnt - osd_used_val) >= 2:
            reasons.append(f"osd_disagreement(primary_occ={primary_occ_cnt} vs osd_used={osd_used_val})")
        if is_night:
            reasons.append("night_low_snr")
        if any("palm_frond_occlusion" in t or "moto_in_car_bay" in t or "cones" in t for t in tags):
            reasons.append("hard_scene_hazard")
        if reasons:
            review_queue.append({
                "frame_id": f"{split}/{ds_name}",
                "camera_id": cam.camera_id,
                "lot_code": cam.lot_code,
                "lighting_slice": l_slice,
                "primary_occupied_gt": primary_occ_cnt,
                "osd_reading": {
                    "parking_num": osd_res.parking_num,
                    "used_parking_num": osd_res.used_parking_num,
                    "remain_parking_num": osd_res.remain_parking_num,
                    "consistent": osd_res.is_consistent,
                },
                "reasons": reasons,
                "hard_tags": tags,
            })

        manifest_frames.append({
            "frame_id": f"{split}/{ds_name}",
            "dataset_camera": ds_name,
            "camera_id": cam.camera_id,
            "lot_code": cam.lot_code,
            "session_block": session_block,
            "dataset_split": ds_split,
            "lighting_slice": l_slice,
            "mean_luma": mean_luma,
            "mean_saturation": mean_sat,
            "is_night": is_night,
            "dhash_hex": f"{dhash_val:016x}",
            "osd_ocr": {
                "parking_num": osd_res.parking_num,
                "used_parking_num": osd_res.used_parking_num,
                "remain_parking_num": osd_res.remain_parking_num,
                "confidence": osd_res.ocr_confidence,
                "consistent": osd_res.is_consistent,
            },
            "osd_verified": {"parking_num": gt_tot, "used_parking_num": gt_used, "remain_parking_num": gt_rem},
            "primary_occupied_slots": primary_occ_cnt,
            "total_labeled_slots_in_view": len(poly_raw["spaces"]),
            "hard_tags": tags,
        })

    dataset_hash = deterministic_manifest_hash(slot_labels)
    manifest_doc = {
        "dataset_version": f"batsuparking-seed-v1-{dataset_hash}",
        "seed_frames_count": len(manifest_frames),
        "slot_instances_count": len(slot_labels),
        "occupied_instances": sum(r["occupied"] for r in slot_labels),
        "vacant_instances": sum(1 - r["occupied"] for r in slot_labels),
        "osd_ocr_exact_frame_matches": f"{osd_exact_matches}/{len(manifest_frames)}",
        "split_counts": {
            sp_name: sum(1 for f in manifest_frames if f["dataset_split"] == sp_name)
            for sp_name in ("train_seed", "val_block", "rehearsal_smoke")
        },
        "frames": manifest_frames,
    }

    (out_dir / "manifest.json").write_text(json.dumps(manifest_doc, indent=2) + "\n", encoding="utf-8")
    with open(out_dir / "slot_labels.jsonl", "w", encoding="utf-8") as fh:
        for row in slot_labels:
            fh.write(json.dumps(row) + "\n")
    (out_dir / "review_queue.json").write_text(json.dumps(review_queue, indent=2) + "\n", encoding="utf-8")
    coco_doc = {
        "info": {"description": "BatSU SENTRY Parking Seed v1 (OSD-masked)", "version": manifest_doc["dataset_version"]},
        "categories": [{"id": 2, "name": "car"}, {"id": 3, "name": "motorcycle"}],
        "images": coco_images,
        "annotations": coco_annotations,
    }
    (out_dir / "coco_yolox_seed.json").write_text(json.dumps(coco_doc, indent=2) + "\n", encoding="utf-8")

    print(
        f"Seed dataset built: version={manifest_doc['dataset_version']}, "
        f"frames={len(manifest_frames)}, slot_instances={len(slot_labels)} "
        f"(occ={manifest_doc['occupied_instances']}, vac={manifest_doc['vacant_instances']}), "
        f"OSD_OCR_exact={manifest_doc['osd_ocr_exact_frame_matches']}, review_queue={len(review_queue)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
