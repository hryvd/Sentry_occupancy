#!/usr/bin/env python3
"""
scripts/build_cctv_viewer.py
============================
Generates a standalone static HTML + image viewer (`outputs/cctv_viewer/index.html`)
for the new multi-camera YOLO-anchored CCTV analysis across BatSU Lots B1..B4.

Runs strictly locally in BackendMode.MOCK (no network POSTs) and applies SEC-02
privacy blurring to retained overlay images.

Usage:
    python scripts/build_cctv_viewer.py --split both --out outputs/cctv_viewer
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from parking_occupancy.cctv_engine import CCTVEngine, CameraFrameInput  # noqa: E402
from parking_occupancy.data_engine import blur_plates_and_faces  # noqa: E402
from parking_occupancy.models.yolo_anchor import detect_yolo_anchored  # noqa: E402
from parking_occupancy.svg_parser import LOT_TO_SVG_FILE, parse_sentry_svg  # noqa: E402

# BGR colors matching legend: green = available, red = occupied, grey = unknown, orange = blocked
STATUS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "available": (60, 195, 75),
    "occupied": (55, 65, 225),
    "unknown": (140, 145, 150),
    "blocked": (30, 155, 245),
}


def _find_svg_path(lot_code: str) -> Path | None:
    fname = LOT_TO_SVG_FILE.get(lot_code)
    if not fname:
        return None
    candidates = [
        REPO_ROOT / "ui" / "samples" / fname,
        REPO_ROOT / "ui" / "samples" / f"sentry_{lot_code.lower()}_slots.svg",
        REPO_ROOT.parent.parent / "CCTV CAMERAS" / "PARKING SLOTS" / fname,
    ]
    return next((p for p in candidates if p.is_file()), None)


def _render_camera_overlay(
    img_bgr: np.ndarray,
    poly_cfg: dict[str, Any],
    sidecar_by_slot: dict[str, dict[str, Any]],
    detections: list[Any],
    cam_id: str,
    ds_name: str,
    lot_code: str,
    osd_reading: dict[str, Any] | None,
    latency_ms: float,
    out_path: Path,
) -> None:
    vehicle_boxes = [d.bbox_xyxy for d in detections]
    canvas = blur_plates_and_faces(img_bgr, vehicle_boxes)
    overlay = canvas.copy()

    for sp in poly_cfg.get("spaces", []):
        sid = sp["slot_number"]
        pts = np.array(sp["polygon_px"], dtype=np.int32)
        srow = sidecar_by_slot.get(sid, {})
        internal_st = srow.get("internal_state", "")
        wire_st = srow.get("wire_status", "unknown")
        color_key = "blocked" if internal_st == "blocked" else wire_st
        color = STATUS_COLORS_BGR.get(color_key, STATUS_COLORS_BGR["unknown"])

        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(canvas, [pts], True, color, 2, cv2.LINE_AA)

    # Blend semi-transparent slot fills onto canvas
    cv2.addWeighted(overlay, 0.32, canvas, 0.68, 0.0, dst=canvas)

    # Re-stroke slot outlines cleanly, then draw thin YOLO boxes and slot labels
    for sp in poly_cfg.get("spaces", []):
        sid = sp["slot_number"]
        pts = np.array(sp["polygon_px"], dtype=np.int32)
        srow = sidecar_by_slot.get(sid, {})
        internal_st = srow.get("internal_state", "")
        wire_st = srow.get("wire_status", "unknown")
        color_key = "blocked" if internal_st == "blocked" else wire_st
        color = STATUS_COLORS_BGR.get(color_key, STATUS_COLORS_BGR["unknown"])

        cv2.polylines(canvas, [pts], True, color, 2, cv2.LINE_AA)
        cx = int(pts[:, 0].mean())
        cy = int(pts[:, 1].mean())
        mean_val = srow.get("mean")
        lbl = f"{sid}" if mean_val is None else f"{sid} {float(mean_val):.2f}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        tx = max(4, cx - tw // 2)
        ty = max(th + 4, cy + th // 2)
        cv2.rectangle(canvas, (tx - 3, ty - th - 3), (tx + tw + 3, ty + 3), (18, 20, 24), -1)
        cv2.putText(canvas, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    for det in detections:
        x0, y0, x1, y1 = [int(round(v)) for v in det.bbox_xyxy]
        box_col = (255, 215, 0) if det.kind == "motorcycle" else (255, 190, 60)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), box_col, 1, cv2.LINE_AA)
        tag = f"{det.kind[:4]} {det.score:.2f}"
        cv2.putText(canvas, tag, (x0 + 2, max(16, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, box_col, 1, cv2.LINE_AA)

    # Header bar
    h, w = canvas.shape[:2]
    cv2.rectangle(canvas, (0, 0), (w, 46), (16, 20, 28), -1)
    if osd_reading and osd_reading.get("parking_num") is not None:
        osd_txt = (
            f"OSD: {osd_reading.get('used_parking_num')}/{osd_reading.get('parking_num')} "
            f"(rem={osd_reading.get('remain_parking_num')})"
        )
    else:
        osd_txt = "OSD: n/a"
    header = (
        f"{ds_name} ({cam_id}) | Lot {lot_code} | {osd_txt} | "
        f"YOLO={len(detections)} | {latency_ms:.0f} ms"
    )
    cv2.putText(canvas, header, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 244, 248), 2, cv2.LINE_AA)

    # Downscale to width 1280
    if w > 1280:
        new_h = int(round(h * (1280.0 / w)))
        canvas = cv2.resize(canvas, (1280, new_h), interpolation=cv2.INTER_AREA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])


def _render_lot_map(
    lot_code: str,
    sidecar_by_slot: dict[str, dict[str, Any]],
    out_path: Path,
) -> bool:
    svg_path = _find_svg_path(lot_code)
    if svg_path is None:
        return False
    try:
        svg_slots = parse_sentry_svg(svg_path, lot_code=lot_code)
    except Exception:
        return False
    if not svg_slots:
        return False

    min_x = min(s.svg_bbox[0] for s in svg_slots)
    min_y = min(s.svg_bbox[1] for s in svg_slots)
    max_x = max(s.svg_bbox[2] for s in svg_slots)
    max_y = max(s.svg_bbox[3] for s in svg_slots)

    map_w, map_h = 760, 460
    pad_x, pad_top, pad_bot = 32, 54, 28
    span_x = max(1.0, max_x - min_x)
    span_y = max(1.0, max_y - min_y)
    scale = min((map_w - 2 * pad_x) / span_x, (map_h - pad_top - pad_bot) / span_y)
    off_x = (map_w - span_x * scale) * 0.5 - min_x * scale
    off_y = pad_top + ((map_h - pad_top - pad_bot) - span_y * scale) * 0.5 - min_y * scale

    img = np.full((map_h, map_w, 3), 24, dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (map_w, 38), (16, 20, 28), -1)
    cv2.putText(
        img,
        f"Lot {lot_code} Fused 2D Map ({len(svg_slots)} Canonical Bays)",
        (14, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (235, 240, 245),
        2,
        cv2.LINE_AA,
    )

    for s in svg_slots:
        x0 = int(round(s.svg_bbox[0] * scale + off_x))
        y0 = int(round(s.svg_bbox[1] * scale + off_y))
        x1 = int(round(s.svg_bbox[2] * scale + off_x))
        y1 = int(round(s.svg_bbox[3] * scale + off_y))
        srow = sidecar_by_slot.get(s.slot_id, {})
        internal_st = srow.get("internal_state", "")
        wire_st = srow.get("wire_status", "unknown")
        color_key = "blocked" if internal_st == "blocked" else wire_st
        color = STATUS_COLORS_BGR.get(color_key, STATUS_COLORS_BGR["unknown"])

        cv2.rectangle(img, (x0, y0), (x1, y1), color, -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (225, 230, 235), 1)

        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2
        font_sc = 0.34 if min(x1 - x0, y1 - y0) < 28 else 0.42
        (tw, th), _ = cv2.getTextSize(s.slot_id, cv2.FONT_HERSHEY_SIMPLEX, font_sc, 1)
        cv2.putText(
            img,
            s.slot_id,
            (cx - tw // 2, cy + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_sc,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    return True


def _build_html(data: dict[str, Any], bench: dict[str, Any] | None) -> str:
    headline_html = ""
    if bench:
        comp = bench.get("phase0_baseline_comparison", {})
        fused = bench.get("fused_lot_metrics", {})
        hw = bench.get("hardware_resource_profile", {})
        flicker = bench.get("clip_flicker_benchmark", {})
        cards = [
            ("Fused Slot Accuracy", f"{fused.get('slot_accuracy_pct', 'n/a')}%"),
            ("LOCO Held-Out Acc", f"{comp.get('phase8_loco_heldout_slot_acc_pct', 'n/a')}%"),
            ("Calibration ECE", f"{fused.get('ece', 'n/a')}"),
            ("10-Cam Cycle", f"{hw.get('full_10_camera_cycle_wall_s', comp.get('phase8_10cam_cycle_s', 'n/a'))} s"),
            ("Static Flicker", f"{flicker.get('masked_false_triggers_per_hr', 'n/a')} / hr"),
            ("Peak RSS Memory", f"{hw.get('peak_process_rss_mb', 'n/a')} MB"),
        ]
        headline_html = '<section class="metrics-bar">' + "".join(
            f'<div class="metric-card"><div class="metric-label">{html.escape(k)}</div>'
            f'<div class="metric-val">{html.escape(str(v))}</div></div>'
            for k, v in cards
        ) + "</section>"

    splits = list(data["splits"].keys())
    tabs_html = "".join(
        f'<button class="tab-btn{" active" if i == 0 else ""}" data-split="{html.escape(sp)}" '
        f'onclick="showSplit(\'{html.escape(sp)}\')">{html.escape(sp)}</button>'
        for i, sp in enumerate(splits)
    )

    sections_html = []
    for i, sp in enumerate(splits):
        lot_blocks = []
        for lot_code in ("B1", "B2", "B3", "B4"):
            lot_data = data["splits"][sp]["lots"].get(lot_code)
            if not lot_data:
                continue
            counts = lot_data["counts"]
            map_img = ""
            if lot_data.get("map_rel_path"):
                map_img = (
                    f'<div class="map-box"><img src="{html.escape(lot_data["map_rel_path"])}" '
                    f'alt="Lot {lot_code} 2D Map" loading="lazy"></div>'
                )
            cam_imgs = "".join(
                f'<figure class="cam-card">'
                f'<img src="{html.escape(c["overlay_rel_path"])}" alt="{html.escape(c["dataset_name"])}" loading="lazy">'
                f'<figcaption>{html.escape(c["dataset_name"])} ({html.escape(c["camera_id"])}) — '
                f'{c["latency_ms"]:.0f} ms, {c["detections_count"]} YOLO dets</figcaption>'
                f'</figure>'
                for c in lot_data["cameras"]
            )
            rows_html = []
            for r in lot_data["sidecar_rows"]:
                st = r.get("wire_status", "unknown")
                internal = r.get("internal_state", "")
                badge_cls = "blocked" if internal == "blocked" else st
                conf_s = "null" if r.get("wire_confidence") is None else f'{float(r["wire_confidence"]):.4f}'
                mean_s = "—" if r.get("mean") is None else f'{float(r["mean"]):.4f}'
                cam_s = r.get("active_camera") or "none"
                fo_s = "YES" if r.get("failover_used") else "no"
                rows_html.append(
                    f'<tr>'
                    f'<td><strong>{html.escape(str(r.get("slot_id", "")))}</strong></td>'
                    f'<td><span class="badge badge-{html.escape(badge_cls)}">{html.escape(st)}</span>'
                    f'{" <small>(blocked)</small>" if internal == "blocked" else ""}</td>'
                    f'<td>{conf_s}</td>'
                    f'<td>{mean_s}</td>'
                    f'<td>{html.escape(str(cam_s))}</td>'
                    f'<td>{fo_s}</td>'
                    f'</tr>'
                )

            lot_blocks.append(
                f'<div class="lot-panel">'
                f'<div class="lot-head">'
                f'<h2>Lot {lot_code}</h2>'
                f'<div class="lot-counts">'
                f'<span class="pill pill-occ">Occupied: {counts["occupied"]}</span>'
                f'<span class="pill pill-avail">Available: {counts["available"]}</span>'
                f'<span class="pill pill-unk">Unknown: {counts["unknown"]}</span>'
                f'<span class="pill pill-lat">Eval: {lot_data["total_latency_ms"]:.0f} ms</span>'
                f'</div></div>'
                f'<div class="visual-grid">{map_img}<div class="cam-grid">{cam_imgs}</div></div>'
                f'<details><summary>Slot Sidecar Table ({len(lot_data["sidecar_rows"])} slots)</summary>'
                f'<div class="table-wrap"><table><thead><tr>'
                f'<th>Slot</th><th>State</th><th>Confidence</th><th>Mean P(occ)</th><th>Active Camera</th><th>Failover</th>'
                f'</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div></details>'
                f'</div>'
            )

        sections_html.append(
            f'<div id="split-{html.escape(sp)}" class="split-panel{" active" if i == 0 else ""}">'
            f'{"".join(lot_blocks)}</div>'
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SENTRY Multi-Camera CCTV Analysis Viewer</title>
<style>
  :root {{
    --bg: #0f141c; --panel: #171e29; --card: #1e2736; --border: #2c384d;
    --text: #e6edf5; --muted: #93a4ba; --green: #3cc34b; --red: #e14137;
    --grey: #8c9196; --orange: #f59b1e; --accent: #4aa3ff;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 20px; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 16px; }}
  h1 {{ margin: 0; font-size: 1.35rem; }}
  .sub {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 0.85rem; }}
  .legend span {{ display: inline-flex; align-items: center; gap: 6px; background: var(--panel); padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border); }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
  .metrics-bar {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 18px; }}
  .metric-card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; }}
  .metric-label {{ font-size: 0.78rem; color: var(--muted); }}
  .metric-val {{ font-size: 1.2rem; font-weight: 700; margin-top: 2px; }}
  .tabs {{ display: flex; gap: 8px; margin-bottom: 16px; }}
  .tab-btn {{ background: var(--panel); color: var(--muted); border: 1px solid var(--border); border-radius: 8px; padding: 8px 16px; font-size: 0.95rem; cursor: pointer; font-weight: 600; }}
  .tab-btn.active {{ background: var(--accent); color: #081018; border-color: var(--accent); }}
  .split-panel {{ display: none; }}
  .split-panel.active {{ display: block; }}
  .lot-panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 20px; }}
  .lot-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 14px; }}
  .lot-head h2 {{ margin: 0; font-size: 1.15rem; }}
  .lot-counts {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .pill {{ padding: 4px 10px; border-radius: 6px; font-size: 0.85rem; font-weight: 600; }}
  .pill-occ {{ background: rgba(225,65,55,0.2); color: #ff8e87; border: 1px solid rgba(225,65,55,0.45); }}
  .pill-avail {{ background: rgba(60,195,75,0.2); color: #7ae886; border: 1px solid rgba(60,195,75,0.45); }}
  .pill-unk {{ background: rgba(140,145,150,0.2); color: #cbd2d9; border: 1px solid rgba(140,145,150,0.45); }}
  .pill-lat {{ background: var(--card); color: var(--muted); border: 1px solid var(--border); }}
  .visual-grid {{ display: grid; grid-template-columns: minmax(280px, 420px) 1fr; gap: 14px; align-items: start; margin-bottom: 12px; }}
  @media (max-width: 980px) {{ .visual-grid {{ grid-template-columns: 1fr; }} }}
  .map-box img {{ width: 100%; height: auto; border-radius: 8px; border: 1px solid var(--border); display: block; }}
  .cam-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 12px; }}
  .cam-card {{ margin: 0; background: var(--card); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }}
  .cam-card img {{ width: 100%; height: auto; display: block; }}
  .cam-card figcaption {{ padding: 8px 10px; font-size: 0.82rem; color: var(--muted); }}
  details {{ margin-top: 8px; }}
  summary {{ cursor: pointer; color: var(--accent); font-weight: 600; font-size: 0.9rem; padding: 4px 0; }}
  .table-wrap {{ overflow-x: auto; margin-top: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th, td {{ text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); background: var(--card); }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }}
  .badge-available {{ background: rgba(60,195,75,0.22); color: #7ae886; }}
  .badge-occupied {{ background: rgba(225,65,55,0.22); color: #ff8e87; }}
  .badge-unknown {{ background: rgba(140,145,150,0.25); color: #cbd2d9; }}
  .badge-blocked {{ background: rgba(245,155,30,0.25); color: #ffc163; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>SENTRY Multi-Camera YOLO-Anchored CCTV Analysis</h1>
    <div class="sub">Local BackendMode.MOCK Inspection &mdash; 10 BatSU Cameras &middot; 127 Canonical Slots</div>
  </div>
  <div class="legend">
    <span><i class="dot" style="background:var(--green)"></i>Available</span>
    <span><i class="dot" style="background:var(--red)"></i>Occupied</span>
    <span><i class="dot" style="background:var(--grey)"></i>Unknown (uncovered/stale)</span>
    <span><i class="dot" style="background:var(--orange)"></i>Blocked (cone)</span>
  </div>
</header>
{headline_html}
<div class="tabs">{tabs_html}</div>
{"".join(sections_html)}
<script>
function showSplit(name) {{
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.split === name));
  document.querySelectorAll('.split-panel').forEach(p => p.classList.toggle('active', p.id === 'split-' + name));
}}
</script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Build local static CCTV analysis viewer.")
    ap.add_argument("--split", choices=("with-vehicle", "empty-parking", "both"), default="with-vehicle")
    ap.add_argument("--out", default="outputs/cctv_viewer")
    args = ap.parse_args()

    out_dir = (REPO_ROOT / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cctv_dir = REPO_ROOT.parent.parent / "CCTV CAMERAS" / "BatSU-Parking CCTV"

    splits = ["with-vehicle", "empty-parking"] if args.split == "both" else [args.split]
    engine = CCTVEngine(REPO_ROOT, ema_alpha=1.0)

    bench_path = REPO_ROOT / "outputs" / "phase8_benchmark_results.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.is_file() else None

    viewer_data: dict[str, Any] = {"splits": {}}

    for sp_name in splits:
        engine._trackers.clear()
        lots_out: dict[str, Any] = {}

        for lot_code in ("B1", "B2", "B3", "B4"):
            cam_inputs: dict[str, CameraFrameInput] = {}
            imgs_by_cam: dict[str, tuple[Any, np.ndarray]] = {}
            for cam_id, cam in sorted(engine.site.cameras_by_id.items()):
                if cam.lot_code != lot_code:
                    continue
                img_file = cctv_dir / sp_name / f"{cam.dataset_name}.jpeg"
                img = cv2.imread(str(img_file))
                if img is None:
                    raise FileNotFoundError(f"Missing CCTV image: {img_file}")
                cam_inputs[cam_id] = CameraFrameInput(camera_id=cam_id, image_bgr=img, captured_at=100.0)
                imgs_by_cam[cam_id] = (cam, img)

            lot_res = engine.evaluate_lot(lot_code, cam_inputs, now=101.0)
            sidecar_by_slot = {r["slot_id"]: r for r in lot_res.sidecar_rows}

            cam_cards: list[dict[str, Any]] = []
            for cam_id, (cam, img) in imgs_by_cam.items():
                poly_cfg = engine.poly_by_cam[cam_id]
                dets, _ = detect_yolo_anchored(img, poly_cfg, engine.models_dir)
                lat_ms = float(lot_res.latency_ms_by_camera.get(cam_id, 0.0))

                osd_reading = None
                for r in lot_res.sidecar_rows:
                    if r.get("active_camera") == cam_id and r.get("osd_reading"):
                        osd_reading = r["osd_reading"]
                        break

                ov_rel = f"{sp_name}/{cam.dataset_name}.jpg"
                _render_camera_overlay(
                    img,
                    poly_cfg,
                    sidecar_by_slot,
                    dets,
                    cam_id,
                    cam.dataset_name,
                    lot_code,
                    osd_reading,
                    lat_ms,
                    out_dir / ov_rel,
                )
                cam_cards.append({
                    "camera_id": cam_id,
                    "dataset_name": cam.dataset_name,
                    "overlay_rel_path": ov_rel,
                    "latency_ms": lat_ms,
                    "detections_count": len(dets),
                })

            map_rel = f"{sp_name}/map_{lot_code}.png"
            map_ok = _render_lot_map(lot_code, sidecar_by_slot, out_dir / map_rel)

            occ_cnt = sum(1 for r in lot_res.sidecar_rows if r.get("wire_status") == "occupied")
            avail_cnt = sum(1 for r in lot_res.sidecar_rows if r.get("wire_status") == "available")
            unk_cnt = sum(1 for r in lot_res.sidecar_rows if r.get("wire_status") == "unknown")

            lots_out[lot_code] = {
                "counts": {"occupied": occ_cnt, "available": avail_cnt, "unknown": unk_cnt},
                "total_latency_ms": round(sum(lot_res.latency_ms_by_camera.values()), 1),
                "map_rel_path": map_rel if map_ok else None,
                "cameras": cam_cards,
                "sidecar_rows": lot_res.sidecar_rows,
            }

        viewer_data["splits"][sp_name] = {"lots": lots_out}

    data_path = out_dir / "data.json"
    data_path.write_text(json.dumps(viewer_data, indent=2) + "\n", encoding="utf-8")

    index_path = out_dir / "index.html"
    index_path.write_text(_build_html(viewer_data, bench), encoding="utf-8")
    print(str(index_path.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
