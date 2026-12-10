"""
svg_parser.py — Canonical SENTRY SVG schematic parser and validator.

Parses `PARKING SLOTS/{1..4}.svg` (Canva-exported SVGs where labels are outlined
glyph paths and parking bays are `<path>` rectangles transformed via `matrix(...)`).

Canonical mapping (verified visually):
  - `1.svg` -> Lot `B2` (27 bays: L1-L11, M1-M5 car parallel, R1-R11)
  - `2.svg` -> Lot `B3` (23 bays: L1-L10 [L10 PWD], M1-M4 car parallel, R1-R9)
  - `3.svg` -> Lot `B4` (27 bays: L1-L8, R1-R10 car_only; M1-M9 motorcycle_only)
  - `4.svg` -> Lot `B1` (50 bays: L1-L21, R1-R19 car_only; M1-M10 motorcycle_only)

Fill color semantics:
  - `#73aded` -> Left (`L`), `car_only`
  - `#f2a772` -> Right (`R`), `car_only`
  - `#cee6ce` -> Middle (`M`), `car_only` (parallel car bays in B2/B3)
  - `#cb6ce6` -> Moto (`M`), `motorcycle_only` (motorcycle bays in B1/B4)
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from parking_occupancy.geometry import SpaceCompatibility

SVG_FILE_TO_LOT: dict[str, str] = {
    "1.svg": "B2",
    "2.svg": "B3",
    "3.svg": "B4",
    "4.svg": "B1",
    "sentry_b2_slots.svg": "B2",
    "sentry_b3_slots.svg": "B3",
    "sentry_b4_slots.svg": "B4",
    "sentry_b1_slots.svg": "B1",
}

LOT_TO_SVG_FILE: dict[str, str] = {
    "B1": "4.svg",
    "B2": "1.svg",
    "B3": "2.svg",
    "B4": "3.svg",
}

EXPECTED_LOT_COUNTS: dict[str, int] = {
    "B1": 50,
    "B2": 27,
    "B3": 23,
    "B4": 27,
}

FILL_ROLE: dict[str, tuple[str, str, SpaceCompatibility]] = {
    "#73aded": ("L", "left", SpaceCompatibility.CAR_ONLY),
    "#f2a772": ("R", "right", SpaceCompatibility.CAR_ONLY),
    "#cee6ce": ("M", "middle", SpaceCompatibility.CAR_ONLY),
    "#cb6ce6": ("M", "moto", SpaceCompatibility.MOTORCYCLE_ONLY),
}

_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_MATRIX_RE = re.compile(r"matrix\(([^)]+)\)")
_TRANSLATE_RE = re.compile(r"translate\(([^)]+)\)")
_SCALE_RE = re.compile(r"scale\(([^)]+)\)")


@dataclass(frozen=True)
class SchematicSlot:
    """One canonical parking stall extracted from the SENTRY schematic SVG."""

    lot_code: str
    slot_id: str
    zone: str
    compatibility: SpaceCompatibility
    space_id: str
    svg_bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1) in 3750x3750 viewBox
    polygon_schematic: tuple[tuple[float, float], ...]
    orientation: str  # "perpendicular" | "parallel" | "motorcycle"
    is_pwd: bool = False


def _parse_transform_matrix(tf_str: str) -> list[list[float]]:
    """Parse SVG transform attribute (`matrix`, `translate`, `scale`) into a 3x3 matrix."""
    m = _MATRIX_RE.search(tf_str)
    if m:
        vals = [float(x) for x in _NUM_RE.findall(m.group(1))]
        if len(vals) == 6:
            a, b, c, d, e, f = vals
            return [[a, c, e], [b, d, f], [0.0, 0.0, 1.0]]
    t = _TRANSLATE_RE.search(tf_str)
    if t:
        vals = [float(x) for x in _NUM_RE.findall(t.group(1))]
        tx = vals[0] if vals else 0.0
        ty = vals[1] if len(vals) > 1 else 0.0
        return [[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]]
    s = _SCALE_RE.search(tf_str)
    if s:
        vals = [float(x) for x in _NUM_RE.findall(s.group(1))]
        sx = vals[0] if vals else 1.0
        sy = vals[1] if len(vals) > 1 else sx
        return [[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]]
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _mat_mul3(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def _extract_path_bbox(d_attr: str, mat: list[list[float]]) -> tuple[float, float, float, float] | None:
    """Extract transformed bounding box from a rectangular M/L/Z SVG path."""
    tokens = re.findall(r"[MLHVZmlhvz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", d_attr)
    pts: list[tuple[float, float]] = []
    idx = 0
    cmd = ""
    cx, cy = 0.0, 0.0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.isalpha():
            cmd = tok
            idx += 1
            if cmd in ("Z", "z"):
                break
            continue
        if cmd in ("M", "L"):
            cx, cy = float(tokens[idx]), float(tokens[idx + 1])
            idx += 2
        elif cmd in ("m", "l"):
            cx += float(tokens[idx])
            cy += float(tokens[idx + 1])
            idx += 2
        elif cmd == "H":
            cx = float(tokens[idx])
            idx += 1
        elif cmd == "V":
            cy = float(tokens[idx])
            idx += 1
        else:
            idx += 1
            continue
        tx = mat[0][0] * cx + mat[0][1] * cy + mat[0][2]
        ty = mat[1][0] * cx + mat[1][1] * cy + mat[1][2]
        pts.append((tx, ty))

    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if (x1 - x0) < 20.0 or (y1 - y0) < 20.0:
        return None
    return (round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2))


def _provisional_space_id(lot_code: str, prefix: str, seq_in_prefix: int, global_idx: int) -> str:
    """
    Deterministic provisional UUID matching existing configs/polygons/area_b1..b4.json:
      - B1: 0001..0050 in order L1..L21 (1..21), R1..R19 (22..40), M1..M10 (41..50)
      - B2: L1..L11 (0101..0111), R1..R11 (0112..0122), M1..M5 (0123..0127)
      - B3: L1..L10 (0301..0310), M1..M4 (0311..0314), R1..R9 (0315..0323)
      - B4: L1..L8  (0201..0208), R1..R10 (0209..0218), M1..M9 (0219..0227)
    """
    if lot_code == "B1":
        num = global_idx
    elif lot_code == "B2":
        if prefix == "L":
            num = 100 + seq_in_prefix
        elif prefix == "R":
            num = 111 + seq_in_prefix
        else:
            num = 122 + seq_in_prefix
    elif lot_code == "B3":
        if prefix == "L":
            num = 300 + seq_in_prefix
        elif prefix == "M":
            num = 310 + seq_in_prefix
        else:
            num = 314 + seq_in_prefix
    elif lot_code == "B4":
        if prefix == "L":
            num = 200 + seq_in_prefix
        elif prefix == "R":
            num = 208 + seq_in_prefix
        else:
            num = 218 + seq_in_prefix
    else:
        num = (sum(ord(c) for c in lot_code) % 80 + 10) * 1000 + global_idx
    return f"30000000-0000-4000-8000-{num:012d}"


def _cluster_columns_and_sort_bottom_to_top(
    boxes: list[tuple[float, float, float, float]],
    x_tol: float = 80.0,
) -> list[tuple[float, float, float, float]]:
    """
    Group rectangles into vertical columns by x0 (left -> right across columns),
    and within each column order bottom -> top (descending y1), matching Canva SENTRY numbering.
    """
    if not boxes:
        return []
    columns: list[list[tuple[float, float, float, float]]] = []
    for bx in sorted(boxes, key=lambda b: b[0]):
        placed = False
        for col in columns:
            mean_x0 = sum(c[0] for c in col) / len(col)
            if abs(bx[0] - mean_x0) <= x_tol:
                col.append(bx)
                placed = True
                break
        if not placed:
            columns.append([bx])

    columns.sort(key=lambda col: sum(c[0] for c in col) / len(col))
    ordered: list[tuple[float, float, float, float]] = []
    for col in columns:
        col.sort(key=lambda b: -b[3])  # bottom (max y1) -> top (min y1)
        ordered.extend(col)
    return ordered


def parse_sentry_svg(
    svg_path: Path,
    lot_code: str | None = None,
    *,
    allow_custom_lot: bool = False,
) -> list[SchematicSlot]:
    """Parse an official SENTRY parking SVG into canonical SchematicSlot definitions."""
    resolved_lot = (lot_code or SVG_FILE_TO_LOT.get(svg_path.name, "")).upper()
    if not resolved_lot or (not allow_custom_lot and resolved_lot not in EXPECTED_LOT_COUNTS):
        raise ValueError(f"Cannot resolve SENTRY lot_code for SVG: {svg_path}")

    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    raw_by_fill: dict[str, list[tuple[float, float, float, float]]] = {k: [] for k in FILL_ROLE}

    def walk(el: ET.Element, cur_mat: list[list[float]]) -> None:
        tf = el.attrib.get("transform", "")
        next_mat = _mat_mul3(cur_mat, _parse_transform_matrix(tf)) if tf else cur_mat
        fill = el.attrib.get("fill", "").strip().lower()
        if not fill and "style" in el.attrib:
            m = re.search(r"fill:\s*(#[0-9a-fA-F]{6})", el.attrib["style"])
            if m:
                fill = m.group(1).lower()
        if fill in FILL_ROLE and el.tag.endswith("path"):
            bbox = _extract_path_bbox(el.attrib.get("d", ""), next_mat)
            if bbox is not None:
                raw_by_fill[fill].append(bbox)
        for child in el:
            walk(child, next_mat)

    walk(root, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    # Canonical section emission order matching area_b1..b4.json (all non-empty sections for custom lots)
    if resolved_lot in ("B2", "B3"):
        section_fills: tuple[str, ...] = ("#73aded", "#cee6ce", "#f2a772")
    elif resolved_lot in ("B1", "B4"):
        section_fills = ("#73aded", "#f2a772", "#cb6ce6")
    else:
        section_fills = ("#73aded", "#cee6ce", "#f2a772", "#cb6ce6")

    slots: list[SchematicSlot] = []
    global_idx = 0
    for fk in section_fills:
        prefix, zone, compat = FILL_ROLE[fk]
        ordered_boxes = _cluster_columns_and_sort_bottom_to_top(raw_by_fill[fk])
        for seq_idx, (x0, y0, x1, y1) in enumerate(ordered_boxes, start=1):
            global_idx += 1
            sid = f"{prefix}{seq_idx}"
            space_id = _provisional_space_id(resolved_lot, prefix, seq_idx, global_idx)
            w_svg, h_svg = x1 - x0, y1 - y0
            if compat == SpaceCompatibility.MOTORCYCLE_ONLY:
                orient = "motorcycle"
            elif h_svg > w_svg * 1.35:
                orient = "parallel"
            else:
                orient = "perpendicular"
            poly = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
            is_pwd = resolved_lot == "B3" and sid == "L10"
            slots.append(
                SchematicSlot(
                    lot_code=resolved_lot,
                    slot_id=sid,
                    zone=zone,
                    compatibility=compat,
                    space_id=space_id,
                    svg_bbox=(x0, y0, x1, y1),
                    polygon_schematic=poly,
                    orientation=orient,
                    is_pwd=is_pwd,
                )
            )

    if resolved_lot in EXPECTED_LOT_COUNTS:
        exp_n = EXPECTED_LOT_COUNTS[resolved_lot]
        if len(slots) != exp_n:
            raise ValueError(
                f"SVG {svg_path.name} ({resolved_lot}) yielded {len(slots)} slots, expected {exp_n}."
            )
    elif not slots:
        raise ValueError(f"Custom SVG {svg_path.name} ({resolved_lot}) yielded 0 slots.")
    return slots


def validate_svg_against_existing_polygon_config(
    svg_slots: list[SchematicSlot],
    polygon_json_path: Path,
) -> list[str]:
    """
    Validate that parsed SVG slots match an existing configs/polygons/area_b*.json
    on total count, slot_id set, compatibility, lot_code, and space_id UUIDs.
    Returns list of error messages (empty list == valid).
    """
    errors: list[str] = []
    raw = json.loads(polygon_json_path.read_text(encoding="utf-8"))
    cfg_lot = raw.get("lot_code")

    if "spaces" in raw:
        cfg_items = {
            sp["slot_number"]: (sp["space_id"], sp["compatibility"], sp["lot_code"])
            for sp in raw["spaces"]
        }
    else:
        cfg_items = {
            sl["slot_id"]: (sl["space_id"], sl["compatibility"], raw.get("lot_code"))
            for sl in raw.get("slots", [])
        }

    if len(svg_slots) != len(cfg_items):
        errors.append(
            f"{polygon_json_path.name}: slot count mismatch (svg={len(svg_slots)} vs json={len(cfg_items)})"
        )

    for s in svg_slots:
        if s.slot_id not in cfg_items:
            errors.append(f"{polygon_json_path.name}: missing slot_id {s.slot_id}")
            continue
        sp_id, compat_str, lot_c = cfg_items[s.slot_id]
        if sp_id != s.space_id:
            errors.append(
                f"{polygon_json_path.name} [{s.slot_id}]: space_id {sp_id} != {s.space_id}"
            )
        if compat_str != s.compatibility.value:
            errors.append(
                f"{polygon_json_path.name} [{s.slot_id}]: compatibility {compat_str} != {s.compatibility.value}"
            )
        if (lot_c or cfg_lot) != s.lot_code:
            errors.append(
                f"{polygon_json_path.name} [{s.slot_id}]: lot_code {lot_c or cfg_lot} != {s.lot_code}"
            )

    return errors
