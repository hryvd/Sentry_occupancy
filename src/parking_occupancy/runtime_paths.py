"""
runtime_paths.py — Unified path resolution for Development, Docker/Linux Server,
and Standalone PyInstaller `.exe` deployments.

When running from source:
  - bundle_root == data_root == `ai_services/parking_occupancy`
  - cctv_seed_dir == `../../CCTV CAMERAS/BatSU-Parking CCTV` (fallback `bundled_cctv`)

When running as a frozen PyInstaller executable (`sys.frozen == True`):
  - bundle_root == `Path(sys._MEIPASS)` (read-only bundled UI, SVGs, models, default configs, seed CCTV)
  - data_root == persistent writable folder (`SENTRY_DATA_DIR` env -> `<exe_dir>/sentry_data` if writable -> `%LOCALAPPDATA%/SENTRY_Parking_Studio`)
  - Writable `configs/`, `data/`, and `outputs/` are bootstrapped once from `bundle_root` on first run so
    dragged polygon edits, Truth-Check biases, RTSP URLs, and captured frames persist across restarts.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False)) and hasattr(sys, "_MEIPASS")


def get_bundle_root() -> Path:
    if is_frozen():
        return Path(sys._MEIPASS).resolve()  # type: ignore[attr-defined]
    return Path(__file__).resolve().parents[2]


def get_exe_dir() -> Path:
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def _is_dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".sentry_write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except Exception:
        return False


def get_data_root() -> Path:
    env_dir = os.environ.get("SENTRY_DATA_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    if not is_frozen():
        return Path(__file__).resolve().parents[2]

    # Prefer portable `./sentry_data` right next to the EXE (ideal for USB/server deployment)
    portable = get_exe_dir() / "sentry_data"
    if _is_dir_writable(portable):
        return portable

    # Fallback to per-user AppData on locked Program Files installs
    local_app = os.environ.get("LOCALAPPDATA", "")
    fallback = (Path(local_app) / "SENTRY_Parking_Studio") if local_app else (Path.home() / ".sentry_parking_studio")
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback.resolve()


def bootstrap_frozen_workspace() -> Path:
    """
    Ensure `data_root` has persistent writable copies of `configs/`, `ui/samples/`,
    and `data/seed_v1/` when running as a standalone `.exe`. Returns `data_root`.
    """
    data_root = get_data_root()
    if not is_frozen():
        return data_root

    bundle = get_bundle_root()
    for rel in ("configs", "data/seed_v1", "outputs/lots_b2_b4"):
        src = bundle / rel
        dst = data_root / rel
        if src.is_dir():
            for item in src.rglob("*"):
                if item.is_file():
                    target = dst / item.relative_to(src)
                    if not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(item, target)
    return data_root


def get_ui_dir() -> Path:
    bundle = get_bundle_root()
    cand = bundle / "ui"
    if cand.is_dir():
        return cand
    return Path(__file__).resolve().parents[2] / "ui"


def get_models_dir() -> Path:
    env_m = os.environ.get("SENTRY_MODELS_DIR", "").strip()
    if env_m and Path(env_m).is_dir():
        return Path(env_m).resolve()
    for cand in (
        get_exe_dir() / "models",
        get_data_root() / "models",
        get_bundle_root() / "models",
        Path(__file__).resolve().parents[2] / "models",
    ):
        if cand.is_dir() and any(cand.glob("*.onnx")):
            return cand.resolve()
    return get_bundle_root() / "models"


def get_cctv_seed_dir(repo_root: Path | None = None) -> Path:
    env_c = os.environ.get("SENTRY_CCTV_SEED_DIR", "").strip()
    if env_c and Path(env_c).is_dir():
        return Path(env_c).resolve()
    base = Path(repo_root).resolve() if repo_root else get_data_root()
    candidates = [
        base.parent.parent / "CCTV CAMERAS" / "BatSU-Parking CCTV",
        get_exe_dir() / "CCTV CAMERAS" / "BatSU-Parking CCTV",
        get_exe_dir() / "bundled_cctv",
        get_bundle_root() / "bundled_cctv",
        base / "bundled_cctv",
    ]
    for c in candidates:
        if c.is_dir() and (c / "with-vehicle").is_dir():
            return c.resolve()
    return candidates[0]


def get_svg_dir(repo_root: Path | None = None) -> Path:
    base = Path(repo_root).resolve() if repo_root else get_bundle_root()
    for c in (
        get_bundle_root() / "ui" / "samples",
        base / "ui" / "samples",
        base.parent.parent / "CCTV CAMERAS" / "PARKING SLOTS",
    ):
        if c.is_dir() and (c / "sentry_b2_slots.svg").is_file():
            return c.resolve()
    return get_ui_dir() / "samples"
