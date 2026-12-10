#!/usr/bin/env python3
"""
deploy/build_standalone_exe.py
==============================
Builds a TRUE standalone, self-contained Windows executable (`SENTRY_Parking_Studio.exe`)
using PyInstaller (`--onefile --noconsole`) so it runs on ANY Windows computer or server
with ZERO Python installation required.

Bundles:
  - Python 3.14 runtime + cv2, onnxruntime, numpy, shapely, PIL, yaml
  - `src/parking_occupancy/` + `scripts/run_lots_b2_b4_local.py` + `scripts/lots_b2_b4/` + `scripts/area_b2/`
  - `ui/` (HRYVD Obsidian 3-Camera Studio UI + official SENTRY SVGs `1..4.svg`)
  - `configs/` (v2 SVG-aligned 10-camera polygons, site registry, calibrated fusion & crop models)
  - `data/seed_v1/` (OSD digit templates + labels)
  - `models/yolox_l.onnx` (YOLOX-L detector weights)
  - `CCTV CAMERAS/BatSU-Parking CCTV/` -> `bundled_cctv/` (20 BatSU seed frames for instant demo/baseline)

Outputs:
  - `C:/Users/Harry/Downloads/SENTRY/SENTRY_Parking_Studio.exe`
  - `C:/Users/Harry/Downloads/SENTRY/ai_services/parking_occupancy/SENTRY_Parking_Studio.exe`
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent.parent
CCTV_SRC = WORKSPACE_ROOT / "CCTV CAMERAS" / "BatSU-Parking CCTV"


def main() -> int:
    build_dir = REPO_ROOT / "build_exe_work"
    dist_dir = REPO_ROOT / "dist_exe"
    spec_dir = build_dir

    sep = ";" if os.name == "nt" else ":"

    def add_data(src: Path, dst: str) -> list[str]:
        if not src.exists():
            print(f"[WARN] Optional asset missing, skipping: {src}")
            return []
        return ["--add-data", f"{src}{sep}{dst}"]

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--noconsole",
        "--name",
        "SENTRY_Parking_Studio",
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(build_dir / "work"),
        "--specpath",
        str(spec_dir),
        "--paths",
        str(REPO_ROOT / "src"),
        "--paths",
        str(REPO_ROOT / "scripts"),
        "--paths",
        str(REPO_ROOT / "scripts" / "lots_b2_b4"),
        "--paths",
        str(REPO_ROOT / "scripts" / "area_b2"),
    ]

    # Hidden imports used dynamically
    hidden = [
        "run_lots_b2_b4_local",
        "fusion_4model",
        "parking_lot2",
        "sentry_slot_maps",
        "slot_occupancy",
        "topview_slots",
        "truth_calibration",
        "parking_occupancy",
        "parking_occupancy.cctv_studio_api",
        "parking_occupancy.cctv_engine",
        "parking_occupancy.site_model",
        "parking_occupancy.svg_parser",
        "parking_occupancy.data_engine",
        "parking_occupancy.health_monitors",
        "parking_occupancy.runtime_paths",
        "parking_occupancy.models.yolo_anchor",
        "parking_occupancy.models.slot_classifier",
        "parking_occupancy.models.calibrated_fusion",
        "onnxruntime",
        "onnxruntime.capi._pybind_state",
        "shapely",
        "shapely.geometry",
        "yaml",
        "PIL",
        "cv2",
    ]
    for h in hidden:
        cmd.extend(["--hidden-import", h])

    # Collect native binaries for onnxruntime & shapely
    cmd.extend(["--collect-binaries", "onnxruntime"])
    cmd.extend(["--collect-binaries", "shapely"])
    cmd.extend(["--collect-data", "onnxruntime"])

    # Exclude massive unused packages so the standalone EXE stays lean, fast-starting, and clean
    for ex in (
        "ultralytics", "torch", "torchvision", "torchaudio", "tensorflow", "tensorboard", "keras",
        "scipy", "sklearn", "scikit-learn", "pandas", "polars", "sympy", "matplotlib", "seaborn",
        "IPython", "jupyter", "notebook", "pytest", "tkinter", "PyQt5", "PyQt6", "PySide6",
        "fastapi", "uvicorn", "starlette", "pydantic", "cryptography", "onnx", "onnxscript",
        "onnx_ir", "onnx_tf", "numba", "llvmlite", "h5py", "lxml", "sqlalchemy", "boto3", "botocore",
        "grpc", "google", "pkg_resources", "setuptools", "pip", "wheel",
    ):
        cmd.extend(["--exclude-module", ex])

    # Bundle all required SENTRY data & YOLOX-L ONNX model
    cmd.extend(add_data(REPO_ROOT / "ui", "ui"))
    cmd.extend(add_data(REPO_ROOT / "configs", "configs"))
    cmd.extend(add_data(REPO_ROOT / "data" / "seed_v1", "data/seed_v1"))
    cmd.extend(add_data(REPO_ROOT / "models" / "yolox_l.onnx", "models"))
    cmd.extend(add_data(REPO_ROOT / "outputs" / "lots_b2_b4" / "sentry_b2_b4_report.json", "outputs/lots_b2_b4"))
    cmd.extend(add_data(CCTV_SRC, "bundled_cctv"))

    cmd.append(str(REPO_ROOT / "scripts" / "launch_ui.py"))

    print("Building standalone SENTRY_Parking_Studio.exe...")
    res = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if res.returncode != 0:
        return res.returncode

    built_exe = dist_dir / "SENTRY_Parking_Studio.exe"
    if not built_exe.is_file():
        print(f"ERROR: Expected EXE not found at {built_exe}")
        return 1

    size_mb = built_exe.stat().st_size / (1024 * 1024)
    print(f"Built standalone EXE: {built_exe} ({size_mb:.1f} MB)")

    # Deploy to both SENTRY root and service root
    for target in (WORKSPACE_ROOT / "SENTRY_Parking_Studio.exe", REPO_ROOT / "SENTRY_Parking_Studio.exe"):
        shutil.copy2(built_exe, target)
        print(f"Deployed -> {target}")

    # Clean up intermediate PyInstaller work folder to save disk space
    shutil.rmtree(build_dir, ignore_errors=True)
    shutil.rmtree(dist_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
