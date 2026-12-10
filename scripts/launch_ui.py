"""
scripts/launch_ui.py
====================
Unified Entrypoint for SENTRY Parking AI & 3-Camera CCTV Studio (HRYVD Obsidian Edition).
Runs identically from Python source, Docker/Linux Server, or Standalone PyInstaller `.exe`.

Modes:
  1. Single-Window Desktop App Mode (default when double-clicking `SENTRY_Parking_Studio.exe`):
     - Starts the SENTRY HTTP API server in-process on a background thread (`127.0.0.1:8080`)
     - Opens one frameless Obsidian desktop application window (Chrome/Edge `--app=...`)
     - Closing that single window (`[X]`, `Alt+F4`, or `EXIT SYSTEM`) stops the server & exits cleanly.
  2. Production Server / Headless Mode (`--server` / `--no-browser` / `SENTRY_SERVER_MODE=1`):
     - Binds `0.0.0.0:8080` (or `--host` / `--port` / `SENTRY_HOST` / `SENTRY_PORT`)
     - Serves `/healthz`, `/readyz`, `/api/cctv/*`, `/api/system/deploy-info`, and the Obsidian web console
     - Handles `SIGINT` & `SIGTERM` cleanly for Docker, `systemd`, and Windows Services.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

# Under PyInstaller `--noconsole` (`runw.exe`), Windows sets sys.stdout and sys.stderr to None,
# which breaks `http.server.BaseHTTPRequestHandler.log_message()` and `logging.StreamHandler`.
# Always ensure valid writable streams before importing server modules.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    _BUNDLE_DIR = Path(sys._MEIPASS).resolve()  # type: ignore[attr-defined]
    SRC_DIR = _BUNDLE_DIR / "src"
    SCRIPTS_DIR = _BUNDLE_DIR / "scripts"
else:
    _BUNDLE_DIR = Path(__file__).resolve().parent.parent
    SRC_DIR = _BUNDLE_DIR / "src"
    SCRIPTS_DIR = _BUNDLE_DIR / "scripts"

for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from parking_occupancy.runtime_paths import bootstrap_frozen_workspace, get_models_dir, is_frozen  # noqa: E402
import run_lots_b2_b4_local as R  # noqa: E402

DEFAULT_PORT = int(os.environ.get("SENTRY_PORT", "8080"))
logger = logging.getLogger("sentry_launcher")


def _find_app_browser_binary() -> str | None:
    """Locate Chrome or Edge binary supporting single-window `--app=<url>` desktop mode."""
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidates.extend([
            os.path.join(local_app, r"Google\Chrome\Application\chrome.exe"),
            os.path.join(local_app, r"Microsoft\Edge\Application\msedge.exe"),
        ])
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def _request_existing_server_shutdown(host: str, port: int) -> None:
    """If a previous local SENTRY server is already listening on `host:port`, shut it down cleanly."""
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        if s.connect_ex((probe_host, port)) != 0:
            return
    try:
        req = urllib.request.Request(
            f"http://{probe_host}:{port}/api/system/shutdown",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=1.5).read()
    except Exception:
        pass
    for _ in range(15):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            if s.connect_ex((probe_host, port)) != 0:
                return
        time.sleep(0.15)


def _pick_bind_port(host: str, preferred_port: int, *, strict_port: bool = False) -> int:
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    if not strict_port:
        _request_existing_server_shutdown(probe_host, preferred_port)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        if s.connect_ex((probe_host, preferred_port)) != 0:
            return preferred_port
    if strict_port:
        raise RuntimeError(f"Port {preferred_port} is already in use on {host}.")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((probe_host, 0))
        return int(s.getsockname()[1])


def _load_baseline_report(out_dir: Path) -> dict:
    cached_report = out_dir / "sentry_b2_b4_report.json"
    if cached_report.is_file():
        try:
            return json.loads(cached_report.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "ok": True,
        "weights": {"model_1": 0.05, "model_2": 0.42, "model_3": 0.48, "model_4": 0.05},
        "totals": {"total_slots": 127, "occupied": 0, "available": 0, "occupancy_rate": 0.0},
        "lots": {},
    }


def launch_app_window(url: str, profile_dir: Path) -> subprocess.Popen | None:
    """
    Launch a single visible frameless desktop app window (`--app=<url>`) with its own
    dedicated `--user-data-dir`, so `Popen.poll()` tracks the window's exact lifetime.
    """
    browser_bin = _find_app_browser_binary()
    if not browser_bin:
        webbrowser.open(url)
        return None

    profile_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        browser_bin,
        f"--app={url}",
        f"--user-data-dir={profile_dir}",
        "--window-size=1520,960",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-mode",
        "--disable-extensions",
        "--disable-sync",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> int:
    env_server_mode = os.environ.get("SENTRY_SERVER_MODE", "").strip().lower() in ("1", "true", "yes")
    parser = argparse.ArgumentParser(description="SENTRY Parking AI & 3-Camera CCTV Studio (Desktop + Server).")
    parser.add_argument("--server", "--headless", "--no-browser", dest="server_mode", action="store_true", default=env_server_mode,
                        help="Run in headless production server mode (no browser window; default binds 0.0.0.0)")
    parser.add_argument("--host", default=os.environ.get("SENTRY_HOST", ""), help="Host interface to bind")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="HTTP port to serve on")
    parser.add_argument("--token", default=os.environ.get("SENTRY_UPLOAD_TOKEN", ""), help="Optional API access token")
    parser.add_argument("--allow-origin", default=os.environ.get("SENTRY_ALLOW_ORIGIN", "*"), help="CORS Allow-Origin header")
    parser.add_argument("--data-dir", default="", help="Override persistent writable data directory")
    parser.add_argument("--desktop-app", action="store_true", default=False, help="Force single-window desktop mode")
    args = parser.parse_args()

    if args.data_dir:
        os.environ["SENTRY_DATA_DIR"] = args.data_dir

    data_root = bootstrap_frozen_workspace()
    R.ROOT_DIR = data_root
    R.CALIB_PATH = data_root / "configs" / "model_calibration.json"

    is_server = bool(args.server_mode) and not bool(args.desktop_app)
    bind_host = args.host.strip() or ("0.0.0.0" if is_server else "127.0.0.1")

    out_dir = data_root / "outputs" / "lots_b2_b4"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = get_models_dir()
    port = _pick_bind_port(bind_host, args.port, strict_port=is_server)
    report = _load_baseline_report(out_dir)

    R._SHUTDOWN_EVENT.clear()

    def _handle_signal(_signum: int, _frame: object) -> None:
        R._SHUTDOWN_EVENT.set()

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_signal)
            except Exception:
                pass

    server = R._create_http_server(
        bind_host,
        port,
        out_dir,
        models_dir,
        report,
        token=args.token,
        allow_origin=args.allow_origin,
    )

    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    if is_server:
        logger.info("=================================================================")
        logger.info("SENTRY Parking AI Studio — PRODUCTION SERVER MODE")
        logger.info("URL        : http://%s:%d/index.html", bind_host, port)
        logger.info("Probes     : /healthz  |  /readyz  |  /api/system/deploy-info")
        logger.info("Frozen EXE : %s  |  Data Dir: %s", is_frozen(), data_root)
        logger.info("Backend    : mode=%s  |  Auth Token: %s", os.environ.get("BACKEND_MODE", "mock"), "ENABLED" if args.token else "DISABLED")
        logger.info("=================================================================")
        try:
            while not R._SHUTDOWN_EVENT.is_set():
                time.sleep(0.25)
        except KeyboardInterrupt:
            pass
        finally:
            R._SHUTDOWN_EVENT.set()
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
        return 0

    url = f"http://127.0.0.1:{port}/index.html?desktop=1"
    profile_dir = data_root / "outputs" / ".chrome_app_profile"
    app_proc = launch_app_window(url, profile_dir)

    try:
        while not R._SHUTDOWN_EVENT.is_set():
            if app_proc is not None and app_proc.poll() is not None:
                break
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        R._SHUTDOWN_EVENT.set()
        if app_proc is not None and app_proc.poll() is None:
            try:
                app_proc.terminate()
                app_proc.wait(timeout=2.0)
            except Exception:
                try:
                    app_proc.kill()
                except Exception:
                    pass
        try:
            server.shutdown()
        except Exception:
            pass
        try:
            server.server_close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
