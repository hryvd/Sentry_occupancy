# SENTRY Parking AI & 3-Camera CCTV Studio — Deployment Guide

Deploy SENTRY on **any Windows computer**, **Windows Server**, or **Linux / Docker server** with zero external internet/CDN dependencies.

---

## 1. Windows Computer (Single-Click Standalone EXE — No Python Needed)

Copy `SENTRY_Parking_Studio.exe` anywhere on any Windows 10/11 PC and **double-click it**:
- Bundles Python, OpenCV, ONNX Runtime, Shapely, `yolox_l.onnx`, all 4 official SENTRY SVGs (`1..4.svg`), the `v2` 10-camera calibrated polygons, and the HRYVD Obsidian 3-Camera UI.
- Opens **one frameless Obsidian window** with the **3-Camera Live Matrix**, **10-Camera Interactive Geometry & Truth-Check Studio**, and **View 03 Live SVG Map**.
- Closing the window (`[X]`, `Alt+F4`, or `⏻ Exit System`) immediately stops the embedded server and exits cleanly.
- Geometry edits, RTSP URLs, Truth-Check biases, and captured datasets persist automatically in `./sentry_data/` next to the `.exe` (or `%LOCALAPPDATA%\SENTRY_Parking_Studio` if placed in a read-only folder).

---

## 2. Windows Server (Headless 24/7 Service)

Run directly from PowerShell or register as an auto-starting server task:

```powershell
# Run interactively as a headless server on all network interfaces
.\SENTRY_Parking_Studio.exe --server --host 0.0.0.0 --port 8080 --token "YOUR_SECRET_TOKEN"

# Or install as an auto-starting Windows Server background service:
powershell -ExecutionPolicy Bypass -File deploy\install_windows_service.ps1 -Port 8080 -Token "YOUR_SECRET_TOKEN"
```

Access the Obsidian web console from any browser on the LAN at `http://<SERVER-IP>:8080/index.html`.

---

## 3. Linux / Cloud Server (Docker Compose — Recommended)

```bash
cd ai_services/parking_occupancy
cp .env.production.example .env.production
# Edit .env.production to set SENTRY_UPLOAD_TOKEN, BACKEND_MODE, BACKEND_API_BASE_URL, and device tokens
docker compose up -d --build
```

Or run natively on Linux with `systemd`:
```bash
sudo cp deploy/sentry-parking.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now sentry-parking
```

---

## 4. Production Health Probes & Wire Contract

| Endpoint | Auth | Purpose |
| :--- | :--- | :--- |
| `GET /healthz` | Open | Liveness probe (`200 OK` + uptime) for Docker/K8s/Nginx |
| `GET /readyz` | Open | Readiness probe (`200 OK` once YOLOX + 10-camera engine are warm; `503` while booting) |
| `GET /api/system/deploy-info` | Token (if set) | Active runtime mode, `BACKEND_MODE`, contract version, model/data paths |
| `POST /api/cctv/three-view` | Token (if set) | Optimized 3-camera synchronized triptych inference (`CAMPUS_3CAM`, `B1_3CAM`, `B2_3CAM`, `B3_3CAM`, `B4_3CAM`, or custom 3 camera IDs) |
| `GET /api/cctv/csv?lot=B2` | Token (if set) | Live 14-column multi-camera occupancy CSV export |

- **Wire Contract:** `CANDIDATE-2026-10-30.2` (`schema_version: "1.0.0"`, `correlation_id: null`, `lot_code in {"B1","B2","B3","B4"}`, `BACKEND_MODE=mock` safe default).
- **Privacy (`SEC-02`):** Automatic license-plate and face blurring on all displayed and sampled CCTV frames.
