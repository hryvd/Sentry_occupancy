# SENTRY Parking Occupancy — Operations Runbook

## 1. Frozen Wire Contract & Safety Guardrails (`CANDIDATE-2026-10-30.2`)

- **Endpoints:**
  - `POST /api/v1/observations/occupancy` — strictly **1 single POST per `space_id`** (no batch endpoint).
  - `POST /api/v1/devices/heartbeats` — every `60 s` with `boot_id`, `lot_code`, and monotonic `sequence_number` (`~180 s` backend offline timeout).
- **Wire Invariants:**
  - `data.lot_code` MUST be `"B1"`, `"B2"`, `"B3"`, or `"B4"` — never `"B"`.
  - `correlation_id` MUST always be `null`.
  - `data.confidence` reports certainty in `physical_status` (`round(mean, 4)` when `occupied`, `round(1 - mean, 4)` when `available`, `null` when `unknown`).
  - Default runtime mode is **`BackendMode.MOCK`** (`configs/site/rollout_flags.yaml`). Never switch to `HTTP` until the backend team provides the staging URL and signed contract.
  - **Privacy (`SEC-02`):** Never run ALPR/OCR on license plates. All retained QA overlays and review images automatically pass through `blur_plates_and_faces()`.

---

## 2. Onboarding a New Camera or New Parking Lot (Zero Code Edits)

### 2.1 Add a Camera to an Existing Lot
```powershell
$env:PYTHONPATH="src"
python scripts/onboard.py camera `
  --lot-code B2 `
  --camera-id cam-area-b2-03 `
  --dataset-name B2_CAMERA3 `
  --sample-empty "path/to/empty.jpeg" `
  --sample-vehicle "path/to/occupied.jpeg"
```

### 2.2 Onboard a Brand-New Parking Lot from a SENTRY SVG
```powershell
$env:PYTHONPATH="src"
python scripts/onboard.py lot `
  --lot-code E1 `
  --svg "path/to/lot_e1.svg" `
  --camera-id cam-area-e1-01 `
  --dataset-name E1_CAMERA1 `
  --sample-empty "path/to/empty.jpeg" `
  --sample-vehicle "path/to/occupied.jpeg"
```

### 2.3 Fine-Adjust Corridors & Validate Geometry
1. Inspect `outputs/onboarding/<DATASET_NAME>_starter_qa.png`.
2. Fine-adjust stall corridors interactively or via CLI:
   ```powershell
   $env:PYTHONPATH="src"
   python scripts/calibrate_camera_polygons.py validate
   python scripts/calibrate_camera_polygons.py render-qa
   ```
3. Confirm `0` validation errors (`valid_mask >= 88%`, `OSD overlap <= 15%`, `pairwise IoU <= 0.22`).

---

## 3. Device Key Provisioning & Rotation (`SEC-01`)

Per-camera tokens resolve in strict priority order via `SiteModel.resolve_device_token()`:
1. `SENTRY_DEVICE_TOKEN_<LOT>_<NN>` (e.g. `SENTRY_DEVICE_TOKEN_B3_01`)
2. `SENTRY_DEVICE_TOKEN_<LOT>` (e.g. `SENTRY_DEVICE_TOKEN_B3`)
3. `SENTRY_DEVICE_TOKEN` (global fallback)

**Rotating B3's Device Key Before Integration Test:**
1. Update `SENTRY_DEVICE_TOKEN_B3_01` (and `SENTRY_DEVICE_TOKEN_B3_02` when CCR-01 is enabled) in the host secret store / environment variables.
2. Restart the lot worker process; `boot_id` regenerates cleanly and `sequence_number` restarts at `1`. Never commit tokens to YAML/JSON files.

---

## 4. Camera Health Alerts & Remediation

Run `python scripts/run_shadow_eval.py` (or inspect `outputs/camera_health_report.json`) for automated diagnostics:

| Alert | Trigger Threshold | Operator Action |
|---|---|---|
| `camera_shifted` | Phase-correlation shift `> 9.0 px` or static-curb NCC `< 0.15` | Inspect bracket mount; if camera was bumped permanently, re-run `scripts/calibrate_camera_polygons.py adjust` and bump `calibration_version`. |
| `lens_obstructed` | `>= 48%` of valid mask tiles have flat Laplacian variance | Clean dirty dome/spiderweb or trim palm fronds (`B3_CAMERA2` foreground palm). |
| `low_light_or_ir` | `mean_luma < 42` or `mean_saturation < 12` | Informational: engine automatically activates `enhance_low_light_if_needed()` (`gamma=0.42 + CLAHE`). Check lot floodlights on `B1_CAMERA3` if sustained. |
| `confidence_drift` | Rolling 50-slot mean certainty `< 0.68` | Inspect `outputs/active_learning_queue.json` for new lighting/weather conditions. |

---

## 5. Shadow Mode Cutover & Instant 1-Flag Rollback

Controlled via `configs/site/rollout_flags.yaml`:
```yaml
backend_mode: "mock"
shadow_mode_enabled: true
lot_cutover_enabled:
  B1: false
  B2: false
  B3: false
  B4: false
```
- **Shadow Validation:** Keep `lot_cutover_enabled.<LOT>: false` while `shadow_mode_enabled: true`. Inspect `outputs/shadow_disagreements.jsonl`.
- **Per-Lot Cutover:** Flip one lot at a time (`B3: true` -> `B4: true` -> `B2: true` -> `B1: true`).
- **Instant Rollback:** Set `lot_cutover_enabled.<LOT>: false` to revert immediately to legacy `area_bN` single-camera wire output (`model_version: sentry-4model-yolo-priority-v2`) with zero code edits.

---

## 6. Truth-Check Feedback & Gated Model Retraining

1. Operator Truth-Check submissions update `TruthCheckStore` (`|bias| <= 0.15`), which cannot flip high-certainty per-slot evidence (`P >= 0.82` or `P <= 0.12`).
2. Mine active-learning frames and verify promotion gates:
   ```powershell
   $env:PYTHONPATH="src"
   python scripts/retrain_loop.py
   ```
3. Once a camera accumulates **>= 200 reviewed frames** across day, shadow, dusk, and night, per-camera head adaptation unlocks automatically in `SlotCropClassifier`.
