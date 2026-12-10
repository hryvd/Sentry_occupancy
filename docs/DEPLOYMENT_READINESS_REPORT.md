# SENTRY Parking Occupancy — Deployment Readiness Report (`CANDIDATE-2026-10-30.2`)

## 1. Executive Summary & Recommendation

**Recommendation:** **CONDITIONAL GO (Shadow Mode Ready Now; Live HTTP Cutover Pending Backend Staging URL & B3 Key Rotation)**

The SENTRY parking-occupancy service (`ai_services/parking_occupancy`) has been upgraded end-to-end across all **10 real BatSU CCTV cameras** (`B1_CAMERA1..4`, `B2_CAMERA1..2`, `B3_CAMERA1..2`, `B4_CAMERA1..2`) and all **127 canonical SENTRY schematic bays** (`50 + 27 + 23 + 27` from `1..4.svg`) while preserving 100% backward compatibility with the frozen wire contract (`schema_version: "1.0.0"`) and legacy single-camera configs (`configs/cameras/area_b1..b4.yaml`, `configs/polygons/area_b1..b4.json`).

### Key Quantitative Outcomes vs. Phase 0 Baseline
| Metric | Phase 0 Baseline (`area_b1..b4` CLI) | Phase 8 Multi-Camera YOLO-Anchored (`v3`) | Improvement |
|---|---:|---:|---|
| **Evaluable Canonical Slots** | `0 / 127` (`0.0%` — resolution/polygon mismatch) | **`121 / 127` covered (`95.3%`)** + `6` explicit `unknown` | Full 10-camera CCTV geometry calibrated (`0` errors) |
| **Held-Out Generalization (10-Fold LOCO CV)** | `0.00%` | **`89.49%` slot accuracy** (`P=92.59%`, `R=84.46%`) | Honest cross-camera generalization (`seed=42`) |
| **Multi-Camera Fused Lot Accuracy** | `0.00%` | **`89.67%` slot accuracy** (`P=92.38%`, `R=85.09%`) | Visibility-weighted primary/secondary fusion |
| **Probability Calibration (`ECE`)** | Uncalibrated heuristic | **`0.0411` fused / `0.0460` LOCO OOF** | Out-of-fold Platt scaling (`mean = P(occupied)`) |
| **Mean Lot Count MAE** | N/A | **`1.38` slots / lot** (`B2 = 0.00`) | Strong lot-level availability counts |
| **Full 10-Camera Cycle Latency (CPU)** | `83.17 s` (`8,316.8 ms/cam`) | **`18.89 s` (`1,908.9 ms/cam`, `p95=2,011.3 ms`)** | **`4.40×` faster** — meets `<= 30 s` active SLA |
| **Static-Scene Flicker Rate** | Susceptible to OSD clock / fronds | **`0.0` false triggers/hr** (`4.0 s` arrival detect) | OSD & palm-frond masks integrated in `Monitor` |
| **Peak Process Memory (RSS)** | ~`410 MB` | **`90.3 MB` peak working set** | Safe on `8 GB` RAM edge hosts |
| **Automated Test & Validation Suite** | `2 failed, 42 passed` | **`59 passed, 0 failed` + `0` geometry errors** | Full contract, engine, shadow & onboarding coverage |

---

## 2. Generalization Scope & Evidence Honesty

- **Seed Dataset (`batsuparking-seed-v1`):** The 20 real BatSU CCTV frames (`10 cameras x {empty-parking, with-vehicle}`, `314` camera-slot instances: `148` occupied, `166` vacant) represent **2 capture sessions** (`2026-11-02` daytime and `2026-11-17/18` daytime + midnight).
- **Zero Same-Camera Leakage in Held-Out Metrics:** All held-out model selection and probability calibration (`ECE = 0.0460`, `89.49%` slot accuracy) were computed via **10-fold Leave-One-Camera-Out (LOCO) cross-validation**, where each camera's slots are predicted by models trained strictly on the other 9 cameras.
- **Per-Camera Head Gate (`>= 200` Reviewed Frames):** Per-camera classifier heads remain **off (`0/10` eligible)** until each camera accumulates at least `200` human-reviewed frames across day, hard shadow, dusk, and night via `scripts/retrain_loop.py`.
- **Multi-Day Production Sign-Off:** Final unattended live cutover should follow a 72-hour staging shadow run (`shadow_mode_enabled: true`, `lot_cutover_enabled: false`) once live RTSP streams and the staging backend URL are connected.

---

## 3. YOLO-as-Basis Architecture Summary

1. **Primary Anchor (`model_3` — `48.44%` normalized fusion weight, #1 highest):** OSD- and fisheye-vignette-masked YOLOX-L (`[1, 3, 640, 640] -> [1, 8400, 85]`, `0.0` deterministic ONNX parity diff) with automatic dark-frame enhancement (`gamma=0.42 + CLAHE` when `mean_luma < 45`) and at most 1 targeted small-stall/motorcycle zoom pass per camera.
2. **Ground Footprint Geometry (`model_1` — `4.72%`):** Tyre-contact quadrilateral projection onto image & BEV polygons (eliminates MiDaS cast-shadow false positives).
3. **1-to-1 BEV Assignment (`model_4` — `4.72%`):** Greedy maximum-affinity deduplication preventing tall foreground SUVs/vans from claiming adjacent bays while permitting motorcycles in car bays (`CCR-04`).
4. **YOLO-Conditioned Slot Crop Verifier (`model_2` — `42.12%`):** Perspective-rectified `48x48` crop classifier using shadow-invariant empty-reference NCC + LAB `a/b` chrominance delta conditioned on YOLO context to rescue severely truncated foreground bays (`B1_CAMERA4 L1`) and shadowed motorcycle rows (`B4_CAMERA2 M1-M9`).
5. **Bounded Truth-Check Bias:** Capped to `|bias| <= 0.15` and prohibited from flipping strong per-slot evidence (`P >= 0.82` or `P <= 0.12`).

---

## 4. Per-Lot & Sliced Performance Breakdown

### 4.1 Per-Lot Fused Performance (`121` Covered + `6` Uncovered Canonical Slots)
| Lot | Total Bays | Covered | Uncovered (`unknown`/`null`) | Fused Slot Accuracy | Count MAE | Notes |
|---|---:|---:|---:|---:|---:|---|
| **B1** | `50` | `46` (`4` cams) | `4` (`M7–M10`) | `89.13%` | `2.00` | Includes midnight dark RGB `B1_CAMERA3` (`90.91%` acc) & dense moto `B1_CAMERA4` |
| **B2** | `27` | `25` (`2` cams) | `2` (`L11, R1`) | **`96.00%`** | **`0.00`** | Dual-camera overlap (`L2..L9, M1..M5, R2..R10`) with tested automatic failover |
| **B3** | `23` | `23` (`2` cams) | `0` | `89.13%` | `1.50` | `100%` covered; `L10` PWD accessible bay accurately tracked; palm fronds masked |
| **B4** | `27` | `27` (`2` cams) | `0` | `85.19%` | `2.00` | `100%` covered; residual false negatives on dark curb-shadowed scooters in `M1–M9` |

### 4.2 Lighting & Occlusion Slices
- **Daytime clean/moderate (`106` instances):** `94.34%` accuracy
- **Night low-SNR RGB (`11` instances, `B1_CAMERA3` at `00:12`, `mean_luma=19.0`):** `90.91%` accuracy (rescued by `enhance_low_light_if_needed`)
- **Harsh cast tree/curb shadows (`125` instances):** `85.60%` accuracy (primary focus for active-learning sampling on `B1_CAMERA1` far row and `B4_CAMERA2` motorcycles)
- **Occluded / edge-truncated bays (`139` instances):** `91.37%` accuracy

---

## 5. Residual Risks & Pre-Cutover Checklist

1. **6 Physically Uncovered Bays (`B1: M7–M10`, `B2: L11, R1`):** Explicitly configured as `uncovered_unknown` in `configs/site/coverage_matrix.json` and emitted as `physical_status: "unknown", confidence: null` rather than guessed. Re-aiming `B1_CAMERA4` ~10 deg left or adding a supplemental camera via `python scripts/onboard.py camera` will close `M7–M10`.
2. **Palm Frond Occlusion on `B3_CAMERA2`:** ~55% of foreground bays `R1–R3` sit behind a swaying palm tree. Masked in `change_monitor.py` (`0.0` false triggers/hr) and protected by the `60 s` short-occlusion TTL hold; physical frond trimming is recommended to facilities.
3. **Night Illumination without IR on `B1_CAMERA3`:** Camera stays in dark color mode (`luma=19`) at midnight. Enabling camera IR cut-filter auto-switch or lot floodlights will further improve night recall.
4. **Backend Staging Gate (`BackendMode.MOCK` Default):**
   - Receive final slot-UUID mapping & staging URL from backend team.
   - Provision `SENTRY_DEVICE_TOKEN_B1_01`..`B4_02` and rotate `B3`'s key prior to integration testing.
   - Enable `lot_cutover_enabled` one lot at a time (`B2` -> `B3` -> `B4` -> `B1`) in `configs/site/rollout_flags.yaml`.
