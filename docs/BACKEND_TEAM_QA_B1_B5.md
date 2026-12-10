# Backend Integration Q&A — Campus Lot B (`B1–B4` Active/Defined, `B5` Unmonitored Overflow)

> **Scope Summary:** Each camera emits its specific area code in **`data.lot_code` (`"B2"`, `"B3"`, `"B4"`, and `"B1"` when live — never generic `"B"`)**. Active engineering and calibration cover **`77` bays** across **`B2` (`27` bays)**, **`B3` (`23` bays, `L10` = PWD accessible)**, and **`B4` (`27` bays, `M1–M9` motorcycle)**. **`B1` (`50` bays)** has its final slot inventory locked from the official SENTRY CET map (`4.svg`) and goes live once its fixed camera stream is mounted (**`127` defined SENTRY bays** total across `B1–B4`). **`B5` is an unmonitored overflow lot with `0` slots and `0` cameras.** Lots `A`, `C`, and `D` are outside this service scope.
>
> **Architecture Alignment:** Backend HTTP `POST` occupancy messages are driven directly from our 4-model YOLO-priority fusion CSV (`area,slot_id,zone,compatibility,space_id,initial_state,model_1,model_2,model_3,model_4,mean,final_state,final_id,backend_display_code`). Each slot update is sent as a **single `POST` per slot** (no batch endpoint), `data.confidence` reports **certainty in the reported `physical_status`** (`mean` when `occupied`, `1 - mean` when `available`, `null` when `unknown`), and `device_heartbeat` is emitted every **`60 s` with `boot_id`, `lot_code`, and `sequence_number`** (`~180 s` backend offline timeout).

---

## Backend Q&A Alignment — Point-by-Point Confirmation (1–8)

| # | Topic | Agreed Contract & AI Service Status |
|---|---|---|
| **1** | **`lot_code`** | **Implemented.** All configs (`configs/cameras/area_b1..b4.yaml`, `configs/polygons/area_b1..b4.json`), event builders, and UI payloads now emit `"B2"`, `"B3"`, `"B4"` (and `"B1"` when live) — never `"B"`. Ready for zero-code `space_id` swap once the final `(area, slot_id) -> backend space_id` mapping arrives. |
| **2** | **Final Slot Lists (`B2`, `B3`, `B4`)** | **Reconciled to official SENTRY SVG maps (`1.svg`–`3.svg`):**<br>• **`B2` = `27` bays** (`L1–L11`, **`M1–M5` middle parallel car slots — confirmed YES**, `R1–R11`; all `car_only`).<br>• **`B3` = `23` bays** (`L1–L10` where **`L10` is the accessible PWD bay ♿**, `M1–M4` middle parallel car slots, `R1–R9`; all `car_only`). *(Supersedes earlier pre-SVG provisional draft of `20` bays / `R10` PWD / `C1`.)*<br>• **`B4` = `27` bays** (`L1–L8` `car_only`, `R1–R10` `car_only`, **`M1–M9` `motorcycle_only`** — canonical IDs are `M1–M9`, replacing `MB1–MB9`). |
| **3** | **`confidence` Convention** | **Implemented.** `status_confidence()` in [`events.py`](../src/parking_occupancy/events.py) emits certainty in the reported `physical_status`: `round(mean, 4)` when `occupied`, `round(1 - mean, 4)` when `available` (e.g. `B2 L3` CSV `mean = 0.0558` -> wire `confidence = 0.9442`; `B3 L10` CSV `mean = 0.0922` -> wire `confidence = 0.9078`), and `null` when `unknown`. |
| **4** | **Heartbeats (`60 s` / `180 s`)** | **Implemented.** `build_heartbeat_event()` and `change_monitor.py` emit `device_heartbeat` every **`60 s`** containing `boot_id`, `lot_code`, and monotonic `sequence_number`, aligned to your **`~180 s`** offline timeout. |
| **5** | **Batching** | **Confirmed.** Single HTTP `POST` per slot (`POST /api/v1/observations/occupancy`); no batch endpoint used. |
| **6** | **Staging URL** | **Acknowledged.** Service defaults to `BackendMode.MOCK` until the staging base URL (`BACKEND_API_BASE_URL`) is delivered with the final contract. |
| **7** | **`B1` and `B5`** | • **`B5`:** Confirmed unmonitored overflow lot (**`0` slots, `0` cameras** — removed from camera and device-key tables).<br>• **`B1` (`50` bays):** **Yes, the 50-bay slot table (`L1–L21`, `R1–R19` `car_only`; `M1–M10` `motorcycle_only`) is final** per official SENTRY CET map (`4.svg`). Live telemetry for `B1` is scheduled for Phase 2 go-live once the fixed `cam-area-b1-01` RTSP stream and mounting angle are finalized. |
| **8** | **Device Keys & `B3` Rotation** | **Implemented.** One API key per camera (`occupancy-area-b1-01` .. `occupancy-area-b4-01`), read at runtime via `SENTRY_DEVICE_TOKEN_<LOT_CODE>` (e.g. `SENTRY_DEVICE_TOKEN_B3`) or `SENTRY_DEVICE_TOKEN` so rotating `B3`'s key before integration testing requires zero code changes. |

---

## 1. Slots per Area (`B1–B5`) & Slot-ID Mapping

### Campus Coverage Overview

| Area (`lot_code`) | Building / Zone | Status | Final SENTRY Slot Count & IDs | Producer / `device_id` | Polygon & Camera Configs |
|---|---|---|---|---|---|
| **`B2`** | STEER Hub Parking Area (`1.svg`) | **Calibrated & Active** | **`27`** (`L1–L11`, `M1–M5` middle, `R1–R11` — all `car_only`) | `occupancy-area-b2-01` | [`area_b2.json`](../configs/polygons/area_b2.json) / [`area_b2.yaml`](../configs/cameras/area_b2.yaml) |
| **`B3`** | Sparta Gym Parking Area (`2.svg`) | **Calibrated & Active** | **`23`** (`L1–L10` [`L10` = PWD ♿], `M1–M4` middle, `R1–R9` — all `car_only`) | `occupancy-area-b3-01` | [`area_b3.json`](../configs/polygons/area_b3.json) / [`area_b3.yaml`](../configs/cameras/area_b3.yaml) |
| **`B4`** | Albert Einstein Bldg (`3.svg`) | **Calibrated & Active** | **`27`** (`L1–L8`, `R1–R10` `car_only`; `M1–M9` `motorcycle_only`) | `occupancy-area-b4-01` | [`area_b4.json`](../configs/polygons/area_b4.json) / [`area_b4.yaml`](../configs/cameras/area_b4.yaml) |
| **`B1`** | College of Engineering Technology (`4.svg`) | **50-Bay Table Final (Phase 2 Camera Go-Live)** | **`50`** (`L1–L21`, `R1–R19` `car_only`; `M1–M10` `motorcycle_only`) | `occupancy-area-b1-01` | [`area_b1.json`](../configs/polygons/area_b1.json) / [`area_b1.yaml`](../configs/cameras/area_b1.yaml) |
| **`B5`** | Overflow Parking Area | **Unmonitored Overflow** | **`0` slots, `0` cameras** | — *(none)* | Out of camera/slot scope |
| `A`, `C`, `D` | Outside scope | Not covered by this service | — | — | — |

### Backend `(area, slot_id) -> space_id` Mapping Swap

- Inside the AI service and CSV output (`lot_b1_b2_b3_b4_occupancy.csv`), slots are keyed by **`(area, slot_id)`** — e.g. `("B2", "L1")`, `("B2", "M1")`, `("B3", "L10")`, or `("B4", "M1")`. Because IDs like `"L1"` and `"M1"` exist across multiple areas, `lot_code` (`"B1"`–`"B4"`) + `slot_id` form the natural key.
- Over HTTP (`CANDIDATE-2026-10-30.2`), `data.lot_code` carries `"B1"`, `"B2"`, `"B3"`, or `"B4"` and `data.space_id` carries a UUID read from `configs/polygons/area_b*.json` (`...0001`–`...0050` for `B1`, `...0101`–`...0127` for `B2`, `...0301`–`...0323` for `B3`, and `...0201`–`...0227` for `B4`).
- **Zero-code swap:** When the final contract delivers your `(area, slot_id) -> (space_id UUID, backend_display_code)` table, we swap `space_id` directly in `configs/polygons/area_b1..b4.json` with zero pipeline code edits.

### Complete SENTRY Slot Inventory — `127` Defined Bays (`77` Active in `B2–B4` + `50` Final in `B1`)

Built directly from `outputs/lots_b2_b4/lot_b1_b2_b3_b4_occupancy.csv` (`B1 = 15/50`, `B2 = 26/27` [`L3` available], `B3 = 22/23` [`L10` PWD available], `B4 = 27/27`, combined `90/127` occupied) and synchronized with [`area_b1.json`](../configs/polygons/area_b1.json), [`area_b2.json`](../configs/polygons/area_b2.json), [`area_b3.json`](../configs/polygons/area_b3.json), and [`area_b4.json`](../configs/polygons/area_b4.json).

<details>

<summary>Expand full 127-slot SENTRY CSV-backed mapping table (Area B1: 50, Area B2: 27, Area B3: 23, Area B4: 27)</summary>

#### Area B1 — College of Engineering Technology (`camera_id: cam-area-b1-01`, `producer_id: occupancy-area-b1-01`, `50` SENTRY bays)

| Area | `slot_id` | Zone | `compatibility` | Provisional `space_id` (`CANDIDATE-2026-10-30.2`) | `initial_state` | `model_1` | `model_2` | `model_3` | `model_4` | `mean` | `final_state` | `final_id` | Backend Display Code |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `B1` | `L1` | `left` | `car_only` | `30000000-0000-4000-8000-000000000001` | `available` | `0.1966` | `0.2246` | `0.0000` | `0.2106` | `0.1362` | `available` | `0` | TBD (B-P...) |
| `B1` | `L2` | `left` | `car_only` | `30000000-0000-4000-8000-000000000002` | `available` | `0.2389` | `0.2731` | `0.0000` | `0.2560` | `0.1655` | `available` | `0` | TBD (B-P...) |
| `B1` | `L3` | `left` | `car_only` | `30000000-0000-4000-8000-000000000003` | `available` | `0.2463` | `0.2814` | `0.0000` | `0.2638` | `0.1706` | `available` | `0` | TBD (B-P...) |
| `B1` | `L4` | `left` | `car_only` | `30000000-0000-4000-8000-000000000004` | `available` | `0.2498` | `0.2855` | `0.0000` | `0.2676` | `0.1731` | `available` | `0` | TBD (B-P...) |
| `B1` | `L5` | `left` | `car_only` | `30000000-0000-4000-8000-000000000005` | `occupied` | `0.9108` | `0.9432` | `0.4447` | `0.7501` | `0.6866` | `occupied` | `1` | TBD (B-P...) |
| `B1` | `L6` | `left` | `car_only` | `30000000-0000-4000-8000-000000000006` | `occupied` | `0.9912` | `0.9944` | `0.9514` | `1.0000` | `0.9811` | `occupied` | `1` | TBD (B-P...) |
| `B1` | `L7` | `left` | `car_only` | `30000000-0000-4000-8000-000000000007` | `occupied` | `0.9774` | `0.9856` | `0.9203` | `1.0000` | `0.9673` | `occupied` | `1` | TBD (B-P...) |
| `B1` | `L8` | `left` | `car_only` | `30000000-0000-4000-8000-000000000008` | `occupied` | `0.9573` | `0.9538` | `0.9129` | `1.0000` | `0.9585` | `occupied` | `1` | TBD (B-P...) |
| `B1` | `L9` | `left` | `car_only` | `30000000-0000-4000-8000-000000000009` | `occupied` | `0.9663` | `0.9625` | `0.8904` | `1.0000` | `0.9528` | `occupied` | `1` | TBD (B-P...) |
| `B1` | `L10` | `left` | `car_only` | `30000000-0000-4000-8000-000000000010` | `occupied` | `0.9710` | `0.9759` | `0.8096` | `0.9914` | `0.9232` | `occupied` | `1` | TBD (B-P...) |
| `B1` | `L11` | `left` | `car_only` | `30000000-0000-4000-8000-000000000011` | `occupied` | `0.9692` | `0.9804` | `0.8676` | `1.0000` | `0.9471` | `occupied` | `1` | TBD (B-P...) |
| `B1` | `L12` | `left` | `car_only` | `30000000-0000-4000-8000-000000000012` | `available` | `0.2999` | `0.3200` | `0.0000` | `0.3119` | `0.2017` | `available` | `0` | TBD (B-P...) |
| `B1` | `L13` | `left` | `car_only` | `30000000-0000-4000-8000-000000000013` | `occupied` | `0.9740` | `0.9835` | `0.7915` | `0.9880` | `0.9167` | `occupied` | `1` | TBD (B-P...) |
| `B1` | `L14` | `left` | `car_only` | `30000000-0000-4000-8000-000000000014` | `available` | `0.3028` | `0.3200` | `0.0000` | `0.3137` | `0.2029` | `available` | `0` | TBD (B-P...) |
| `B1` | `L15` | `left` | `car_only` | `30000000-0000-4000-8000-000000000015` | `available` | `0.2813` | `0.3051` | `0.0000` | `0.2947` | `0.1906` | `available` | `0` | TBD (B-P...) |
| `B1` | `L16` | `left` | `car_only` | `30000000-0000-4000-8000-000000000016` | `available` | `0.2906` | `0.3063` | `0.0000` | `0.3007` | `0.1945` | `available` | `0` | TBD (B-P...) |
| `B1` | `L17` | `left` | `car_only` | `30000000-0000-4000-8000-000000000017` | `available` | `0.2718` | `0.2771` | `0.0000` | `0.2774` | `0.1794` | `available` | `0` | TBD (B-P...) |
| `B1` | `L18` | `left` | `car_only` | `30000000-0000-4000-8000-000000000018` | `available` | `0.2821` | `0.2923` | `0.0000` | `0.2898` | `0.1875` | `available` | `0` | TBD (B-P...) |
| `B1` | `L19` | `left` | `car_only` | `30000000-0000-4000-8000-000000000019` | `occupied` | `0.8513` | `0.9054` | `0.4514` | `0.6995` | `0.6560` | `occupied` | `1` | TBD (B-P...) |
| `B1` | `L20` | `left` | `car_only` | `30000000-0000-4000-8000-000000000020` | `available` | `0.2903` | `0.3082` | `0.0000` | `0.3013` | `0.1949` | `available` | `0` | TBD (B-P...) |
| `B1` | `L21` | `left` | `car_only` | `30000000-0000-4000-8000-000000000021` | `available` | `0.3156` | `0.3200` | `0.0000` | `0.3213` | `0.5405` | `occupied` | `1` | TBD (B-P...) |
| `B1` | `R1` | `right` | `car_only` | `30000000-0000-4000-8000-000000000022` | `occupied` | `0.9857` | `0.9909` | `0.9285` | `1.0000` | `0.9719` | `occupied` | `1` | TBD (B-P...) |
| `B1` | `R2` | `right` | `car_only` | `30000000-0000-4000-8000-000000000023` | `occupied` | `0.9557` | `0.9518` | `0.8946` | `1.0000` | `0.9516` | `occupied` | `1` | TBD (B-P...) |
| `B1` | `R3` | `right` | `car_only` | `30000000-0000-4000-8000-000000000024` | `occupied` | `0.8745` | `0.9064` | `0.6095` | `0.7951` | `0.7532` | `occupied` | `1` | TBD (B-P...) |
| `B1` | `R4` | `right` | `car_only` | `30000000-0000-4000-8000-000000000025` | `occupied` | `0.9863` | `0.9885` | `0.8676` | `1.0000` | `0.9505` | `occupied` | `1` | TBD (B-P...) |
| `B1` | `R5` | `right` | `car_only` | `30000000-0000-4000-8000-000000000026` | `occupied` | `0.9636` | `0.9562` | `0.5532` | `0.8429` | `0.7709` | `occupied` | `1` | TBD (B-P...) |
| `B1` | `R6` | `right` | `car_only` | `30000000-0000-4000-8000-000000000027` | `available` | `0.2172` | `0.2482` | `0.0000` | `0.2327` | `0.1505` | `available` | `0` | TBD (B-P...) |
| `B1` | `R7` | `right` | `car_only` | `30000000-0000-4000-8000-000000000028` | `available` | `0.0902` | `0.1031` | `0.0000` | `0.0967` | `0.0625` | `available` | `0` | TBD (B-P...) |
| `B1` | `R8` | `right` | `car_only` | `30000000-0000-4000-8000-000000000029` | `available` | `0.2645` | `0.3023` | `0.0000` | `0.2834` | `0.1833` | `available` | `0` | TBD (B-P...) |
| `B1` | `R9` | `right` | `car_only` | `30000000-0000-4000-8000-000000000030` | `available` | `0.2650` | `0.3028` | `0.0000` | `0.2839` | `0.1836` | `available` | `0` | TBD (B-P...) |
| `B1` | `R10` | `right` | `car_only` | `30000000-0000-4000-8000-000000000031` | `available` | `0.2800` | `0.3200` | `0.0000` | `0.3000` | `0.1940` | `available` | `0` | TBD (B-P...) |
| `B1` | `R11` | `right` | `car_only` | `30000000-0000-4000-8000-000000000032` | `available` | `0.2641` | `0.3018` | `0.0000` | `0.2829` | `0.1830` | `available` | `0` | TBD (B-P...) |
| `B1` | `R12` | `right` | `car_only` | `30000000-0000-4000-8000-000000000033` | `available` | `0.2265` | `0.2588` | `0.0000` | `0.2426` | `0.1569` | `available` | `0` | TBD (B-P...) |
| `B1` | `R13` | `right` | `car_only` | `30000000-0000-4000-8000-000000000034` | `available` | `0.0552` | `0.0631` | `0.0000` | `0.0592` | `0.0383` | `available` | `0` | TBD (B-P...) |
| `B1` | `R14` | `right` | `car_only` | `30000000-0000-4000-8000-000000000035` | `available` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `available` | `0` | TBD (B-P...) |
| `B1` | `R15` | `right` | `car_only` | `30000000-0000-4000-8000-000000000036` | `available` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `available` | `0` | TBD (B-P...) |
| `B1` | `R16` | `right` | `car_only` | `30000000-0000-4000-8000-000000000037` | `available` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `available` | `0` | TBD (B-P...) |
| `B1` | `R17` | `right` | `car_only` | `30000000-0000-4000-8000-000000000038` | `available` | `0.2800` | `0.3200` | `0.0000` | `0.3000` | `0.1940` | `available` | `0` | TBD (B-P...) |
| `B1` | `R18` | `right` | `car_only` | `30000000-0000-4000-8000-000000000039` | `available` | `0.2144` | `0.2450` | `0.0000` | `0.2297` | `0.1485` | `available` | `0` | TBD (B-P...) |
| `B1` | `R19` | `right` | `car_only` | `30000000-0000-4000-8000-000000000040` | `available` | `0.1787` | `0.2043` | `0.0000` | `0.1915` | `0.1238` | `available` | `0` | TBD (B-P...) |
| `B1` | `M1` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000041` | `available` | `0.1011` | `0.1155` | `0.0000` | `0.1083` | `0.0700` | `available` | `0` | TBD (B-P...) |
| `B1` | `M2` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000042` | `available` | `0.2751` | `0.1918` | `0.0000` | `0.2442` | `0.1581` | `available` | `0` | TBD (B-P...) |
| `B1` | `M3` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000043` | `available` | `0.3058` | `0.2206` | `0.0000` | `0.2745` | `0.1777` | `available` | `0` | TBD (B-P...) |
| `B1` | `M4` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000044` | `available` | `0.2729` | `0.1760` | `0.0000` | `0.2364` | `0.1531` | `available` | `0` | TBD (B-P...) |
| `B1` | `M5` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000045` | `available` | `0.3644` | `0.2762` | `0.0000` | `0.3326` | `0.2153` | `available` | `0` | TBD (B-P...) |
| `B1` | `M6` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000046` | `available` | `0.3930` | `0.3068` | `0.0000` | `0.3624` | `0.2346` | `available` | `0` | TBD (B-P...) |
| `B1` | `M7` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000047` | `available` | `0.3294` | `0.2707` | `0.0000` | `0.3093` | `0.2002` | `available` | `0` | TBD (B-P...) |
| `B1` | `M8` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000048` | `available` | `0.2337` | `0.2045` | `0.0000` | `0.2246` | `0.1453` | `available` | `0` | TBD (B-P...) |
| `B1` | `M9` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000049` | `available` | `0.2178` | `0.2003` | `0.0000` | `0.2133` | `0.1380` | `available` | `0` | TBD (B-P...) |
| `B1` | `M10` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000050` | `available` | `0.2100` | `0.2000` | `0.0000` | `0.2085` | `0.1349` | `available` | `0` | TBD (B-P...) |

#### Area B2 — STEER Hub (`camera_id: cam-area-b2-01`, `producer_id: occupancy-area-b2-01`, `27` SENTRY bays)

| Area | `slot_id` | Zone | `compatibility` | Provisional `space_id` (`CANDIDATE-2026-10-30.2`) | `initial_state` | `model_1` | `model_2` | `model_3` | `model_4` | `mean` | `final_state` | `final_id` | Backend Display Code |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `B2` | `L1` | `left` | `car_only` | `30000000-0000-4000-8000-000000000101` | `occupied` | `0.9119` | `0.5144` | `0.9466` | `0.8670` | `0.8663` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `L2` | `left` | `car_only` | `30000000-0000-4000-8000-000000000102` | `occupied` | `0.8785` | `0.6648` | `0.9269` | `0.8809` | `0.8750` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `L3` | `left` | `car_only` | `30000000-0000-4000-8000-000000000103` | `available` | `0.0787` | `0.1186` | `0.0000` | `0.0803` | `0.0558` | `available` | `0` | TBD (B-P...) |
| `B2` | `L4` | `left` | `car_only` | `30000000-0000-4000-8000-000000000104` | `occupied` | `0.8561` | `0.6625` | `0.9270` | `0.8572` | `0.8620` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `L5` | `left` | `car_only` | `30000000-0000-4000-8000-000000000105` | `occupied` | `0.8636` | `0.7735` | `0.9327` | `0.8897` | `0.8892` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `L6` | `left` | `car_only` | `30000000-0000-4000-8000-000000000106` | `occupied` | `0.8561` | `0.7774` | `0.8374` | `0.8453` | `0.8374` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `L7` | `left` | `car_only` | `30000000-0000-4000-8000-000000000107` | `occupied` | `0.8703` | `0.8895` | `0.8305` | `0.8606` | `0.8544` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `L8` | `left` | `car_only` | `30000000-0000-4000-8000-000000000108` | `occupied` | `0.8561` | `0.8222` | `0.8470` | `0.8681` | `0.8543` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `L9` | `left` | `car_only` | `30000000-0000-4000-8000-000000000109` | `occupied` | `0.8195` | `0.9245` | `0.8998` | `0.8782` | `0.8816` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `L10` | `left` | `car_only` | `30000000-0000-4000-8000-000000000110` | `occupied` | `0.9229` | `0.9229` | `0.8442` | `0.8787` | `0.8777` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `L11` | `left` | `car_only` | `30000000-0000-4000-8000-000000000111` | `occupied` | `0.8458` | `0.8711` | `0.8643` | `0.8643` | `0.8622` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `M1` | `middle` | `car_only` | `30000000-0000-4000-8000-000000000123` | `occupied` | `0.7137` | `0.5530` | `0.9395` | `0.8422` | `0.8281` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `M2` | `middle` | `car_only` | `30000000-0000-4000-8000-000000000124` | `occupied` | `0.9247` | `0.6500` | `0.9261` | `0.9105` | `0.8920` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `M3` | `middle` | `car_only` | `30000000-0000-4000-8000-000000000125` | `occupied` | `0.9618` | `0.6033` | `0.9338` | `0.8841` | `0.8851` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `M4` | `middle` | `car_only` | `30000000-0000-4000-8000-000000000126` | `occupied` | `1.0000` | `0.8499` | `0.9147` | `0.9044` | `0.9169` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `M5` | `middle` | `car_only` | `30000000-0000-4000-8000-000000000127` | `occupied` | `0.7374` | `0.6783` | `0.8134` | `0.8106` | `0.7874` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `R1` | `right` | `car_only` | `30000000-0000-4000-8000-000000000112` | `occupied` | `0.8289` | `0.4748` | `0.9561` | `0.8510` | `0.8468` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `R2` | `right` | `car_only` | `30000000-0000-4000-8000-000000000113` | `occupied` | `0.8395` | `0.5763` | `0.9349` | `0.8951` | `0.8688` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `R3` | `right` | `car_only` | `30000000-0000-4000-8000-000000000114` | `occupied` | `0.7200` | `0.6336` | `0.9283` | `0.8574` | `0.8392` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `R4` | `right` | `car_only` | `30000000-0000-4000-8000-000000000115` | `occupied` | `0.9734` | `0.7980` | `0.9240` | `0.9227` | `0.9183` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `R5` | `right` | `car_only` | `30000000-0000-4000-8000-000000000116` | `occupied` | `0.7542` | `0.5837` | `0.8224` | `0.8026` | `0.7804` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `R6` | `right` | `car_only` | `30000000-0000-4000-8000-000000000117` | `occupied` | `0.8445` | `0.7806` | `0.8974` | `0.8762` | `0.8693` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `R7` | `right` | `car_only` | `30000000-0000-4000-8000-000000000118` | `available` | `0.9180` | `0.7700` | `0.5800` | `0.8564` | `0.7603` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `R8` | `right` | `car_only` | `30000000-0000-4000-8000-000000000119` | `available` | `0.9000` | `0.7700` | `0.5800` | `0.8532` | `0.7563` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `R9` | `right` | `car_only` | `30000000-0000-4000-8000-000000000120` | `available` | `0.8990` | `0.7692` | `0.5800` | `0.8525` | `0.7558` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `R10` | `right` | `car_only` | `30000000-0000-4000-8000-000000000121` | `available` | `0.8860` | `0.7583` | `0.5800` | `0.8442` | `0.7494` | `occupied` | `1` | TBD (B-P...) |
| `B2` | `R11` | `right` | `car_only` | `30000000-0000-4000-8000-000000000122` | `available` | `0.8270` | `0.7092` | `0.5800` | `0.8074` | `0.7209` | `occupied` | `1` | TBD (B-P...) |

#### Area B3 — Sparta Gym (`camera_id: cam-area-b3-01`, `producer_id: occupancy-area-b3-01`, `23` SENTRY bays, `L10` = PWD)

| Area | `slot_id` | Zone | `compatibility` | Provisional `space_id` (`CANDIDATE-2026-10-30.2`) | `initial_state` | `model_1` | `model_2` | `model_3` | `model_4` | `mean` | `final_state` | `final_id` | Backend Display Code |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `B3` | `L1` | `left` | `car_only` | `30000000-0000-4000-8000-000000000301` | `occupied` | `0.9354` | `0.6985` | `0.8406` | `0.9261` | `0.8748` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `L2` | `left` | `car_only` | `30000000-0000-4000-8000-000000000302` | `occupied` | `0.9571` | `0.7162` | `0.7406` | `0.9192` | `0.8421` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `L3` | `left` | `car_only` | `30000000-0000-4000-8000-000000000303` | `occupied` | `0.9364` | `0.7793` | `0.7406` | `0.9111` | `0.8420` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `L4` | `left` | `car_only` | `30000000-0000-4000-8000-000000000304` | `occupied` | `0.9580` | `0.7393` | `0.8669` | `0.9401` | `0.8971` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `L5` | `left` | `car_only` | `30000000-0000-4000-8000-000000000305` | `occupied` | `0.9857` | `0.7670` | `0.8572` | `0.9379` | `0.8997` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `L6` | `left` | `car_only` | `30000000-0000-4000-8000-000000000306` | `occupied` | `0.9200` | `0.9620` | `0.2396` | `0.8540` | `0.6597` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `L7` | `left` | `car_only` | `30000000-0000-4000-8000-000000000307` | `occupied` | `0.9952` | `0.8552` | `0.9447` | `0.9751` | `0.9555` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `L8` | `left` | `car_only` | `30000000-0000-4000-8000-000000000308` | `occupied` | `0.8864` | `0.7660` | `0.9365` | `0.9405` | `0.9135` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `L9` | `left` | `car_only` | `30000000-0000-4000-8000-000000000309` | `occupied` | `0.9200` | `0.6698` | `0.9467` | `0.9420` | `0.9131` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `L10` | `left` | `car_only` | `30000000-0000-4000-8000-000000000310` | `available` | `0.1348` | `0.3025` | `0.0000` | `0.1044` | `0.0922` | `available` | `0` | TBD (B-P...) |
| `B3` | `M1` | `middle` | `car_only` | `30000000-0000-4000-8000-000000000311` | `occupied` | `0.9200` | `0.3848` | `0.8928` | `0.3782` | `0.6402` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `M2` | `middle` | `car_only` | `30000000-0000-4000-8000-000000000312` | `occupied` | `0.9153` | `0.3661` | `0.8341` | `0.3379` | `0.6010` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `M3` | `middle` | `car_only` | `30000000-0000-4000-8000-000000000313` | `occupied` | `0.9200` | `0.4000` | `0.9421` | `0.3836` | `0.6612` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `M4` | `middle` | `car_only` | `30000000-0000-4000-8000-000000000314` | `occupied` | `0.8941` | `0.8686` | `0.9328` | `0.9399` | `0.9234` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `R1` | `right` | `car_only` | `30000000-0000-4000-8000-000000000315` | `occupied` | `0.9087` | `0.7189` | `0.9111` | `0.9367` | `0.9018` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `R2` | `right` | `car_only` | `30000000-0000-4000-8000-000000000316` | `occupied` | `0.9129` | `0.8958` | `0.9104` | `0.9366` | `0.9198` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `R3` | `right` | `car_only` | `30000000-0000-4000-8000-000000000317` | `occupied` | `0.9057` | `0.8087` | `0.8890` | `0.9333` | `0.9012` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `R4` | `right` | `car_only` | `30000000-0000-4000-8000-000000000318` | `occupied` | `0.8883` | `0.8334` | `0.8973` | `0.9346` | `0.9045` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `R5` | `right` | `car_only` | `30000000-0000-4000-8000-000000000319` | `occupied` | `0.9113` | `0.7045` | `0.8176` | `0.9226` | `0.8623` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `R6` | `right` | `car_only` | `30000000-0000-4000-8000-000000000320` | `occupied` | `0.9014` | `0.6868` | `0.9115` | `0.9367` | `0.8976` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `R7` | `right` | `car_only` | `30000000-0000-4000-8000-000000000321` | `occupied` | `0.9024` | `0.7860` | `0.9469` | `0.9420` | `0.9222` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `R8` | `right` | `car_only` | `30000000-0000-4000-8000-000000000322` | `occupied` | `0.8908` | `0.8444` | `0.9402` | `0.9410` | `0.9235` | `occupied` | `1` | TBD (B-P...) |
| `B3` | `R9` | `right` | `car_only` | `30000000-0000-4000-8000-000000000323` | `occupied` | `0.9048` | `0.4547` | `0.9267` | `0.4832` | `0.6988` | `occupied` | `1` | TBD (B-P...) |

#### Area B4 — Albert Einstein Building (`camera_id: cam-area-b4-01`, `producer_id: occupancy-area-b4-01`, `27` SENTRY bays)

| Area | `slot_id` | Zone | `compatibility` | Provisional `space_id` (`CANDIDATE-2026-10-30.2`) | `initial_state` | `model_1` | `model_2` | `model_3` | `model_4` | `mean` | `final_state` | `final_id` | Backend Display Code |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `B4` | `L1` | `left` | `car_only` | `30000000-0000-4000-8000-000000000201` | `occupied` | `0.7757` | `0.5272` | `0.4500` | `0.9024` | `0.6875` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `L2` | `left` | `car_only` | `30000000-0000-4000-8000-000000000202` | `occupied` | `0.6777` | `0.5224` | `0.8400` | `0.9024` | `0.8089` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `L3` | `left` | `car_only` | `30000000-0000-4000-8000-000000000203` | `occupied` | `0.9683` | `0.6053` | `0.9200` | `0.9024` | `0.8887` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `L4` | `left` | `car_only` | `30000000-0000-4000-8000-000000000204` | `occupied` | `0.9712` | `0.5600` | `0.9500` | `0.9028` | `0.8953` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `L5` | `left` | `car_only` | `30000000-0000-4000-8000-000000000205` | `occupied` | `0.9622` | `0.5600` | `0.9500` | `0.9024` | `0.8938` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `L6` | `left` | `car_only` | `30000000-0000-4000-8000-000000000206` | `occupied` | `0.9474` | `0.5600` | `0.7400` | `0.9024` | `0.8181` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `L7` | `left` | `car_only` | `30000000-0000-4000-8000-000000000207` | `occupied` | `0.8003` | `0.4229` | `0.7800` | `0.9024` | `0.7963` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `L8` | `left` | `car_only` | `30000000-0000-4000-8000-000000000208` | `occupied` | `0.9044` | `0.5600` | `0.7900` | `0.9024` | `0.8291` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `R1` | `right` | `car_only` | `30000000-0000-4000-8000-000000000209` | `occupied` | `0.9955` | `0.8204` | `0.3900` | `0.9024` | `0.7288` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `R2` | `right` | `car_only` | `30000000-0000-4000-8000-000000000210` | `occupied` | `0.8596` | `0.5558` | `0.9200` | `0.9024` | `0.8675` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `R3` | `right` | `car_only` | `30000000-0000-4000-8000-000000000211` | `occupied` | `0.9495` | `0.5600` | `0.9200` | `0.9024` | `0.8814` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `R4` | `right` | `car_only` | `30000000-0000-4000-8000-000000000212` | `occupied` | `0.9815` | `0.5600` | `0.9300` | `0.9024` | `0.8897` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `R5` | `right` | `car_only` | `30000000-0000-4000-8000-000000000213` | `occupied` | `0.9729` | `0.5600` | `0.9400` | `0.9024` | `0.8919` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `R6` | `right` | `car_only` | `30000000-0000-4000-8000-000000000214` | `occupied` | `0.9662` | `0.5600` | `0.9500` | `0.9024` | `0.8944` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `R7` | `right` | `car_only` | `30000000-0000-4000-8000-000000000215` | `occupied` | `0.9885` | `0.5600` | `0.9300` | `0.9024` | `0.8907` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `R8` | `right` | `car_only` | `30000000-0000-4000-8000-000000000216` | `occupied` | `0.9859` | `0.5600` | `0.9400` | `0.9024` | `0.8938` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `R9` | `right` | `car_only` | `30000000-0000-4000-8000-000000000217` | `occupied` | `0.9055` | `0.5600` | `0.9100` | `0.9024` | `0.8713` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `R10` | `right` | `car_only` | `30000000-0000-4000-8000-000000000218` | `occupied` | `0.8091` | `0.4988` | `0.7400` | `0.9024` | `0.7912` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `M1` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000219` | `occupied` | `0.9479` | `0.7218` | `0.7800` | `0.9024` | `0.8483` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `M2` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000220` | `occupied` | `0.8247` | `0.6459` | `0.7800` | `0.8648` | `0.8072` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `M3` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000221` | `occupied` | `0.7654` | `0.8553` | `0.7800` | `0.8367` | `0.8080` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `M4` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000222` | `occupied` | `0.5916` | `0.5069` | `0.7800` | `0.8648` | `0.7583` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `M5` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000223` | `occupied` | `0.8907` | `0.5681` | `0.7800` | `0.9024` | `0.8244` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `M6` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000224` | `occupied` | `0.8484` | `0.6042` | `0.7800` | `0.9024` | `0.8216` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `M7` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000225` | `occupied` | `0.7031` | `0.5600` | `0.7800` | `0.8648` | `0.7804` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `M8` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000226` | `occupied` | `0.8717` | `0.5600` | `0.7800` | `0.9024` | `0.8207` | `occupied` | `1` | TBD (B-P...) |
| `B4` | `M9` | `moto` | `motorcycle_only` | `30000000-0000-4000-8000-000000000227` | `occupied` | `0.7951` | `0.5600` | `0.7800` | `0.9024` | `0.8092` | `occupied` | `1` | TBD (B-P...) |

</details>

---

## 2. Slot Types (`car_only` / `motorcycle_only`) & Accessibility / Role Metadata

- **Strict two-type enum (`car_only | motorcycle_only`):** Every parking space in [`src/parking_occupancy/geometry.py`](../src/parking_occupancy/geometry.py) and `configs/polygons/area_b1..b4.json` is typed as either **`car_only`** or **`motorcycle_only`** (`0 mixed` slots):
  - **Area `B2` (`27` total):** `27 car_only` (`L1–L11` left, `M1–M5` middle parallel, `R1–R11` right), `0 motorcycle_only`.
  - **Area `B3` (`23` total):** `23 car_only` (`L1–L10` left where **`L10` is the accessible PWD bay ♿**, `M1–M4` middle parallel, `R1–R9` right), `0 motorcycle_only`.
  - **Area `B4` (`27` total):** `18 car_only` (`L1–L8` left, `R1–R10` right), `9 motorcycle_only` (`M1–M9`).
  - **Area `B1` (`50` total, final SENTRY layout):** `40 car_only` (`L1–L21` left, `R1–R19` right), `10 motorcycle_only` (`M1–M10`).
  - **Area `B5` (`0` total):** Overflow lot only — no marked slots and no camera.
- **PWD / Admin / Faculty Reservations (`SEC-02`):**
  - The AI service emits **physical occupancy only** (`occupied | available | unknown`) and never processes driver identities, plates, permits, or reservation eligibility. Accessibility (`B3 L10` PWD) and faculty/admin flags live in backend space metadata overlaid onto physical status.

---

## 3. Cameras, Slot Coverage, `device_id` Mapping, & Key Rotation

### One Camera and One `device_id` per Monitored Area (`B1–B4`; None for `B5`)

Our topology assigns **1 camera per monitored area** (`B1–B4`) and **1 unique `device_id` (`producer_id`) + API key per camera** (`SEC-01`):

| Camera ID | `lot_code` | `device_id` (`producer_id`) | Slots Covered | Environment Variable for API Key | Status |
|---|---|---|---|---|---|
| `cam-area-b2-01` | `B2` | `occupancy-area-b2-01` | All **`27`** bays in `B2` (`...0101`–`...0127`) | `SENTRY_DEVICE_TOKEN_B2` | Active |
| `cam-area-b3-01` | `B3` | `occupancy-area-b3-01` | All **`23`** bays in `B3` (`...0301`–`...0323`, `L10` PWD) | `SENTRY_DEVICE_TOKEN_B3` *(rotated pre-integration)* | Active |
| `cam-area-b4-01` | `B4` | `occupancy-area-b4-01` | All **`27`** bays in `B4` (`...0201`–`...0227`) | `SENTRY_DEVICE_TOKEN_B4` | Active |
| `cam-area-b1-01` | `B1` | `occupancy-area-b1-01` | All **`50`** bays in `B1` (`...0001`–`...0050`) | `SENTRY_DEVICE_TOKEN_B1` | Final table ready; Phase 2 fixed-camera go-live |
| *(none — `B5`)* | — | — | **`0`** (unmonitored overflow lot) | — | No camera / no API key |

### Multi-Camera Execution & Zero-Code Key Rotation

1. **Shared ONNX Sessions, Isolated Camera State:** `scripts/lots_b2_b4/fusion_4model.py` caches `YOLOX-L` and `MiDaS-small` once in memory under `_ONNX_CACHE`, while each area maintains an independent `PolygonMap`, `boot_id`, `FreshnessTracker`, `StateSmoother`, and per-slot/per-heartbeat `sequence_number`.
2. **Per-Camera Token Injection (`B3` Rotation Ready):** [`src/parking_occupancy/__main__.py`](../src/parking_occupancy/__main__.py) resolves `SENTRY_DEVICE_TOKEN_<LOT_CODE>` (falling back to `SENTRY_DEVICE_TOKEN`) and `BACKEND_API_BASE_URL` at startup, so rotating `B3`'s device key before integration testing requires only updating the environment secret.

---

## 4. Reading Format (Single-Slot HTTP `POST` Contract & Fields)

### CSV Output -> HTTP `POST` Mapping

Our 4-model pipeline (`scripts/lots_b2_b4/fusion_4model.py`) writes the 14-column CSV (`lot_b1_b2_b3_b4_occupancy.csv`):

```csv
area,slot_id,zone,compatibility,space_id,initial_state,model_1,model_2,model_3,model_4,mean,final_state,final_id,backend_display_code
B2,L1,left,car_only,30000000-0000-4000-8000-000000000101,occupied,0.9119,0.5144,0.9466,0.8670,0.8663,occupied,1,TBD (B-P...)
B2,L3,left,car_only,30000000-0000-4000-8000-000000000103,available,0.0787,0.1186,0.0000,0.0803,0.0558,available,0,TBD (B-P...)
B2,M1,middle,car_only,30000000-0000-4000-8000-000000000123,occupied,0.7137,0.5530,0.9395,0.8422,0.8281,occupied,1,TBD (B-P...)
B3,L10,left,car_only,30000000-0000-4000-8000-000000000310,available,0.1348,0.3025,0.0000,0.1044,0.0922,available,0,TBD (B-P...)
B4,M1,moto,motorcycle_only,30000000-0000-4000-8000-000000000219,occupied,0.9479,0.7218,0.7800,0.9024,0.8483,occupied,1,TBD (B-P...)
```

- **Weighted Fusion Formula:** `mean = 0.15 * model_1 (Geometry) + 0.10 * model_2 (Contextual) + 0.35 * model_3 (YOLOX-L Vehicle Priority) + 0.40 * model_4 (Top-Down SENTRY Slot + YOLO Re-Analysis) + Truth-Check Bias` (reconciled against YOLO vehicle count).
- **CSV `mean` vs. Wire `data.confidence`:** CSV `mean` stores $P(\text{occupied}) \in [0, 1]$, whereas wire `data.confidence` carries **certainty in the reported `physical_status`**:
  - `occupied`: `confidence = round(mean, 4)` (e.g. `B2 L1`: `0.8663`)
  - `available`: `confidence = round(1.0 - mean, 4)` (e.g. `B2 L3`: `1 - 0.0558 = 0.9442`; `B3 L10` PWD: `1 - 0.0922 = 0.9078`)
  - `unknown`: `confidence = null`

### HTTP Transport & Envelope (`CANDIDATE-2026-10-30.2`, `schema_version: "1.0.0"`)

- **`POST /api/v1/observations/occupancy`** — **single `POST` per slot** (confirmed: no batch endpoint).
- **`POST /api/v1/devices/heartbeats`** — periodic liveness ping every **`60 s`** containing `boot_id`, `lot_code`, and `sequence_number` (path configurable via `SENTRY_HEARTBEAT_PATH` if the final contract specifies an alternate route).

Implemented in [`src/parking_occupancy/events.py`](../src/parking_occupancy/events.py) (`build_occupancy_event`, `build_heartbeat_event`, `status_confidence`):

| Wire JSON Field | Applies To | Type / Rule | Source / Semantics |
|---|---|---|---|
| `event_id` | Both | UUIDv4 string | Unique per emitted event; **preserved identically on retries** (`maxlen=100`, `2.0s–60.0s` backoff) for idempotency. |
| `schema_version`, `event_type` | Both | `"1.0.0"`, `"occupancy_observation"` \| `"device_heartbeat"` | Schema version and event discriminator. |
| `occurred_at` | Both | RFC 3339 UTC string (`...Z`) | UTC emission timestamp, preserved across retries. |
| `producer_id` | Both | String | Per-camera `device_id` (`occupancy-area-b1-01` .. `occupancy-area-b4-01`). |
| `correlation_id` | Both | `null` | **Always `null`** (decoupled from gate/access events). |
| `data.lot_code` | Both | `"B1"` \| `"B2"` \| `"B3"` \| `"B4"` | Specific area code (never `"B"`). |
| `data.boot_id` | Both | UUIDv4 string | Generated fresh once per service startup. |
| `data.sequence_number` | Both | Monotonic integer (`>= 1`) | Incremented per emitted slot observation and per `60 s` heartbeat within a `boot_id`. |
| `data.space_id` | Occupancy | UUID string | Mapped from `(area, slot_id)` in `configs/polygons/area_b1..b4.json`. |
| `data.physical_status` | Occupancy | `"occupied"` \| `"available"` \| `"unknown"` | From CSV `final_state`, or `"unknown"` when frame freshness exceeds `30.0 s`. |
| `data.confidence` | Occupancy | Float `[0.50, 1.00]` (typical) or `null` | Certainty in `physical_status` (`mean` if `occupied`, `1 - mean` if `available`); **strictly `null`** when `unknown`. |
| `data.calibration_version`, `data.model_version` | Occupancy | Strings | e.g. `sentry-b2-slots-v2` and `sentry-4model-yolo-priority-v2`. |

---

## 5. Reporting Cadence, Heartbeats (`60 s`), & Offline Timeout (`180 s`)

1. **Quiet State (Stationary Lot):** Lightweight NCC ROI monitor (`change_monitor.py`) suppresses redundant occupancy `POST`s when parked vehicles do not move, sending **`device_heartbeat` every `60 s`** with `boot_id`, `lot_code`, and `sequence_number`.
2. **Active State (Vehicle Arrival / Departure):** Triggers full 4-model fusion and dispatches single-slot `POST` updates (`<= 30 s` active cycle, `>= 2` refreshes/min) until `2` settle cycles show no state change.
3. **Freshness & Offline Thresholds:**

| Layer | Threshold | Trigger Condition | Effect |
|---|---|---|---|
| **Camera-side (`FreshnessTracker`)** | **`30.0 s`** | No fresh video frame from camera source for `> 30.0 s` | Emits `physical_status: "unknown"`, `confidence: null` for every slot on that camera while continuing `60 s` heartbeats. |
| **Backend-side (Confirmed)** | **`~180 s`** (`3` missed `60 s` heartbeats) | No `device_heartbeat` received from `producer_id` for `~180 s` | Backend marks camera offline and treats its spaces as stale/`unknown`. |

---

## 6. Reported States

| `physical_status` | CSV `final_id` | Wire `data.confidence` | When Emitted |
|---|---|---|---|
| `"occupied"` | `1` | `round(mean, 4)` | Vehicle confirmed inside bay (`mean >= threshold`, temporally smoothed). |
| `"available"` | `0` | `round(1.0 - mean, 4)` | Bay clear (`mean < threshold`, temporally smoothed). |
| `"unknown"` | *(freshness override)* | **`null` (mandatory)** | Camera feed silent/stale `> 30.0 s`, disconnected, or uncalibrated. |

---

## 7. Test Data, CSV Snapshots, & Local Simulator Commands

### 1. Sample Contract Payloads (`CANDIDATE-2026-10-30.2`)

See **[`docs/sample_b2_b4_messages.json`](sample_b2_b4_messages.json)** for ready-to-validate JSON fixtures covering:
- `lot_code` set to `"B2"`, `"B3"`, and `"B4"`
- `B2 L1` (`occupied`, `confidence: 0.8663`), `B2 L3` (`available`, CSV `mean: 0.0558` -> wire `confidence: 0.9442`), `B2 M1` (`middle` car bay, `occupied`, `confidence: 0.8281`)
- `B3 L10` (accessible PWD bay, `available`, CSV `mean: 0.0922` -> wire `confidence: 0.9078`)
- `B4 L1` (`car_only`, `occupied`, `confidence: 0.6875`) and `B4 M1` (`motorcycle_only`, `occupied`, `confidence: 0.8483`)
- Stale camera transition (`physical_status: "unknown"`, `confidence: null`)
- `device_heartbeat` events for `B2`, `B3`, and `B4` with `boot_id`, `lot_code`, and `sequence_number`

### 2. Local Pipeline, Monitor Self-Test, & Contract Tests

From `ai_services/parking_occupancy/`:

```bash
python scripts/run_lots_b2_b4_local.py
python scripts/lot_b3/change_monitor.py --selftest
PYTHONPATH=src python -m pytest tests/ -q
```

### 3. Single-Camera CLI Simulator (`Mock` or `Real` Mode)

```bash
PYTHONPATH=src python -m parking_occupancy \
  --config configs/cameras/area_b2.yaml \
  --still ui/samples/area_b2_raw.jpg \
  --synthetic-detector \
  --backend-mode mock
```

---

## Pending Items Expected with Final Backend Contract

1. **Staging Base URL (`BACKEND_API_BASE_URL`)** and confirmation of exact heartbeat endpoint path (`/api/v1/devices/heartbeats` vs `/api/v1/observations/heartbeat`).
2. **Canonical Slot Mapping Table:** `(lot_code, slot_id) -> (space_id UUID, B-P... display code)` for `B2` (`27`), `B3` (`23`, `L10` PWD), `B4` (`27`, `M1–M9` moto), and `B1` (`50`).
3. **Per-Camera Device API Keys (`SEC-01`):** Keys for `occupancy-area-b2-01`, `occupancy-area-b3-01` (post-rotation), `occupancy-area-b4-01`, and `occupancy-area-b1-01` (for Phase 2 go-live).

