# Backend Contract Change Requests (`CANDIDATE-2026-10-30.2`)

> **Status:** Proposed / **OFF BY DEFAULT** in runtime (`feature_flags.* = false`).
> All active wire output remains strictly conformant to frozen `CANDIDATE-2026-10-30.2` (`schema_version: "1.0.0"`). None of these changes are enabled until explicitly approved by the Backend Team.

---

## CCR-01 — Multi-Camera Per-Lot Topology (`device_id`s, Keys, & Space Ownership)

- **Context:** Real BatSU CCTV deployment uses **10 cameras across 4 lots** (`B1×4`, `B2×2`, `B3×2`, `B4×2`), whereas the current contract assumes 1 camera per lot (`occupancy-area-b1-01` .. `occupancy-area-b4-01`) covering all bays in that lot.
- **In-Service Behavior Today (Flag Off / Default):**
  - Overlapping cameras fuse inside the AI service; **exactly one `occupancy_observation` POST per `space_id` per cycle** is emitted (zero duplicate or conflicting slot POSTs).
  - By default (`emit_per_camera_producer_id: false`), observations for lot `BN` emit under the lot's primary `producer_id` (`occupancy-area-bN-01`) so single-key backend validation works unchanged.
- **Requested Backend Support (Flag `emit_per_camera_producer_id: true`):**
  1. Register additive per-camera device identities and API keys:
     - `B1`: `occupancy-area-b1-01` .. `occupancy-area-b1-04` (`SENTRY_DEVICE_TOKEN_B1_01` .. `_04`, fallback `SENTRY_DEVICE_TOKEN_B1`)
     - `B2`: `occupancy-area-b2-01` .. `occupancy-area-b2-02` (`SENTRY_DEVICE_TOKEN_B2_01` .. `_02`, fallback `SENTRY_DEVICE_TOKEN_B2`)
     - `B3`: `occupancy-area-b3-01` .. `occupancy-area-b3-02` (`SENTRY_DEVICE_TOKEN_B3_01` .. `_02`, fallback `SENTRY_DEVICE_TOKEN_B3`)
     - `B4`: `occupancy-area-b4-01` .. `occupancy-area-b4-02` (`SENTRY_DEVICE_TOKEN_B4_01` .. `_02`, fallback `SENTRY_DEVICE_TOKEN_B4`)
  2. Accept independent `60 s` `device_heartbeat` streams per camera (`producer_id`).
  3. Use the camera→space ownership & failover table (`configs/site/coverage_matrix.json`) for backend `~180 s` offline staleness: only mark a `space_id` offline/`unknown` if **both** its primary and secondary covering cameras exceed `~180 s` without heartbeats.
  4. Confirm treatment of permanently uncovered schematic bays (`B1` has 4 uncovered bays, `B2` has 2 uncovered bays): we emit `physical_status: "unknown"`, `confidence: null` rather than guessing.

---

## CCR-02 — Extended `unknown` Semantics for Sustained Occlusion & Night-Unreadable Bays

- **Context:** Today `physical_status: "unknown"` (`confidence: null`) is documented for frame freshness `> 30 s`, camera disconnect, or uncalibrated spaces. On the real cameras:
  - `B3_CAMERA2` experiences heavy palm-frond occlusion (~55% of frame in wind/untrimmed state).
  - `B1_CAMERA3` at midnight (`00:12`, `mean_BGR = 17.8`) operates in unlit RGB without active IR illumination, making unlit dark bays visually unreadable.
- **Proposed Rule (Flag `emit_unknown_on_sustained_unreadable: false` by default):**
  - Short occlusions (pedestrian, swaying frond `< occlusion_ttl_s`, default `60 s`) hold the last confirmed `physical_status`.
  - Once a bay remains unreadable due to sustained foreground obstruction or sub-threshold night SNR beyond `occlusion_ttl_s`, transition that bay to `physical_status: "unknown"`, `confidence: null` rather than emitting a false high-certainty `"available"`.

---

## CCR-03 — Reporting of Cone / Barrier-Blocked Bays & Unlisted Painted PWD Markings

- **Context:**
  - Portable orange cones (`B1_CAMERA4`, `B2_CAMERA2`, `B4_CAMERA1`, `B4_CAMERA2`) and a metal A-frame barrier (`B2_CAMERA1`) physically block otherwise empty stalls.
  - Visually, `B4_CAMERA1` (foreground-right angled bay `R1`) and `B1_CAMERA3` (far-left wheel-stop bay) have painted wheelchair symbols on the pavement, whereas backend metadata currently lists only `B3-L10` as PWD.
- **In-Service Behavior Today (Flag `report_cone_blocked_status: false`):**
  - Tracked internally in the sidecar diagnostics (`internal_state: "blocked"`). On the wire, an empty cone-blocked bay emits `physical_status: "available"` (since reservations/blocks live in backend metadata per `SEC-02`).
- **Requested Backend Decision:**
  1. Should cone/barrier-blocked bays remain `"available"` on the wire, map to `"occupied"`, map to `"unknown"`, or include an optional `"blocked": true` boolean in `data` (`schema_version: "1.1.0"`)?
  2. Confirm whether `B4-R1` and the `B1` painted wheelchair bay should be flagged as PWD in backend space metadata alongside `B3-L10`.

---

## CCR-04 — Optional `occupant_type` (`car` | `motorcycle`) & Type-Mismatch Telemetry

- **Context:** In `B3_CAMERA1` and `B3_CAMERA2` (`empty-parking` split), motorcycles park inside `car_only` stalls. Physically, any vehicle footprint occupying a bay renders it unavailable to incoming drivers (`physical_status: "occupied"`), while type mismatches (`motorcycle` in `car_only` or `car` in `motorcycle_only`) are operationally useful for enforcement/analytics.
- **In-Service Behavior Today (Flag `emit_occupant_type: false`):**
  - Any motor vehicle (`car`, `van`, `suv`, `truck`, `jeepney`, `motorcycle`) physically occupying a bay emits `physical_status: "occupied"` (pedestrians and bicycles never occupy).
  - Vehicle class and `compatibility_mismatch: true/false` are logged strictly to the local sidecar file.
- **Proposed Optional Extension:** Optional nullable `"occupant_type": "car" | "motorcycle" | null` field inside `occupancy_observation.data` in a future minor schema bump (`1.1.0`), off by default.
