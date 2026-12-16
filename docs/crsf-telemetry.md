# CRSF Telemetry on Kakute H7 (PX4 v1.18.0)

Status 2026-12-16:
- Initial bidirectional CRSF + `0x09` build (`9a3473d`): **flashed and bench-verified on hardware** (`Verify 100 %`, `25 s`, `CRSF Telemetry: yes` on `/dev/ttyS3`, all `20` sensors discovered on RadioMaster Pocket EdgeTX v2.12.6).
- **Priority-paced scheduler upgrade (current build)**: **built and host-verified; NOT flashed to hardware yet.**

Enables bidirectional CRSF telemetry on the Kakute H7 ELRS UART (UART4, `/dev/ttyS3`, `RC_PORT_CONFIG = 201`, `420,000` baud) and upgrades `rc_input`'s `CRSFTelemetry` for the RadioMaster Pocket (EdgeTX v2.12.6, `SCRIPTS/TELEMETRY/drone.lua`) with `20 Hz` `0.1 m` PB04 ToF height + vertical speed (`0x09`), `20 Hz` attitude (`0x1E`), `< 10 ms` event-driven armed/disarmed Flight Mode (`0x21`, `<= 12` chars), and zero slot waste when GPS is absent.

- Incremental patch (5 CRSF files only, on top of the existing Kakute H7 v1.18.0 tree in `~/src/px4_v118_test`): [crsf_telem_tof_v1.18.0.patch](../real/firmware/px4_kakuteh7/crsf_telem_tof_v1.18.0.patch)
- Standalone wire, scheduler & host C++ verifier: [test_crsf_baro_wire.py](../real/firmware/px4_kakuteh7/test_crsf_baro_wire.py)

---

## 1. Firmware Changes

1. **Bidirectional RC UART output (`boards/holybro/kakuteh7/src/board_config.h`)**
   - Added `#define BOARD_SUPPORTS_RC_SERIAL_PORT_OUTPUT` under `/* RC Serial port */`.
   - `RCInput::Run()` (`src/drivers/rc_input/RCInput.cpp:760-774`) allocates `CRSFTelemetry(_rcs_fd)` on first CRSF lock and calls `_crsf_telemetry->update(cycle_timestamp)`. `rc_input status` prints `CRSF Telemetry: yes`.
   - `dsm_init()` opens `/dev/ttyS3` (UART4, `PD0` RX / `PD1` TX, `TXBUFSIZE = 1,500 B`) with `O_RDWR | O_NONBLOCK`; `RC_SERIAL_PORT` is left unset so `RC_PORT_CONFIG = 201` keeps `/dev/ttyS3` while PB04 keeps `/dev/ttyS4` (`SENS_PB04_CFG = 300`).

2. **Priority-Paced Scheduler (`src/drivers/rc_input/crsf_telemetry.{h,cpp}`)**
   - Replaces the uniform `10 Hz` 5-slot round-robin (which wasted `20 %` of slots on absent GPS and `60 %` of ELRS OTA telemetry bandwidth repeating unchanged `FM` strings and slow `Battery` frames) with a priority-paced scheduler enforcing a strict **`>= 10 ms`** inter-frame gap (`MIN_FRAME_INTERVAL = 10_ms`) so UART4 never bursts into the ELRS RX FIFO:

   | Priority | Frame | Target Period / Rate | Trigger / Read Mode | OTA Pkts / Frame | Measured `250 Hz` (`4 ms` tick, no GPS) | Measured `100 Hz` (`10 ms` tick, GPS active) |
   |---:|---|---|---|---|---:|---:|
   | `1` | Flight Mode (`0x21`) | **Immediate** (`< 10 ms` on change) | `nav_state` or `arming_state` change (`.copy()`) | `2–3` | `8.0 ms` preempt latency | `<= 10 ms` |
   | `2a` | Baro/ToF Alt + VSpd (`0x09`) | `50 ms` (`20 Hz`) | `.copy()` + `timestamp > 0`, alternates with Attitude | `2` | `19.3 Hz` | `20.0 Hz` |
   | `2b` | Attitude (`0x1E`) | `50 ms` (`20 Hz`) | `.copy()` + `timestamp > 0` + finite guard | `2` | `19.3 Hz` | `20.0 Hz` |
   | `3` | Battery (`0x08`) | `200 ms` (`5 Hz`) | `.copy()` + `timestamp > 0` | `3` | `4.8 Hz` | `5.0 Hz` |
   | `4` | Flight Mode (`0x21`) heartbeat | `500 ms` (`2 Hz`) | `.copy()` steady recovery for ELRS reconnect | `2–3` | `2.0 Hz` | `2.0 Hz` |
   | `5` | GPS (`0x02`) | `500 ms` (`2 Hz`) | `.update()` only; **zero slot burned** when absent | `4` | `0.0 Hz` | `2.0 Hz` |

   - **UART4 TX throughput**: **`431.0 B/s`** indoors (no GPS, `250 Hz` tick, min gap `12.0 ms`) and **`476.0 B/s`** with GPS (`100 Hz` tick, min gap `10.0 ms`) — strictly **`< 500 B/s`** (`~1.1 %` of `42,000 B/s` at `420,000` baud).
   - **ELRS OTA share**: `~80 %` of OTA telemetry packets now carry live `Alt`/`VSpd` + `Attitude` (up from `40 %`), doubling Pocket telemetry refresh speed while cutting `FM` mode-switch lag to `< 10 ms`.
   - **Link-reconnect resilience**: `battery_status`, `vehicle_attitude`, `vehicle_status`, and `vehicle_local_position` all use `.copy()` with `timestamp > 0` checks; after a `3 s` ELRS silence with zero topic changes, all 4 non-GPS sensor groups repopulate within **`36 ms`**.

3. **CRSF Baro/ToF Altitude + Vertical Speed (`0x09`, `crsf.{h,cpp}`, `crsf_telemetry.{h,cpp}`)**
   - Altitude source from `vehicle_local_position`:
     - Primary: `dist_bottom` (PB04 ToF AGL, clamped `[0.0, 50.0] m`) when `dist_bottom_valid` is true.
     - Fallback: `-z` (EKF local height, clamped `[-1000.0, 2276.0] m` so `alt_dm + 10000` stays in `[0, 32760]`, bit 15 strictly `0`) when `z_valid` is true.
     - Real Kakute H7 v1.18 flight logs confirm `dist_bottom_valid` is active 100 % of the time under `EKF2_HGT_REF = 2`, `EKF2_RNG_CTRL = 2`:
       - `fc_20261216/log17_20000101_070604.ulg`: `7,018 / 7,018` (`100.0 %`), `dist_bottom_sensor_bitfield = 1` (RANGE), `dist_bottom` `0.095–1.438 m` (med `1.257 m`), `v_z_valid` `100.0 %` (`-vz` `-0.482..+0.324 m/s`).
       - `fc_20261215/log13_20000101_070700.ulg`: `8,295 / 8,295` (`100.0 %`), `dist_bottom_sensor_bitfield = 1` (RANGE), `dist_bottom` `0.180–1.348 m` (med `1.079 m`), `v_z_valid` `100.0 %` (`-vz` `-0.432..+0.367 m/s`).
   - Vertical speed: `lroundf(constrain(-vz * 100.0f, -32767.0f, 32767.0f))` (`cm/s`, positive up) when `v_z_valid` is true, else `0`.

4. **Battery & GPS Fixes (`crsf_telemetry.cpp`)**
   - Clamped `battery_status` fields (`voltage_v`, `current_a`, `discharged_mah`, `remaining`) non-negative and finite before integer rounding (in `log17`, `current_a` dipped to `-3.35 A`, which previously cast a negative float to `uint16_t`).
   - Fixed `send_gps()` altitude encoding from `altitude_msl_m + 1.0` to `altitude_msl_m + 1000.0` (clamped `[0, 65535]`, matching CRSF `0x02` `+1,000 m` offset) and groundspeed from `vel_d_m_s / 3.6f * 10.f` to `vel_m_s * 36.0f` (`0.1 km/h`).

---

## 2. Exact Wire Format: Frame `0x09` (`CRSF_FRAMETYPE_BARO_ALTITUDE`)

Total frame length: **8 B**. Matches ExpressLRS `crsf_sensor_baro_vario_t` and EdgeTX v2.12.6 `radio/src/telemetry/crossfire.cpp` (`case BARO_ALT_ID:`).

| Byte | Field | Type | Value / Encoding |
|---:|---|---|---|
| `0` | Sync | `uint8` | `0xC8` (`CRSF_SYNC_BYTE`) |
| `1` | Length | `uint8` | `0x06` (`type` 1 B + `payload` 4 B + `CRC` 1 B; EdgeTX checks `crsfPayloadLen > 5` to parse `VSpd`) |
| `2` | Type | `uint8` | `0x09` (`BARO_ALT_ID`) |
| `3..4` | Altitude | BE `uint16` | `lroundf(alt_m * 10.0f) + 10000`, clamped `[0, 32767]` (`bit 15 = 0`, `0.1 m` resolution -> EdgeTX `Alt`) |
| `5..6` | Vertical Speed | BE `int16` | `lroundf(-vz * 100.0f)`, clamped `[-32767, 32767]` (`cm/s`, positive up -> EdgeTX `VSpd`) |
| `7` | CRC | `uint8` | CRC8-DVB-S2 (poly `0xD5`, init `0x00`) over bytes `2..6` (`5 B`) |

EdgeTX v2.12.6 decode (`bit 15 == 0`):
- `Alt`: `(raw_u16 - 10000) * 10` cm -> meters with 2 decimals (`0.1 m` steps).
- `VSpd`: `raw_i16` cm/s -> `m/s` with 2 decimals (`0.01 m/s` steps).

Example wire frames (verified against compiled `src/lib/rc/crsf.cpp`):
- `0.00 m`, `0.00 m/s`: `C8 06 09 27 10 00 00 B3` (`10000 = 0x2710`, `0 = 0x0000`)
- `1.25 m`, `-0.48 m/s` (`vz = +0.48 m/s`): `C8 06 09 27 1D FF D0 FD` (`10013 = 0x271D` -> `1.30 m`, `-48 = 0xFFD0` -> `-0.48 m/s`)
- `50.00 m`, `+327.67 m/s`: `C8 06 09 29 04 7F FF EF` (`10500 = 0x2904`, `+32767 = 0x7FFF`)

---

## 3. Flight Mode Strings (`0x21`, all `<= 12` chars)

| PX4 `nav_state` | Armed (`FM`) | Len | Disarmed (`FM`) | Len |
|---|---|---:|---|---:|
| `MANUAL` | `Manual` | 6 | `DIS:Man` | 7 |
| `ALTCTL` | `Altitude` | 8 | `DIS:Alt` | 7 |
| `ALTITUDE_CRUISE` | `AltCruise` | 9 | `DIS:AltCrs` | 10 |
| `POSCTL` | `Position` | 8 | `DIS:Pos` | 7 |
| `POSITION_SLOW` | `PosSlow` | 7 | `DIS:PosSlw` | 10 |
| `AUTO_RTL` | `Return` | 6 | `DIS:Return` | 10 |
| `AUTO_MISSION` | `Mission` | 7 | `DIS:Mission` | 11 |
| `AUTO_TAKEOFF` | `Takeoff` | 7 | `DIS:Takeoff` | 11 |
| `AUTO_LOITER` | `Hold` | 4 | `DIS:Hold` | 8 |
| `AUTO_LAND` | `Land` | 4 | `DIS:Land` | 8 |
| `AUTO_PRECLAND` | `PrecLand` | 8 | `DIS:PrecLnd` | 11 |
| `DESCEND` | `Descend` | 7 | `DIS:Descend` | 11 |
| `AUTO_FOLLOW_TARGET` | `Follow` | 6 | `DIS:Follow` | 10 |
| `ORBIT` | `Orbit` | 5 | `DIS:Orbit` | 9 |
| `ACRO` | `Acro` | 4 | `DIS:Acro` | 8 |
| `TERMINATION` | `Terminate` | 9 | `DIS:Term` | 8 |
| `OFFBOARD` | `Offboard` | 8 | `DIS:Offbrd` | 10 |
| `STAB` | `Stabilized` | 10 | `DIS:Stab` | 8 |
| Other / default | `Unknown` | 7 | `DIS:Unknown` | 11 |

---

## 4. Build, Flash Budget, and Verification (2026-12-16)

- **Tree**: `~/src/px4_v118_test` (existing 21 Kakute H7 v1.18 port / takeoff / 3-motor / BDShot / `MPC_XY_I_HDG` files untouched; 5 CRSF files modified cleanly).
- **Toolchain**: `~/opt/gcc-arm-none-eabi-10-2020-q4-major/bin/arm-none-eabi-gcc` (clean shell, no ROS paths).
- **Build command**:
  ```bash
  env -i HOME="$HOME" USER="$USER" \
    PATH="$HOME/opt/gcc-arm-none-eabi-10-2020-q4-major/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    make -C ~/src/px4_v118_test holybro_kakuteh7_default
  ```
- **Flash & RAM (priority-paced build)**:
  - `holybro_kakuteh7_default.bin`: **`1,629,644 B`** (`+448 B` vs `9a3473d` `1,629,196 B`; `+1,928 B` vs pre-CRSF `1,627,716 B`).
  - **`88.81 %`** of `1,792 KiB` (`1,835,008 B`) linker flash; **`95.64 %`** of the **`1,703,936 B`** ArduPilot bootloader cap (**`74,292 B`** / `72.6 KiB` headroom).
  - `AXI_SRAM`: `45,280 B` (`8.64 %`, `+0 B` static RAM delta).
  - `SYSTEMCMDS_BL_UPDATE`: **disabled** (`bl_update_main` absent from ELF).
- **Artifacts & SHA-256**:
  - `.bin`: `~/src/px4_v118_test/build/holybro_kakuteh7_default/holybro_kakuteh7_default.bin` (`1,629,644 B`)
    - SHA-256: `9d771676459f7668b6177860c0cffdc080dc0fb184901cf5e7f419d0ea6bdd14`
  - `.px4`: `~/src/px4_v118_test/build/holybro_kakuteh7_default/holybro_kakuteh7_default.px4` (`1,548,536 B`)
    - SHA-256: `a1853ec0bd82afa9cef1300012f9b39c8fbff4c20a9ff0b0a497fde5971b7a0c`
- **Automated checks passed**:
  - `arm-none-eabi-nm` on `holybro_kakuteh7_default.elf`: confirms `CRSFTelemetry::CRSFTelemetry(int)`, `CRSFTelemetry::update(...)`, `CRSFTelemetry::send_baro_altitude()`, `CRSFTelemetry::send_flight_mode(vehicle_status_s const&)`, and `crsf_send_telemetry_baro_altitude` are linked; `bl_update_main` absent; `0` build warnings.
  - `git -C ~/src/px4_v118_test apply --check --reverse real/firmware/px4_kakuteh7/crsf_telem_tof_v1.18.0.patch`: PASS.
  - `python3 -W default real/firmware/px4_kakuteh7/test_crsf_baro_wire.py` (2 repeats): **8/8 PASS x 2** (`0.598 / 0.598 s`, `0` warnings) — compiles and executes real PX4 `crsf.cpp`, `common_rc.cpp`, and `crsf_telemetry.cpp` on host:
    - `crsf_parse` replay on `test_data/crsf_rc_channels.txt`: `2,408` frames PASS.
    - `10 s` @ `250 Hz` (`4 ms` ticks, no GPS): `Baro 19.3 Hz`, `Att 19.3 Hz`, `Bat 4.8 Hz`, `FM 2.0 Hz`, `GPS 0 Hz`, `431.0 B/s`, `min_gap = 12.0 ms`.
    - `5 s` @ `100 Hz` (`10 ms` ticks, GPS `10 Hz`): `Baro 20.0 Hz`, `Att 20.0 Hz`, `Bat 5.0 Hz`, `FM 2.0 Hz`, `GPS 2.0 Hz`, `476.0 B/s`.
    - Mode-switch preempt latency: `8.0 ms` (`< 10 ms`); GPS-absent zero slot waste PASS; `3 s` ELRS reconnect repopulation `36 ms` PASS; all 38 Flight Mode frames + EdgeTX `0x09` decode PASS.

---

## 5. Bench Flash & Pocket EdgeTX `Discover new` Checklist (Props Off)

Do NOT flash until props are removed and the user gives explicit go-ahead.

1. **Pre-flash backup**:
   ```bash
   python3 real/laptop/px4_params.py dump real/params/fc_backup/kakuteh7_px4_1180_pre_crsf.params
   ```
2. **Flash** (direct USB, or via Jetson per [real/firmware/px4_kakuteh7/README.md](../real/firmware/px4_kakuteh7/README.md)):
   ```bash
   python3 ~/src/px4_v118_test/Tools/px_uploader.py \
     --port /dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00 \
     ~/src/px4_v118_test/build/holybro_kakuteh7_default/holybro_kakuteh7_default.px4
   ```
3. **PX4 nsh check** (RadioMaster Pocket powered on & bound):
   ```bash
   python3 real/laptop/px4_params.py shell "rc_input status"
   ```
   Verify: `UART device: /dev/ttyS3`, `RC state: found: CRSF`, **`CRSF Telemetry: yes`**.
4. **RadioMaster Pocket EdgeTX v2.12.6 (`MODEL` -> `TELEMETRY`)**:
   - Confirm ELRS Lua script `Telem Ratio` is fast enough for `20 Hz` live updates (e.g. `1:4` or `1:8` at `250 Hz` packet rate).
   - If upgrading from `9a3473d`, existing `20` discovered sensors carry over cleanly (identical CRSF frame IDs and wire formats); otherwise run **`Discover new`**.
   - Expected sensors:
     - Link (from ELRS RX, `10` sensors): `1RSS`, `2RSS`, `RQly`, `RSNR`, `RFMD`, `TPWR`, `TRSS`, `TQly`, `TSNR`, etc.
     - Battery (`0x08`, `5 Hz`): `RxBt` (`~15–16.8 V`), `Curr` (`>= 0.0 A`), `Capa` (`mAh`), `Bat%`
     - Attitude (`0x1E`, `20 Hz`): `Ptch`, `Roll`, `Yaw`
     - Flight Mode (`0x21`, instant on change + `2 Hz` heartbeat): `FM` (`DIS:Hold` at boot; flip `SB` -> `DIS:Land`, `DIS:Pos`, `DIS:Takeoff`)
     - Baro/ToF (`0x09`, `20 Hz`): **`Alt`** (ID `09`, `0.1 m` resolution — shows `~0.20 m` on landing legs; if GPS is attached and a second `Alt` appears under ID `02`, keep ID `09` as `Alt` and rename/delete GPS `02` sub `4`) and **`VSpd`** (`0.00 m/s` at rest).
   - **Hand-lift & tilt responsiveness check**: lift/tilt drone -> confirm `Alt`, `VSpd`, `Ptch`, `Roll` update smoothly at ~2x the previous `10 Hz` build; flip `SB` -> confirm `FM` snaps immediately.
   - **Reconnect check**: power-cycle the Pocket (leave FC powered) -> verify `RxBt`, `FM`, `Ptch/Roll/Yaw`, `Alt`, and `VSpd` repopulate within `~1 s` without flipping any switch.

---

## 6. Rollback

No FC parameters are modified by this firmware change, and the ArduPilot bootloader is never touched. To roll back:
- Flash the previous `9a3473d` uniform-`10 Hz` CRSF image or pre-CRSF v1.18.0 image (`px4_v1.18.0_kakuteh7_port12_local_tko_3motfix_bdshotfd_ihdg_gcc10_20261211.px4`), **or**
- Reverse-apply the patch (`git -C ~/src/px4_v118_test apply -R real/firmware/px4_kakuteh7/crsf_telem_tof_v1.18.0.patch`) and rebuild `holybro_kakuteh7_default`.

---

## 7. Not Verified Yet

- Priority-paced scheduler build (`1,629,644 B`, SHA-256 `a1853ec0...`) has **not** been flashed onto the physical Kakute H7 v1.5 FC yet (only the initial `9a3473d` `10 Hz` build was flashed and bench-verified on hardware).
- No live Pocket refresh-rate / `Telem Ratio` (`1:4` vs `1:8`) or ELRS RX FIFO behavior check on hardware with the `20 Hz` scheduler.
- No live in-flight check (telemetry refresh smoothness, mode-switch latency, or FC CPU delta under flight logging).
