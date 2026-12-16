# CRSF Telemetry on Kakute H7 (PX4 v1.18.0)

Status 2026-12-16: **built and host-verified; NOT flashed to hardware yet.**

Enables bidirectional CRSF telemetry on the Kakute H7 ELRS UART (UART4, `/dev/ttyS3`, `RC_PORT_CONFIG = 201`, `420,000` baud) and upgrades `rc_input`'s `CRSFTelemetry` for the RadioMaster Pocket (EdgeTX v2.12.6, `SCRIPTS/TELEMETRY/drone.lua`) with `0.1 m` PB04 ToF height + vertical speed (`0x09`) and distinct `<= 12`-char armed/disarmed Flight Mode strings.

- Incremental patch (5 CRSF files only, on top of the existing Kakute H7 v1.18.0 tree in `~/src/px4_v118_test`): [crsf_telem_tof_v1.18.0.patch](../real/firmware/px4_kakuteh7/crsf_telem_tof_v1.18.0.patch)
- Standalone wire & host C++ verifier: [test_crsf_baro_wire.py](../real/firmware/px4_kakuteh7/test_crsf_baro_wire.py)

---

## 1. Firmware Changes

1. **Bidirectional RC UART output (`boards/holybro/kakuteh7/src/board_config.h`)**
   - Added `#define BOARD_SUPPORTS_RC_SERIAL_PORT_OUTPUT` under `/* RC Serial port */`.
   - `RCInput::Run()` (`src/drivers/rc_input/RCInput.cpp:760-774`) now allocates `CRSFTelemetry(_rcs_fd)` on first CRSF lock and calls `_crsf_telemetry->update(cycle_timestamp)`. `rc_input status` prints `CRSF Telemetry: yes`.
   - `dsm_init()` opens `/dev/ttyS3` (UART4, `PD0` RX / `PD1` TX, `TXBUFSIZE = 1,500 B`) with `O_RDWR | O_NONBLOCK`; `RC_SERIAL_PORT` is intentionally left unset so `RC_PORT_CONFIG = 201` keeps `/dev/ttyS3` while PB04 keeps `/dev/ttyS4` (`SENS_PB04_CFG = 300`).

2. **CRSF Baro/ToF Altitude + Vertical Speed (`0x09`, `crsf.{h,cpp}`, `crsf_telemetry.{h,cpp}`)**
   - Added `crsf_send_telemetry_baro_altitude(uart_fd, altitude_packed, vertical_speed)` (`type = 0x09`, 4 B payload, 8 B wire frame) and `CRSFTelemetry::send_baro_altitude()` as slot `4` (`num_data_types`: `4 -> 5`, `20 ms` slot spacing = `10 Hz` per sensor, `~600 B/s` total TX out of `42,000 B/s` at `420,000` baud).
   - Altitude source from `vehicle_local_position` (`.copy()` with `timestamp > 0` and `PX4_ISFINITE` checks):
     - Primary: `dist_bottom` (PB04 ToF AGL, clamped `[0.0, 50.0] m`) when `dist_bottom_valid` is true.
     - Fallback: `-z` (EKF local height, clamped `[-1000.0, 2276.0] m` so `alt_dm + 10000` stays in `[0, 32760]`, bit 15 strictly `0`) when `z_valid` is true.
     - Real Kakute H7 v1.18 flight logs confirm `dist_bottom_valid` is active 100 % of the time under `EKF2_HGT_REF = 2`, `EKF2_RNG_CTRL = 2`:
       - `fc_20261216/log17_20000101_070604.ulg`: `7,018 / 7,018` (`100.0 %`), `dist_bottom_sensor_bitfield = 1` (RANGE), `dist_bottom` `0.095–1.438 m` (med `1.257 m`), `v_z_valid` `100.0 %` (`-vz` `-0.482..+0.324 m/s`).
       - `fc_20261215/log13_20000101_070700.ulg`: `8,295 / 8,295` (`100.0 %`), `dist_bottom_sensor_bitfield = 1` (RANGE), `dist_bottom` `0.180–1.348 m` (med `1.079 m`), `v_z_valid` `100.0 %` (`-vz` `-0.432..+0.367 m/s`).
   - Vertical speed: `lroundf(constrain(-vz * 100.0f, -32767.0f, 32767.0f))` (`cm/s`, positive up) when `v_z_valid` is true, else `0`.

3. **Distinct Armed / Disarmed Flight Mode Labels & Link-Reconnect Refresh (`crsf_telemetry.cpp`)**
   - Switched `battery_status`, `vehicle_status`, and `vehicle_local_position` from `.update()` to `.copy()` with `timestamp == 0` guards so `RxBt`, `FM`, `Alt`, and `VSpd` keep refreshing after an ELRS link reconnect even when state has not changed.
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

- **Tree**: `~/src/px4_v118_test` (existing 21 Kakute H7 v1.18 port / takeoff / 3-motor / BDShot / `MPC_XY_I_HDG` files untouched; 5 CRSF files added cleanly).
- **Toolchain**: `~/opt/gcc-arm-none-eabi-10-2020-q4-major/bin/arm-none-eabi-gcc` (clean shell, no ROS paths).
- **Build command**:
  ```bash
  env -i HOME="$HOME" USER="$USER" \
    PATH="$HOME/opt/gcc-arm-none-eabi-10-2020-q4-major/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    make -C ~/src/px4_v118_test holybro_kakuteh7_default
  ```
- **Flash & RAM**:
  - `holybro_kakuteh7_default.bin`: **`1,629,196 B`** (`+1,480 B` vs pre-CRSF `1,627,716 B` build).
  - **`88.78 %`** of `1,792 KiB` (`1,835,008 B`) linker flash; **`95.61 %`** of the **`1,703,936 B`** ArduPilot bootloader cap (**`74,740 B`** / `73.0 KiB` headroom).
  - `AXI_SRAM`: `45,280 B` (`8.64 %`, `+0 B` static RAM delta).
  - `SYSTEMCMDS_BL_UPDATE`: **disabled** (`bl_update_main` absent from ELF).
- **Artifacts & SHA-256**:
  - `.bin`: `~/src/px4_v118_test/build/holybro_kakuteh7_default/holybro_kakuteh7_default.bin` (`1,629,196 B`)
    - SHA-256: `7bf967d2e119ef1a018e80624f279f3b928d237740c4c22caa12d59f67cee353`
  - `.px4`: `~/src/px4_v118_test/build/holybro_kakuteh7_default/holybro_kakuteh7_default.px4` (`1,548,172 B`)
    - SHA-256: `200ceca8d8fbb56f895d9dd9ff61eef0efc1253c393c325cb46e3a6d46afa2d4`
- **Automated checks passed**:
  - `arm-none-eabi-nm` on `holybro_kakuteh7_default.elf`: confirms `CRSFTelemetry::CRSFTelemetry(int)`, `CRSFTelemetry::update(...)`, `CRSFTelemetry::send_baro_altitude()`, `crsf_send_telemetry_baro_altitude`, and all 13 core `DIS:*` strings + `CRSF Telemetry: %s` are linked; `bl_update_main` absent.
  - `git -C ~/src/px4_v118_test apply --check --reverse real/firmware/px4_kakuteh7/crsf_telem_tof_v1.18.0.patch`: PASS.
  - `python3 -W default real/firmware/px4_kakuteh7/test_crsf_baro_wire.py` (2 repeats): **8/8 PASS x 2** (`0.543 / 0.545 s`, `0` warnings) — includes compiling and running PX4's real `crsf.cpp`, `common_rc.cpp`, and `crsf_telemetry.cpp` on host, replaying `test_data/crsf_rc_channels.txt` through `crsf_parse()`, verifying all 38 Flight Mode wire frames, reconnect `.copy()` re-send, battery negative-current clamp, GPS `+1,000 m` altitude fix, and EdgeTX `0x09` decoding.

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
   - Confirm ELRS Lua script `Telem Ratio` is non-Off (e.g. `1:8` or `1:16` at `250 Hz` packet rate).
   - Run **`Discover new`** (delete stale sensors first if migrating from an older discovery).
   - Expected sensors:
     - Link (from ELRS RX): `1RSS`, `2RSS`, `RQly`, `RSNR`, `RFMD`, `TPWR`, `TRSS`, `TQly`, `TSNR`
     - Battery (`0x08`): `RxBt` (`~15–16.8 V`), `Curr` (`>= 0.0 A`), `Capa` (`mAh`), `Bat%`
     - Attitude (`0x1E`): `Ptch`, `Roll`, `Yaw`
     - Flight Mode (`0x21`): `FM` (`DIS:Hold` at boot; flip `SB` -> `DIS:Land`, `DIS:Pos`, `DIS:Takeoff`)
     - Baro/ToF (`0x09`): **`Alt`** (ID `09`, `0.1 m` resolution — shows `~0.20 m` on landing legs; if GPS is attached and a second `Alt` appears under ID `02`, keep ID `09` as `Alt` and rename/delete GPS `02` sub `4`) and **`VSpd`** (`0.00 m/s` at rest).
   - **Hand-lift check**: lift drone smoothly by `~0.8 m` and lower -> confirm `Alt` climbs to `~1.0 m` and `VSpd` goes positive up / negative down.
   - **Reconnect check**: power-cycle the Pocket (leave FC powered) -> verify `RxBt`, `FM`, `Alt`, and `VSpd` repopulate within `~1 s` without flipping any switch.
   - **Telemetry screen check**: open `SCRIPTS/TELEMETRY/drone.lua` and confirm top bar fits `DIS:Takeoff` / `Position` cleanly with live `Alt`, `VSpd`, `RxBt`.

---

## 6. Rollback

No FC parameters are modified by this firmware change, and the ArduPilot bootloader is never touched. To roll back:
- Flash the previous pre-CRSF v1.18.0 `.px4` image (`px4_v1.18.0_kakuteh7_port12_local_tko_3motfix_bdshotfd_ihdg_gcc10_20261211.px4`), **or**
- Reverse-apply the patch (`git -C ~/src/px4_v118_test apply -R real/firmware/px4_kakuteh7/crsf_telem_tof_v1.18.0.patch`) and rebuild `holybro_kakuteh7_default`.

---

## 7. Not Verified Yet

- Not flashed onto the physical Kakute H7 v1.5 FC.
- No live UART4 (`PD1` / T4) wire capture with the BetaFPV ELRS Lite V1.2 receiver.
- No live RadioMaster Pocket (EdgeTX v2.12.6) `Discover new` or `SCRIPTS/TELEMETRY/drone.lua` display check.
- No live link-reconnect or in-flight telemetry rate / CPU delta check on hardware.
