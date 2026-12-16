#!/usr/bin/env python3
"""Standalone verifier for PX4 v1.18 Kakute H7 CRSF telemetry upgrades.

Verifies:
1. CRSF 0x09 (CRSF_FRAMETYPE_BARO_ALTITUDE) wire encoding & EdgeTX v2.12.6
   crossfire.cpp (BARO_ALT_ID = 0x09) byte-exact decoding:
   - Sync 0xC8, Len 0x06, Type 0x09, 4-byte payload, CRC8-DVB-S2 (poly 0xD5)
   - Bytes 0-1 (big-endian uint16, bit 15 == 0): lround(alt_m * 10) + 10000
   - Bytes 2-3 (big-endian int16, signed): vertical speed [cm/s], positive up
2. Clean incremental patch & C++ source audit on crsf_telem_tof_v1.18.0.patch
   (and ~/src/px4_v118_test if present):
   - BOARD_SUPPORTS_RC_SERIAL_PORT_OUTPUT enabled in Kakute H7 board_config.h
   - All armed and disarmed Flight Mode labels <= 12 chars, distinct, DIS: prefix
   - .copy() + timestamp == 0 guards on battery_status, vehicle_attitude,
     vehicle_status, vehicle_local_position
   - Priority-paced scheduler intervals (10 ms pacing, 50 ms baro/att, 200 ms bat,
     500 ms FM heartbeat & GPS)
   - send_gps() altitude uses + 1000.0 offset
3. Host C++ execution tests (when ~/src/px4_v118_test and g++ exist):
   - Compiles the real PX4 src/lib/rc/crsf.cpp + common_rc.cpp and replays
     test_data/crsf_rc_channels.txt through crsf_parse() (RCTest::crsfTest).
   - Compiles the real PX4 src/drivers/rc_input/crsf_telemetry.cpp against tiny
     mock uORB stubs and verifies:
     a) Priority-paced scheduler rates over 10 s at 250 Hz (4 ms) & 100 Hz (10 ms)
        ticks: Baro/ToF ~20 Hz, Attitude ~20 Hz, Battery ~5 Hz, FM ~2 Hz steady,
        GPS 0 Hz when absent and ~2 Hz when updating, total UART4 TX < 500 B/s.
     b) Strict >= 10 ms inter-frame gap; zero slot waste when GPS is absent.
     c) Immediate Flight Mode preempt (< 10 ms) on nav_state / arming_state change.
     d) ELRS link-reconnect resilience (all 4 non-GPS frames resend <= 40 ms via
        .copy() with zero new uORB updates).
     e) All 38 armed/disarmed Flight Mode wire frames, battery negative-current
        clamping, GPS +1000 m altitude fix, and ToF/z-fallback 0x09 frames decoded
        by EdgeTX.
"""

import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Optional, Tuple


PATCH_PATH = Path(__file__).resolve().parent / "crsf_telem_tof_v1.18.0.patch"
PX4_TREE = Path(os.environ.get("PX4_V118_TREE", str(Path.home() / "src" / "px4_v118_test")))
FLASH_CAP_BYTES = 1_703_936


def crc8_dvb_s2(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0xD5) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def c_lroundf(x: float) -> int:
    """Match C99 lroundf(): round halfway cases away from zero."""
    return int(math.floor(x + 0.5)) if x >= 0.0 else int(math.ceil(x - 0.5))


def build_baro_frame(altitude_packed: int, vertical_speed_cms: int) -> bytes:
    header_type_payload = struct.pack(">BBBHh", 0xC8, 0x06, 0x09, altitude_packed, vertical_speed_cms)
    crc = crc8_dvb_s2(header_type_payload[2:])
    return header_type_payload + bytes([crc])


def encode_baro_altitude_from_local_pos(
    dist_bottom_valid: bool,
    dist_bottom: float,
    z_valid: bool,
    z: float,
    v_z_valid: bool,
    vz: float,
) -> Optional[bytes]:
    """Reference model matching CRSFTelemetry::send_baro_altitude() + crsf.cpp."""
    if dist_bottom_valid and math.isfinite(dist_bottom):
        alt_m = max(0.0, min(50.0, dist_bottom))
    elif z_valid and math.isfinite(z):
        alt_m = max(-1000.0, min(2276.0, -z))
    else:
        return None

    alt_dm = c_lroundf(alt_m * 10.0)
    alt_packed = max(0, min(32767, alt_dm + 10000))

    vspd_cms = 0
    if v_z_valid and math.isfinite(vz):
        vz_up_cms = max(-32767.0, min(32767.0, -vz * 100.0))
        vspd_cms = c_lroundf(vz_up_cms)

    return build_baro_frame(alt_packed, vspd_cms)


def edgetx_decode_baro_frame(frame: bytes) -> Tuple[float, Optional[float]]:
    """Exact EdgeTX v2.12.6 radio/src/telemetry/crossfire.cpp BARO_ALT_ID (0x09) decoder.

    Returns (alt_m, vspd_m_s_or_None).
    """
    assert len(frame) >= 6, f"frame too short: {len(frame)}"
    sync, crsf_len, frame_type = frame[0], frame[1], frame[2]
    assert sync == 0xC8, f"unexpected sync 0x{sync:02X}"
    assert crsf_len + 2 == len(frame), f"length mismatch: len byte {crsf_len}, total {len(frame)}"
    assert frame_type == 0x09, f"unexpected type 0x{frame_type:02X}"
    expected_crc = crc8_dvb_s2(frame[2:-1])
    assert frame[-1] == expected_crc, f"CRC mismatch: got 0x{frame[-1]:02X}, expected 0x{expected_crc:02X}"

    raw_alt = struct.unpack(">H", frame[3:5])[0]
    if raw_alt & 0x8000:
        alt_cm = (raw_alt & ~0x8000) * 100
    else:
        alt_cm = (raw_alt - 10000) * 10
    alt_m = alt_cm / 100.0

    vspd_m_s = None
    if crsf_len > 5:
        vspd_cms = struct.unpack(">h", frame[5:7])[0]
        vspd_m_s = vspd_cms / 100.0

    return alt_m, vspd_m_s


def decode_flight_mode_frame(frame: bytes) -> str:
    assert len(frame) >= 5
    assert frame[0] == 0xC8
    assert frame[1] + 2 == len(frame)
    assert frame[2] == 0x21
    assert frame[-1] == crc8_dvb_s2(frame[2:-1])
    assert frame[-2] == 0x00, "Flight mode payload must be NUL-terminated"
    return frame[3:-2].decode("ascii")


class TestCrsfBaroWireSpec(unittest.TestCase):
    def test_crc8_dvb_s2_vectors(self):
        self.assertEqual(crc8_dvb_s2(b""), 0x00)
        self.assertEqual(crc8_dvb_s2(b"\x00"), 0x00)
        self.assertEqual(crc8_dvb_s2(b"\x01"), 0xD5)
        frame = build_baro_frame(10000, 0)
        self.assertEqual(frame, bytes([0xC8, 0x06, 0x09, 0x27, 0x10, 0x00, 0x00, 0xB3]))
        self.assertEqual(build_baro_frame(10013, -48), bytes([0xC8, 0x06, 0x09, 0x27, 0x1D, 0xFF, 0xD0, 0xFD]))
        self.assertEqual(build_baro_frame(10500, 32767), bytes([0xC8, 0x06, 0x09, 0x29, 0x04, 0x7F, 0xFF, 0xEF]))

    def test_tof_altitude_and_vspd_roundtrip(self):
        cases = [
            (0.00, 0.00, 10000, 0.00, 0.00),
            (0.18, 0.00, 10002, 0.20, 0.00),
            (1.20, -0.35, 10012, 1.20, +0.35),
            (1.25, +0.48, 10013, 1.30, -0.48),
            (1.44, -1.234, 10014, 1.40, +1.23),
            (50.00, 0.00, 10500, 50.00, 0.00),
            (-0.50, 0.00, 10000, 0.00, 0.00),
            (99.90, 0.00, 10500, 50.00, 0.00),
            (1.00, -500.0, 10010, 1.00, +327.67),
            (1.00, +500.0, 10010, 1.00, -327.67),
        ]
        for dist_bottom, vz, exp_packed, exp_alt_m, exp_vspd in cases:
            frame = encode_baro_altitude_from_local_pos(
                dist_bottom_valid=True,
                dist_bottom=dist_bottom,
                z_valid=True,
                z=-99.0,
                v_z_valid=True,
                vz=vz,
            )
            self.assertIsNotNone(frame)
            self.assertEqual(len(frame), 8)
            raw_alt = struct.unpack(">H", frame[3:5])[0]
            self.assertEqual(raw_alt, exp_packed)
            self.assertEqual(raw_alt & 0x8000, 0, "bit 15 must be 0 in decimeter mode")
            alt_m, vspd_m_s = edgetx_decode_baro_frame(frame)
            self.assertAlmostEqual(alt_m, exp_alt_m, places=2)
            self.assertAlmostEqual(vspd_m_s, exp_vspd, places=2)

    def test_z_fallback_and_invalid_guards(self):
        for z_ned, exp_packed, exp_alt_m in [
            (0.0, 10000, 0.0),
            (-1.26, 10013, 1.3),
            (+1.50, 9985, -1.5),
            (+1000.0, 0, -1000.0),
            (+1500.0, 0, -1000.0),
            (-2276.0, 32760, 2276.0),
            (-5000.0, 32760, 2276.0),
        ]:
            frame = encode_baro_altitude_from_local_pos(
                dist_bottom_valid=False,
                dist_bottom=1.23,
                z_valid=True,
                z=z_ned,
                v_z_valid=False,
                vz=-2.5,
            )
            self.assertIsNotNone(frame)
            raw_alt = struct.unpack(">H", frame[3:5])[0]
            self.assertEqual(raw_alt, exp_packed)
            self.assertEqual(raw_alt & 0x8000, 0)
            alt_m, vspd_m_s = edgetx_decode_baro_frame(frame)
            self.assertAlmostEqual(alt_m, exp_alt_m, places=2)
            self.assertEqual(vspd_m_s, 0.0)

        self.assertIsNone(
            encode_baro_altitude_from_local_pos(False, 0.0, False, 0.0, True, 0.0)
        )
        frame_nan = encode_baro_altitude_from_local_pos(
            True, float("nan"), True, -2.0, True, float("nan")
        )
        self.assertIsNotNone(frame_nan)
        alt_m, vspd_m_s = edgetx_decode_baro_frame(frame_nan)
        self.assertAlmostEqual(alt_m, 2.0, places=2)
        self.assertEqual(vspd_m_s, 0.0)


class TestPatchAndSourceAudit(unittest.TestCase):
    def _read_crsf_telemetry_cpp(self) -> str:
        src = PX4_TREE / "src/drivers/rc_input/crsf_telemetry.cpp"
        if src.is_file():
            return src.read_text()
        self.assertTrue(PATCH_PATH.is_file(), f"Missing patch {PATCH_PATH}")
        return PATCH_PATH.read_text()

    def test_patch_exists_and_scoped_to_crsf_files(self):
        self.assertTrue(PATCH_PATH.is_file(), f"Patch missing: {PATCH_PATH}")
        patch_text = PATCH_PATH.read_text()
        touched = re.findall(r"^diff --git a/(\S+) b/(\S+)$", patch_text, re.MULTILINE)
        self.assertEqual(len(touched), 5)
        allowed = {
            "boards/holybro/kakuteh7/src/board_config.h",
            "src/lib/rc/crsf.h",
            "src/lib/rc/crsf.cpp",
            "src/drivers/rc_input/crsf_telemetry.h",
            "src/drivers/rc_input/crsf_telemetry.cpp",
        }
        for a_path, b_path in touched:
            self.assertEqual(a_path, b_path)
            self.assertIn(a_path, allowed, f"Unexpected file in CRSF patch: {a_path}")
        self.assertIn("+#define BOARD_SUPPORTS_RC_SERIAL_PORT_OUTPUT", patch_text)
        for token in (
            "MIN_FRAME_INTERVAL{10_ms}",
            "BARO_INTERVAL{50_ms}",
            "ATTITUDE_INTERVAL{50_ms}",
            "BATTERY_INTERVAL{200_ms}",
            "FM_HEARTBEAT{500_ms}",
            "GPS_INTERVAL{500_ms}",
        ):
            self.assertIn(token, patch_text, f"Missing scheduler constant {token} in patch")

    def test_flight_mode_labels_lengths_and_distinctness(self):
        text = self._read_crsf_telemetry_cpp()
        pairs = re.findall(r'armed \? "([^"]+)" : "([^"]+)"', text)
        self.assertEqual(len(pairs), 19, "Expected default + 18 nav_state armed/disarmed pairs")

        armed_labels = set()
        disarmed_labels = set()
        for armed_s, dis_s in pairs:
            self.assertLessEqual(len(armed_s), 12, f"Armed label > 12 chars: {armed_s!r}")
            self.assertLessEqual(len(dis_s), 12, f"Disarmed label > 12 chars: {dis_s!r}")
            self.assertFalse(armed_s.startswith("DIS:"), f"Armed label has DIS: {armed_s!r}")
            self.assertTrue(dis_s.startswith("DIS:"), f"Disarmed label missing DIS: {dis_s!r}")
            armed_labels.add(armed_s)
            disarmed_labels.add(dis_s)

        required_armed = {
            "Takeoff", "Hold", "Land", "PrecLand", "Descend",
            "Position", "Altitude", "Manual", "Stabilized",
            "Return", "Mission", "Offboard", "Terminate",
        }
        self.assertTrue(
            required_armed.issubset(armed_labels),
            f"Missing required armed labels: {required_armed - armed_labels}",
        )
        self.assertEqual(len(armed_labels), len(pairs), "Duplicate armed flight-mode label found")
        self.assertEqual(len(disarmed_labels), len(pairs), "Duplicate disarmed flight-mode label found")

    def test_copy_and_gps_altitude_fixes_present(self):
        text = self._read_crsf_telemetry_cpp()
        self.assertIn("_battery_status_sub.copy(&battery_status)", text)
        self.assertIn("battery_status.timestamp == 0", text)
        self.assertIn("_vehicle_attitude_sub.copy(&vehicle_attitude)", text)
        self.assertIn("vehicle_attitude.timestamp == 0", text)
        self.assertIn("_vehicle_status_sub.copy(&vehicle_status)", text)
        self.assertIn("vehicle_status.timestamp != 0", text)
        self.assertIn("_vehicle_local_position_sub.copy(&local_pos)", text)
        self.assertIn("local_pos.timestamp == 0", text)
        self.assertIn("altitude_msl_m + 1000.0", text)
        self.assertNotIn("altitude_msl_m + 1.0", text)


class TestRealPx4CppCompilationAndExecution(unittest.TestCase):
    """Compile and execute the real PX4 crsf.cpp + crsf_telemetry.cpp on the host."""

    def _write_common_stubs(self, root: Path):
        for d in [
            "drivers",
            "px4_platform_common",
            "uORB/topics",
            "matrix",
            "mathlib",
            "lib/rc",
        ]:
            (root / d).mkdir(parents=True, exist_ok=True)

        (root / "drivers/drv_hrt.h").write_text(
            "#pragma once\n"
            "#include <cstdint>\n"
            "using hrt_abstime = uint64_t;\n"
            "namespace time_literals {\n"
            "constexpr hrt_abstime operator\"\"_us(unsigned long long us) { return us; }\n"
            "constexpr hrt_abstime operator\"\"_ms(unsigned long long ms) { return ms * 1000ULL; }\n"
            "constexpr hrt_abstime operator\"\"_s(unsigned long long s) { return s * 1000000ULL; }\n"
            "}\n"
        )
        (root / "px4_platform_common/px4_config.h").write_text("#pragma once\n")
        (root / "px4_platform_common/defines.h").write_text(
            "#pragma once\n"
            "#include <cmath>\n"
            "#ifdef __cplusplus\n"
            '#define __BEGIN_DECLS extern "C" {\n'
            "#define __END_DECLS }\n"
            "#else\n"
            "#define __BEGIN_DECLS\n"
            "#define __END_DECLS\n"
            "#endif\n"
            "#define __EXPORT\n"
            "#define PX4_ISFINITE(x) std::isfinite(x)\n"
        )
        (root / "mathlib/mathlib.h").write_text(
            "#pragma once\n"
            "#include <cmath>\n"
            "namespace math {\n"
            "template<typename T> constexpr T constrain(T val, T min_val, T max_val) {\n"
            "    return (val < min_val) ? min_val : ((val > max_val) ? max_val : val);\n"
            "}\n"
            "inline float degrees(float rad) { return rad * (180.0f / 3.14159265358979323846f); }\n"
            "}\n"
        )
        (root / "matrix/math.hpp").write_text(
            "#pragma once\n"
            "namespace matrix {\n"
            "struct Quatf { float q[4]; Quatf(const float a[4]) { for (int i=0;i<4;++i) q[i]=a[i]; } };\n"
            "struct Eulerf {\n"
            "    float e[3]{0.f, 0.f, 0.f};\n"
            "    Eulerf(const Quatf &q) { e[0] = q.q[1]; e[1] = q.q[2]; e[2] = q.q[3]; }\n"
            "    float operator()(int i) const { return e[i]; }\n"
            "};\n"
            "}\n"
        )
        (root / "lib/rc/crsf.h").write_text(f'#include "{PX4_TREE / "src/lib/rc/crsf.h"}"\n')

        (root / "uORB/topics/battery_status.h").write_text(
            "#pragma once\n#include <cstdint>\n"
            "struct battery_status_s {\n"
            "    uint64_t timestamp{0};\n"
            "    float voltage_v{0.f};\n"
            "    float current_a{0.f};\n"
            "    float discharged_mah{0.f};\n"
            "    float remaining{0.f};\n"
            "};\n"
        )
        (root / "uORB/topics/sensor_gps.h").write_text(
            "#pragma once\n#include <cstdint>\n"
            "struct sensor_gps_s {\n"
            "    uint64_t timestamp{0};\n"
            "    double latitude_deg{0.0};\n"
            "    double longitude_deg{0.0};\n"
            "    double altitude_msl_m{0.0};\n"
            "    float vel_m_s{0.f};\n"
            "    float vel_d_m_s{0.f};\n"
            "    float cog_rad{0.f};\n"
            "    uint8_t satellites_used{0};\n"
            "};\n"
        )
        (root / "uORB/topics/vehicle_attitude.h").write_text(
            "#pragma once\n#include <cstdint>\n"
            "struct vehicle_attitude_s { uint64_t timestamp{0}; float q[4]{1.f,0.f,0.f,0.f}; };\n"
        )
        (root / "uORB/topics/vehicle_local_position.h").write_text(
            "#pragma once\n#include <cstdint>\n"
            "struct vehicle_local_position_s {\n"
            "    uint64_t timestamp{0};\n"
            "    bool z_valid{false};\n"
            "    bool v_z_valid{false};\n"
            "    float z{0.f};\n"
            "    float vz{0.f};\n"
            "    bool dist_bottom_valid{false};\n"
            "    float dist_bottom{0.f};\n"
            "};\n"
        )
        (root / "uORB/topics/vehicle_status.h").write_text(
            "#pragma once\n#include <cstdint>\n"
            "struct vehicle_status_s {\n"
            "    uint64_t timestamp{0};\n"
            "    uint8_t arming_state{0};\n"
            "    uint8_t nav_state{0};\n"
            "    static constexpr uint8_t ARMING_STATE_DISARMED = 1;\n"
            "    static constexpr uint8_t ARMING_STATE_ARMED = 2;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_MANUAL = 0;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_ALTCTL = 1;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_POSCTL = 2;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_AUTO_MISSION = 3;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_AUTO_LOITER = 4;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_AUTO_RTL = 5;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_POSITION_SLOW = 6;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_ALTITUDE_CRUISE = 8;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_ACRO = 10;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_DESCEND = 12;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_TERMINATION = 13;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_OFFBOARD = 14;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_STAB = 15;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_AUTO_TAKEOFF = 17;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_AUTO_LAND = 18;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_AUTO_FOLLOW_TARGET = 19;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_AUTO_PRECLAND = 20;\n"
            "    static constexpr uint8_t NAVIGATION_STATE_ORBIT = 21;\n"
            "};\n"
        )
        (root / "uORB/Subscription.hpp").write_text(
            "#pragma once\n"
            "#include <cstring>\n"
            "#include <uORB/topics/battery_status.h>\n"
            "#include <uORB/topics/sensor_gps.h>\n"
            "#include <uORB/topics/vehicle_attitude.h>\n"
            "#include <uORB/topics/vehicle_local_position.h>\n"
            "#include <uORB/topics/vehicle_status.h>\n"
            "enum class MockOrbId { vehicle_gps_position, battery_status, vehicle_attitude, vehicle_status, vehicle_local_position };\n"
            "#define ORB_ID(name) MockOrbId::name\n"
            "struct MockBus {\n"
            "    battery_status_s bat{}; bool bat_upd{false};\n"
            "    sensor_gps_s gps{}; bool gps_upd{false};\n"
            "    vehicle_attitude_s att{}; bool att_upd{false};\n"
            "    vehicle_status_s vs{}; bool vs_upd{false};\n"
            "    vehicle_local_position_s lp{}; bool lp_upd{false};\n"
            "};\n"
            "extern MockBus g_bus;\n"
            "namespace uORB {\n"
            "class Subscription {\n"
            "public:\n"
            "    explicit Subscription(MockOrbId id) : _id(id) {}\n"
            "    bool copy(battery_status_s *dst) { *dst = g_bus.bat; g_bus.bat_upd = false; return true; }\n"
            "    bool update(battery_status_s *dst) { if (!g_bus.bat_upd) return false; return copy(dst); }\n"
            "    bool copy(sensor_gps_s *dst) { *dst = g_bus.gps; g_bus.gps_upd = false; return true; }\n"
            "    bool update(sensor_gps_s *dst) { if (!g_bus.gps_upd) return false; return copy(dst); }\n"
            "    bool copy(vehicle_attitude_s *dst) { *dst = g_bus.att; g_bus.att_upd = false; return true; }\n"
            "    bool update(vehicle_attitude_s *dst) { if (!g_bus.att_upd) return false; return copy(dst); }\n"
            "    bool copy(vehicle_status_s *dst) { *dst = g_bus.vs; g_bus.vs_upd = false; return true; }\n"
            "    bool update(vehicle_status_s *dst) { if (!g_bus.vs_upd) return false; return copy(dst); }\n"
            "    bool copy(vehicle_local_position_s *dst) { *dst = g_bus.lp; g_bus.lp_upd = false; return true; }\n"
            "    bool update(vehicle_local_position_s *dst) { if (!g_bus.lp_upd) return false; return copy(dst); }\n"
            "private:\n"
            "    MockOrbId _id;\n"
            "};\n"
            "}\n"
        )

    @unittest.skipUnless(
        (PX4_TREE / "src/lib/rc/crsf.cpp").is_file()
        and (PX4_TREE / "src/drivers/rc_input/crsf_telemetry.cpp").is_file()
        and shutil.which("g++"),
        "PX4 v1.18 tree or host g++ not available",
    )
    def test_real_crsf_and_priority_scheduler_cpp(self):
        with tempfile.TemporaryDirectory(prefix="crsf_full_test_") as tmp:
            tmp_path = Path(tmp)
            self._write_common_stubs(tmp_path)
            rc_data_path = PX4_TREE / "test_data/crsf_rc_channels.txt"
            (tmp_path / "harness.cpp").write_text(
                '#include <cstdio>\n'
                '#include <cstdlib>\n'
                '#include <cstring>\n'
                '#include <cmath>\n'
                '#include <cinttypes>\n'
                '#include <initializer_list>\n'
                '#include <fcntl.h>\n'
                '#include <unistd.h>\n'
                '#include "crsf.h"\n'
                '#include "crsf_telemetry.h"\n'
                'MockBus g_bus{};\n'
                'static ssize_t read_frame(int rfd, uint8_t *buf, size_t cap) {\n'
                '    ssize_t n = read(rfd, buf, cap);\n'
                '    return n > 0 ? n : 0;\n'
                '}\n'
                'static void print_hex(const char *tag, const uint8_t *buf, ssize_t n) {\n'
                '    printf("%s:", tag);\n'
                '    for (ssize_t i = 0; i < n; ++i) printf("%02x", buf[i]);\n'
                '    printf("\\n");\n'
                '}\n'
                'static int run_crsf_parse_test(const char *filepath) {\n'
                '    FILE *fp = fopen(filepath, "rt");\n'
                '    if (!fp) return 10;\n'
                '    char line[512];\n'
                '    bool has_decoded = false;\n'
                '    uint16_t rc_values[16]{}; uint16_t num_values = 0;\n'
                '    int frames_ok = 0;\n'
                '    while (fgets(line, sizeof(line), fp)) {\n'
                '        if (strncmp(line, "INPUT ", 6) == 0) {\n'
                '            const char *p = line + 6; uint8_t frame[300]; int flen = 0, off = 0, num = 0;\n'
                '            while (sscanf(p, "%x, %n", &num, &off) > 0) { frame[flen++] = num; p += off; }\n'
                '            if (crsf_parse(0, frame, flen, rc_values, &num_values, 16)) has_decoded = true;\n'
                '        } else if (strncmp(line, "DECODED ", 8) == 0) {\n'
                '            if (!has_decoded) { fclose(fp); return 11; }\n'
                '            const char *p = line + 8; int off = 0, exp = 0, ch = 0;\n'
                '            while (sscanf(p, "%x, %n", &exp, &off) > 0) {\n'
                '                if (abs(exp - (int)rc_values[ch]) > 10) { fclose(fp); return 12; }\n'
                '                p += off; ++ch;\n'
                '            }\n'
                '            if (ch != num_values) { fclose(fp); return 13; }\n'
                '            has_decoded = false; ++frames_ok;\n'
                '        }\n'
                '    }\n'
                '    fclose(fp);\n'
                '    printf("parse_ok:%d\\n", frames_ok);\n'
                '    return frames_ok > 0 ? 0 : 14;\n'
                '}\n'
                'int main(int argc, char **argv) {\n'
                '    if (argc > 1) {\n'
                '        int pr = run_crsf_parse_test(argv[1]);\n'
                '        if (pr != 0) return pr;\n'
                '    }\n'
                '    int fds[2];\n'
                '    if (pipe(fds) != 0) return 1;\n'
                '    fcntl(fds[0], F_SETFL, O_NONBLOCK);\n'
                '    uint8_t buf[128];\n'
                '\n'
                '    // === PART A: Pre-init guard, priority boot burst, wire frames, GPS absent ===\n'
                '    {\n'
                '        CRSFTelemetry telem(fds[1]);\n'
                '        hrt_abstime t = 1000000;\n'
                '        for (int i = 0; i < 10; ++i) { t += 15000; if (telem.update(t)) return 15; }\n'
                '        print_hex("pre_init", buf, read_frame(fds[0], buf, sizeof(buf)));\n'
                '\n'
                '        // Populate all 5 topics (negative current_a from real log17)\n'
                '        g_bus.bat = {1000, 15.36f, -3.345f, 556.75f, 0.671f}; g_bus.bat_upd = true;\n'
                '        g_bus.gps = {1000, 10.762622, 106.660172, 15.0, 3.5f, 9.9f, 1.5707964f, 12}; g_bus.gps_upd = true;\n'
                '        g_bus.att = {1000, {1.f, 0.1f, -0.2f, 0.3f}}; g_bus.att_upd = true;\n'
                '        g_bus.vs  = {1000, vehicle_status_s::ARMING_STATE_DISARMED, vehicle_status_s::NAVIGATION_STATE_AUTO_TAKEOFF}; g_bus.vs_upd = true;\n'
                '        g_bus.lp  = {1000, true, true, -9.9f, 0.48f, true, 1.25f}; g_bus.lp_upd = true;\n'
                '\n'
                '        // Priority order on initial burst at exact 10 ms pacing: FM -> Baro -> Att -> Bat -> GPS\n'
                '        const char *init_tags[5] = {"init_0_fm", "init_1_baro", "init_2_att", "init_3_bat", "init_4_gps"};\n'
                '        for (int i = 0; i < 5; ++i) {\n'
                '            if (i > 0) {\n'
                '                // 9.999 ms must NOT transmit\n'
                '                if (telem.update(t + 9999)) return 20 + i;\n'
                '                t += 10000;\n'
                '            }\n'
                '            if (!telem.update(t)) return 30 + i;\n'
                '            print_hex(init_tags[i], buf, read_frame(fds[0], buf, sizeof(buf)));\n'
                '        }\n'
                '\n'
                '        // z-fallback check: wait 50 ms so Baro is due\n'
                '        g_bus.lp = {2000, true, false, -2.35f, -1.5f, false, 9.99f};\n'
                '        t += 50000;\n'
                '        if (!telem.update(t)) return 36;\n'
                '        print_hex("z_fallback", buf, read_frame(fds[0], buf, sizeof(buf)));\n'
                '\n'
                '        // Test ALL 19 nav_state x {DISARMED, ARMED} = 38 immediate FM preempt frames!\n'
                '        const uint8_t states[] = {0,1,2,3,4,5,6,8,10,12,13,14,15,17,18,19,20,21,31};\n'
                '        for (uint8_t ns : states) {\n'
                '            for (uint8_t arm : {vehicle_status_s::ARMING_STATE_DISARMED, vehicle_status_s::ARMING_STATE_ARMED}) {\n'
                '                g_bus.vs = {3000, arm, ns};\n'
                '                t += 10000;\n'
                '                if (!telem.update(t)) return 40;\n'
                '                ssize_t n = read_frame(fds[0], buf, sizeof(buf));\n'
                '                char tag[32]; snprintf(tag, sizeof(tag), "fm_%u_%u", ns, arm);\n'
                '                print_hex(tag, buf, n);\n'
                '            }\n'
                '        }\n'
                '    }\n'
                '\n'
                '    // === PART B: 10 s steady-state @ 250 Hz (4 ms RCInput ticks), GPS absent ===\n'
                '    {\n'
                '        g_bus.bat = {1000, 15.5f, 12.0f, 300.f, 0.80f}; g_bus.bat_upd = false;\n'
                '        g_bus.gps = {0}; g_bus.gps_upd = false;\n'
                '        g_bus.att = {1000, {1.f, 0.05f, -0.05f, 0.1f}}; g_bus.att_upd = false;\n'
                '        g_bus.vs  = {1000, vehicle_status_s::ARMING_STATE_ARMED, vehicle_status_s::NAVIGATION_STATE_POSCTL}; g_bus.vs_upd = false;\n'
                '        g_bus.lp  = {1000, true, true, -1.2f, 0.0f, true, 1.20f}; g_bus.lp_upd = false;\n'
                '        CRSFTelemetry telem(fds[1]);\n'
                '        // Warm up 1 s first\n'
                '        hrt_abstime t = 1000000;\n'
                '        for (int k = 0; k < 250; ++k) { telem.update(t); read_frame(fds[0], buf, sizeof(buf)); t += 4000; }\n'
                '        int cnt_baro = 0, cnt_att = 0, cnt_bat = 0, cnt_fm = 0, cnt_gps = 0;\n'
                '        int total_bytes = 0;\n'
                '        hrt_abstime prev_tx = 0, min_gap = UINT64_MAX;\n'
                '        for (int k = 0; k < 2500; ++k) { // 10.0 s at 4 ms ticks\n'
                '            if (telem.update(t)) {\n'
                '                ssize_t n = read_frame(fds[0], buf, sizeof(buf));\n'
                '                if (n < 4) return 50;\n'
                '                total_bytes += (int)n;\n'
                '                if (prev_tx != 0) {\n'
                '                    hrt_abstime gap = t - prev_tx;\n'
                '                    if (gap < min_gap) min_gap = gap;\n'
                '                }\n'
                '                prev_tx = t;\n'
                '                switch (buf[2]) {\n'
                '                case 0x09: ++cnt_baro; break;\n'
                '                case 0x1E: ++cnt_att; break;\n'
                '                case 0x08: ++cnt_bat; break;\n'
                '                case 0x21: ++cnt_fm; break;\n'
                '                case 0x02: ++cnt_gps; break;\n'
                '                default: return 51;\n'
                '                }\n'
                '            }\n'
                '            t += 4000;\n'
                '        }\n'
                '        printf("sched_250hz:%d,%d,%d,%d,%d,%d,%" PRIu64 "\\n",\n'
                '               cnt_baro, cnt_att, cnt_bat, cnt_fm, cnt_gps, total_bytes, min_gap);\n'
                '\n'
                '        // === PART C: Immediate mode/arm preempt latency (< 10 ms from change) ===\n'
                '        // Advance until any non-FM frame fires, then flip mode 2 ms later\n'
                '        while (!telem.update(t)) { t += 4000; }\n'
                '        read_frame(fds[0], buf, sizeof(buf));\n'
                '        hrt_abstime t_change = t + 2000; // 2 ms after previous TX\n'
                '        g_bus.vs.nav_state = vehicle_status_s::NAVIGATION_STATE_AUTO_LAND;\n'
                '        hrt_abstime t_fm_sent = 0;\n'
                '        for (hrt_abstime ts = t_change; ts <= t + 20000; ts += 2000) {\n'
                '            if (telem.update(ts)) {\n'
                '                ssize_t n = read_frame(fds[0], buf, sizeof(buf));\n'
                '                if (n > 3 && buf[2] == 0x21) { t_fm_sent = ts; break; }\n'
                '                else return 60; // FM MUST preempt everything else!\n'
                '            }\n'
                '        }\n'
                '        if (t_fm_sent == 0) return 61;\n'
                '        printf("preempt_lat_us:%" PRIu64 "\\n", t_fm_sent - t_change);\n'
                '\n'
                '        // === PART D: Zero slot waste when GPS absent ===\n'
                '        // Wait until GPS is due (>500 ms since start, never sent), Baro is 4 ms away\n'
                '        // Simulate clean instance: send FM+Baro+Att+Bat, then at +46 ms GPS is checked (absent -> false),\n'
                '        // and at +50 ms (+4 ms later!) Baro MUST fire immediately.\n'
                '        CRSFTelemetry t_nogps(fds[1]);\n'
                '        g_bus.gps_upd = false;\n'
                '        hrt_abstime tn = 5000000;\n'
                '        for (int i = 0; i < 4; ++i) { if (!t_nogps.update(tn)) return 65; read_frame(fds[0], buf, sizeof(buf)); tn += 10000; }\n'
                '        // Baro fired at 5010000 (due again at 5060000). At 5056000 only GPS is due (absent).\n'
                '        if (t_nogps.update(5056000)) return 66; // GPS absent -> must NOT send\n'
                '        // 4 ms later (5060000), Baro becomes due -> MUST fire despite GPS check 4 ms ago!\n'
                '        if (!t_nogps.update(5060000)) return 67;\n'
                '        ssize_t nb = read_frame(fds[0], buf, sizeof(buf));\n'
                '        if (nb < 3 || buf[2] != 0x09) return 68;\n'
                '        printf("gps_absent_no_waste:1\\n");\n'
                '\n'
                '        // === PART E: ELRS link-reconnect resilience (3 s silence, zero uORB updates) ===\n'
                '        t += 3000000;\n'
                '        int seen_mask = 0;\n'
                '        hrt_abstime t_reconn_start = t;\n'
                '        for (int k = 0; k < 15; ++k) { // 60 ms window at 4 ms ticks\n'
                '            if (telem.update(t)) {\n'
                '                ssize_t n = read_frame(fds[0], buf, sizeof(buf));\n'
                '                if (n > 2) {\n'
                '                    if (buf[2] == 0x09) seen_mask |= 1;\n'
                '                    if (buf[2] == 0x1E) seen_mask |= 2;\n'
                '                    if (buf[2] == 0x08) seen_mask |= 4;\n'
                '                    if (buf[2] == 0x21) seen_mask |= 8;\n'
                '                }\n'
                '            }\n'
                '            if (seen_mask == 15) break;\n'
                '            t += 4000;\n'
                '        }\n'
                '        printf("reconnect_mask_ms:%d,%" PRIu64 "\\n", seen_mask, (t - t_reconn_start) / 1000);\n'
                '    }\n'
                '\n'
                '    // === PART F: 5 s steady-state @ 100 Hz (10 ms ticks) WITH 10 Hz GPS updates ===\n'
                '    {\n'
                '        g_bus.gps = {1000, 10.76, 106.66, 15.0, 2.0f, 0.f, 0.f, 10}; g_bus.gps_upd = true;\n'
                '        CRSFTelemetry telem(fds[1]);\n'
                '        hrt_abstime t = 1000000;\n'
                '        for (int k = 0; k < 100; ++k) { if (k % 10 == 0) g_bus.gps_upd = true; telem.update(t); read_frame(fds[0], buf, sizeof(buf)); t += 10000; }\n'
                '        int cb = 0, ca = 0, cbat = 0, cfm = 0, cgps = 0, tot_b = 0;\n'
                '        for (int k = 0; k < 500; ++k) { // 5.0 s at 10 ms ticks\n'
                '            if (k % 10 == 0) g_bus.gps_upd = true;\n'
                '            if (telem.update(t)) {\n'
                '                ssize_t n = read_frame(fds[0], buf, sizeof(buf));\n'
                '                tot_b += (int)n;\n'
                '                if (buf[2] == 0x09) ++cb;\n'
                '                else if (buf[2] == 0x1E) ++ca;\n'
                '                else if (buf[2] == 0x08) ++cbat;\n'
                '                else if (buf[2] == 0x21) ++cfm;\n'
                '                else if (buf[2] == 0x02) ++cgps;\n'
                '            }\n'
                '            t += 10000;\n'
                '        }\n'
                '        printf("sched_100hz_gps:%d,%d,%d,%d,%d,%d\\n", cb, ca, cbat, cfm, cgps, tot_b);\n'
                '    }\n'
                '    close(fds[0]); close(fds[1]);\n'
                '    return 0;\n'
                '}\n'
            )
            exe = tmp_path / "crsf_full_harness"
            cmd = [
                "g++", "-std=c++14", "-Wall", "-Wextra",
                "-I", str(tmp_path),
                "-I", str(PX4_TREE / "src/lib/rc"),
                "-I", str(PX4_TREE / "src/drivers/rc_input"),
                str(tmp_path / "harness.cpp"),
                str(PX4_TREE / "src/lib/rc/crsf.cpp"),
                str(PX4_TREE / "src/lib/rc/common_rc.cpp"),
                str(PX4_TREE / "src/drivers/rc_input/crsf_telemetry.cpp"),
                "-o", str(exe),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"g++ failed:\n{res.stderr}")
            args = [str(exe)]
            if rc_data_path.is_file():
                args.append(str(rc_data_path))
            proc = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"harness failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

            out = {}
            for line in proc.stdout.strip().splitlines():
                k, v = line.split(":", 1)
                out[k] = v

            if rc_data_path.is_file():
                self.assertGreater(int(out["parse_ok"]), 0, "crsf_parse regression on crsf_rc_channels.txt")

            # Part A: pre-init guard & priority-ordered initial wire frames
            self.assertEqual(out["pre_init"], "")
            self.assertEqual(decode_flight_mode_frame(bytes.fromhex(out["init_0_fm"])), "DIS:Takeoff")

            baro1 = bytes.fromhex(out["init_1_baro"])
            self.assertEqual(baro1, build_baro_frame(10013, -48))
            self.assertEqual(edgetx_decode_baro_frame(baro1), (1.30, -0.48))

            att1 = bytes.fromhex(out["init_2_att"])
            self.assertEqual(len(att1), 10)
            self.assertEqual((att1[0], att1[1], att1[2]), (0xC8, 8, 0x1E))
            self.assertEqual(att1[-1], crc8_dvb_s2(att1[2:-1]))

            fb1 = bytes.fromhex(out["init_3_bat"])
            self.assertEqual(len(fb1), 12)
            self.assertEqual((fb1[0], fb1[1], fb1[2]), (0xC8, 10, 0x08))
            self.assertEqual(fb1[-1], crc8_dvb_s2(fb1[2:-1]))
            self.assertEqual(struct.unpack(">HH", fb1[3:7]), (154, 0))
            self.assertEqual(int.from_bytes(fb1[7:10], "big"), 557)
            self.assertEqual(fb1[10], 67)

            fg1 = bytes.fromhex(out["init_4_gps"])
            self.assertEqual(len(fg1), 19)
            self.assertEqual((fg1[0], fg1[1], fg1[2]), (0xC8, 17, 0x02))
            self.assertEqual(fg1[-1], crc8_dvb_s2(fg1[2:-1]))
            lat, lon, gspd, hdg, alt, sats = struct.unpack(">iiHHHB", fg1[3:18])
            self.assertEqual((lat, lon, gspd, hdg, alt, sats), (107626220, 1066601720, 126, 9000, 1015, 12))

            # z-fallback check
            zf = bytes.fromhex(out["z_fallback"])
            self.assertEqual(zf, build_baro_frame(10024, 0))
            self.assertEqual(edgetx_decode_baro_frame(zf), (2.40, 0.00))

            # All 38 Flight Mode wire frames
            expected_modes = {
                0: ("DIS:Man", "Manual"),
                1: ("DIS:Alt", "Altitude"),
                2: ("DIS:Pos", "Position"),
                3: ("DIS:Mission", "Mission"),
                4: ("DIS:Hold", "Hold"),
                5: ("DIS:Return", "Return"),
                6: ("DIS:PosSlw", "PosSlow"),
                8: ("DIS:AltCrs", "AltCruise"),
                10: ("DIS:Acro", "Acro"),
                12: ("DIS:Descend", "Descend"),
                13: ("DIS:Term", "Terminate"),
                14: ("DIS:Offbrd", "Offboard"),
                15: ("DIS:Stab", "Stabilized"),
                17: ("DIS:Takeoff", "Takeoff"),
                18: ("DIS:Land", "Land"),
                19: ("DIS:Follow", "Follow"),
                20: ("DIS:PrecLnd", "PrecLand"),
                21: ("DIS:Orbit", "Orbit"),
                31: ("DIS:Unknown", "Unknown"),
            }
            for ns, (exp_dis, exp_arm) in expected_modes.items():
                got_dis = decode_flight_mode_frame(bytes.fromhex(out[f"fm_{ns}_1"]))
                got_arm = decode_flight_mode_frame(bytes.fromhex(out[f"fm_{ns}_2"]))
                self.assertEqual(got_dis, exp_dis)
                self.assertEqual(got_arm, exp_arm)
                self.assertLessEqual(len(got_dis), 12)
                self.assertLessEqual(len(got_arm), 12)

            # Part B: 10 s steady-state @ 250 Hz (4 ms ticks), GPS absent
            cnt_baro, cnt_att, cnt_bat, cnt_fm, cnt_gps, tot_b, min_gap = [
                int(x) for x in out["sched_250hz"].split(",")
            ]
            # At 4 ms ticks: 50 ms rounds up to 52 ms (19.23 Hz -> ~192 frames / 10 s)
            self.assertTrue(185 <= cnt_baro <= 205, f"Baro rate out of range: {cnt_baro}/10s")
            self.assertTrue(185 <= cnt_att <= 205, f"Att rate out of range: {cnt_att}/10s")
            self.assertTrue(48 <= cnt_bat <= 52, f"Bat rate out of range: {cnt_bat}/10s")
            self.assertTrue(19 <= cnt_fm <= 21, f"FM heartbeat out of range: {cnt_fm}/10s")
            self.assertEqual(cnt_gps, 0, "GPS must send 0 frames when absent")
            self.assertGreaterEqual(min_gap, 10_000, f"Inter-frame gap < 10 ms: {min_gap} us")
            self.assertLess(tot_b / 10.0, 500.0, f"UART4 TX exceeded 500 B/s: {tot_b / 10.0:.1f} B/s")

            # Part C: Immediate mode/arm preempt (< 10 ms from change)
            preempt_lat_us = int(out["preempt_lat_us"])
            self.assertLess(preempt_lat_us, 10_000, f"FM preempt latency >= 10 ms: {preempt_lat_us} us")

            # Part D: Zero slot waste when GPS absent
            self.assertEqual(out["gps_absent_no_waste"], "1")

            # Part E: ELRS reconnect resilience (all 4 non-GPS types within <= 40 ms)
            mask, reconn_ms = [int(x) for x in out["reconnect_mask_ms"].split(",")]
            self.assertEqual(mask, 15, f"Not all 4 sensor types resent on reconnect: mask={mask}")
            self.assertLessEqual(reconn_ms, 40, f"Reconnect repopulation too slow: {reconn_ms} ms")

            # Part F: 5 s steady-state @ 100 Hz (10 ms ticks) WITH 10 Hz GPS updates
            cb, ca, cbat, cfm, cgps, tot_b_gps = [
                int(x) for x in out["sched_100hz_gps"].split(",")
            ]
            self.assertTrue(95 <= cb <= 102, f"100Hz Baro count out of range: {cb}/5s")
            self.assertTrue(95 <= ca <= 102, f"100Hz Att count out of range: {ca}/5s")
            self.assertTrue(24 <= cbat <= 26, f"100Hz Bat count out of range: {cbat}/5s")
            self.assertTrue(9 <= cfm <= 11, f"100Hz FM count out of range: {cfm}/5s")
            self.assertTrue(9 <= cgps <= 11, f"100Hz GPS count out of range: {cgps}/5s")
            self.assertLess(tot_b_gps / 5.0, 500.0, f"UART4 TX with GPS exceeded 500 B/s: {tot_b_gps / 5.0:.1f} B/s")

    @unittest.skipUnless(
        (PX4_TREE / "build/holybro_kakuteh7_default/holybro_kakuteh7_default.bin").is_file(),
        "Built holybro_kakuteh7_default.bin not present",
    )
    def test_built_bin_under_ardupilot_bootloader_cap(self):
        bin_path = PX4_TREE / "build/holybro_kakuteh7_default/holybro_kakuteh7_default.bin"
        size = bin_path.stat().st_size
        self.assertLess(size, FLASH_CAP_BYTES, f".bin {size} B >= cap {FLASH_CAP_BYTES} B")


if __name__ == "__main__":
    unittest.main(verbosity=2)
