#!/usr/bin/env python3
"""Check that a flight controller sees all its IMUs: IDs, chips, health, live data per IMU.

  python3 real/laptop/fc_imu_check.py [--port GLOB] [--seconds 5]

- Close QGroundControl / Mission Planner first: two programs on one USB serial port drop both
  links. The script refuses if the port is held (fuser).
- Default port glob matches both USB names seen here: usb-ArduPilot_* and usb-MicoAir_* (the
  MicoAir743v2 enumerates as usb-MicoAir_MicoAir743v2_0-if00 on 2026-11-25).
- Works on ArduPilot (INS_ACCn_ID / INS_GYRn_ID) and PX4 (CAL_ACCn_ID / CAL_GYROn_ID). On
  2026-11-25 the MicoAir743v2 answered as PX4 1.17.0: PX4 micoair_h743-v2 starts a BMI088 on SPI2
  and a BMI270 on SPI3 (boards/micoair/h743-v2/init/rc.board_sensors). The device
  ID is decoded to bus + chip (e.g. SPI bus 1, BMI088), so a missing or swapped IMU is obvious.
- PX4 writes CAL_ACCn_ID / CAL_GYROn_ID only during a QGC calibration, so a new IMU (e.g. the
  Kakute H7's I2C BMI088, 2026-11-25) shows "none" here until then; the live table still sees it.
- PX4 sends int32 params bit-cast into PARAM_VALUE's float (raw 50 reads as 7e-44); they are
  converted back here.
- Live check: RAW_IMU (PX4: SCALED_IMU), SCALED_IMU2, SCALED_IMU3 for --seconds. Keep the FC still and level:
  |acc| should be ~1000 mG and gyro std a few mrad/s on every IMU. An IMU that is detected but
  sends nothing, or reads 0, shows up here.
- SYS_STATUS present/enabled/healthy bits for ACCEL/GYRO and ACCEL2/GYRO2.
"""
import argparse
import glob
import math
import os
import statistics as st
import struct
import subprocess
import sys
import time

from pymavlink import mavutil

BUS = {0: "unknown", 1: "I2C", 2: "SPI", 3: "DroneCAN", 4: "SITL", 5: "MSP", 6: "serial"}
# ArduPilot AP_InertialSensor_Backend::DevTypes (PX4 uses its own table, printed as hex).
AP_DEV = {
    0x09: "BMI160", 0x10: "L3G4200D", 0x11: "LSM303D", 0x13: "MPU6000(acc)", 0x16: "MPU9250(acc)",
    0x17: "IIS328DQ", 0x18: "LSM9DS1(acc)", 0x21: "MPU6000(gyr)", 0x22: "L3GD20",
    0x24: "MPU9250(gyr)", 0x25: "I3G4250D", 0x26: "LSM9DS1(gyr)", 0x27: "ICM20789",
    0x28: "ICM20689", 0x29: "BMI055", 0x2A: "SITL", 0x2B: "BMI088", 0x2C: "ICM20948",
    0x2D: "ICM20648", 0x2E: "ICM20649", 0x2F: "ICM20602", 0x30: "ICM20601", 0x31: "ADIS1647x",
    0x32: "serial", 0x33: "ICM40609", 0x34: "ICM42688", 0x35: "ICM42605", 0x36: "ICM40605",
    0x37: "IIM42652", 0x38: "BMI270", 0x39: "BMI085", 0x3A: "ICM42670", 0x3B: "ICM45686",
    0x3C: "SCHA63T", 0x3D: "IIM42653",
}
# PX4 src/drivers/drv_sensor.h
PX4_DEV = {
    0x11: "LSM303D", 0x14: "SIM", 0x21: "MPU6000", 0x22: "L3GD20", 0x24: "MPU9250",
    0x25: "ICM20649", 0x26: "ICM42688P", 0x27: "ICM40609D", 0x28: "ICM20948", 0x29: "ICM42605",
    0x2A: "ICM42670P", 0x2B: "IIM42652", 0x2C: "IAM20680HP", 0x2D: "ICM42686P", 0x2E: "IIM42653",
    0x33: "MPU6050(acc)", 0x34: "ICM45686", 0x35: "MPU6050(gyr)", 0x36: "MPU6500",
    0x37: "BMI270", 0x38: "ICM20602", 0x3A: "ICM20608G", 0x3C: "ICM20689", 0x41: "BMI055(acc)",
    0x42: "BMI055(gyr)", 0x44: "LSM9DS1", 0x57: "ADIS16448", 0x58: "ADIS16470", 0x59: "ADIS16477",
    0x5A: "ADIS16507", 0x5B: "SCH16T", 0x61: "LSM303AGR", 0x63: "ADIS16497", 0x66: "BMI088(gyr)",
    0x6A: "BMI088(acc)", 0x6C: "BMI085(acc)", 0x6D: "BMI085(gyr)", 0x80: "UAVCAN(acc)",
    0x86: "UAVCAN(gyr)", 0x87: "UAVCAN",
}


def decode(dev_id, ardupilot):
    if not dev_id:
        return "none"
    d = int(dev_id) & 0xFFFFFFFF
    bus_type, bus, addr, devtype = d & 7, (d >> 3) & 31, (d >> 8) & 255, (d >> 16) & 255
    chip = (AP_DEV if ardupilot else PX4_DEV).get(devtype, "type 0x%02x" % devtype)
    return "%-12s %s bus %d addr 0x%02x  (id %d)" % (chip, BUS.get(bus_type, "?"), bus, addr, d)


def get_params(m, names, ardupilot, timeout=3.0):
    out = {}
    for n in names:
        m.mav.param_request_read_send(m.target_system, m.target_component, n.encode(), -1)
        t0 = time.time()
        while time.time() - t0 < timeout:
            msg = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
            if msg and msg.param_id == n:
                v = msg.param_value
                # PX4 sends int params bit-cast into the float field; ArduPilot sends the value.
                if not ardupilot and msg.param_type <= mavutil.mavlink.MAV_PARAM_TYPE_INT32:
                    v = struct.unpack("<i", struct.pack("<f", v))[0]
                out[n] = v
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/serial/by-id/usb-*[Aa]rdu[Pp]ilot*-if00,"
                                      "/dev/serial/by-id/usb-*MicoAir*-if00,"
                                      "/dev/serial/by-id/usb-*PX4*-if00")
    ap.add_argument("--seconds", type=float, default=5)
    args = ap.parse_args()
    ports = sorted({p for g in args.port.split(",") for p in glob.glob(g)})
    if len(ports) != 1:
        sys.exit("need exactly one port matching %s, found %s" % (args.port, ports))
    real = os.path.realpath(ports[0])
    busy = subprocess.run(["fuser", real], capture_output=True, text=True).stdout.strip()
    if busy:
        sys.exit("%s is held by PID %s (QGroundControl / Mission Planner?); close it or "
                 "disconnect it first" % (real, busy))

    m = mavutil.mavlink_connection(ports[0], baud=115200, source_system=255)
    hb = m.wait_heartbeat(timeout=10)
    if hb is None:
        sys.exit("no HEARTBEAT on %s in 10 s" % ports[0])
    is_ap = hb.autopilot == mavutil.mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA
    print("port %s\nautopilot: %s  (sys %d)" % (ports[0], "ArduPilot" if is_ap else
          "PX4" if hb.autopilot == mavutil.mavlink.MAV_AUTOPILOT_PX4 else hb.autopilot,
          m.target_system))
    m.mav.command_long_send(m.target_system, m.target_component, 512, 0, 148, 0, 0, 0, 0, 0, 0)
    ver = m.recv_match(type="AUTOPILOT_VERSION", blocking=True, timeout=3)
    if ver:
        fv = ver.flight_sw_version
        print("firmware %d.%d.%d  git %s  board_id %d" % (
            fv >> 24 & 255, fv >> 16 & 255, fv >> 8 & 255,
            bytes(ver.flight_custom_version).split(b"\0")[0].decode(errors="replace"),
            ver.board_version >> 16))

    # --- detected IMUs, from the stored device IDs ---
    if is_ap:
        acc = ["INS_ACC_ID", "INS_ACC2_ID", "INS_ACC3_ID"]
        gyr = ["INS_GYR_ID", "INS_GYR2_ID", "INS_GYR3_ID"]
        extra = ["INS_USE", "INS_USE2", "INS_USE3", "INS_ENABLE_MASK", "EK3_IMU_MASK"]
    else:
        acc = ["CAL_ACC0_ID", "CAL_ACC1_ID", "CAL_ACC2_ID"]
        gyr = ["CAL_GYRO0_ID", "CAL_GYRO1_ID", "CAL_GYRO2_ID"]
        extra = ["CAL_ACC0_PRIO", "CAL_ACC1_PRIO", "CAL_GYRO0_PRIO", "CAL_GYRO1_PRIO",
                 "EKF2_MULTI_IMU"]
    p = get_params(m, acc + gyr + extra, is_ap)
    print("\nIMU   accel                                            gyro")
    n_found = 0
    for i in range(3):
        a, g = p.get(acc[i]), p.get(gyr[i])
        if a or g:
            n_found += 1
        print("%d     %-48s %s" % (i + 1, decode(a, is_ap), decode(g, is_ap)))
    print("  " + "  ".join("%s=%g" % (k, p[k]) for k in extra if k in p))

    # --- SYS_STATUS bits ---
    S = mavutil.mavlink
    bits = [("ACCEL", S.MAV_SYS_STATUS_SENSOR_3D_ACCEL), ("GYRO", S.MAV_SYS_STATUS_SENSOR_3D_GYRO),
            ("ACCEL2", S.MAV_SYS_STATUS_SENSOR_3D_ACCEL2),
            ("GYRO2", S.MAV_SYS_STATUS_SENSOR_3D_GYRO2)]
    ss = m.recv_match(type="SYS_STATUS", blocking=True, timeout=5)
    if ss:
        print("\nSYS_STATUS   present enabled healthy")
        for name, b in bits:
            yn = lambda v: "yes" if v & b else "NO "
            print("  %-8s   %s     %s     %s" % (name, yn(ss.onboard_control_sensors_present),
                  yn(ss.onboard_control_sensors_enabled), yn(ss.onboard_control_sensors_health)))

    # --- live data per IMU ---
    def interval(msgid, hz):
        m.mav.command_long_send(m.target_system, m.target_component, 511, 0, msgid, 1e6 / hz,
                                0, 0, 0, 0, 0)
    # ArduPilot: RAW_IMU, SCALED_IMU2, SCALED_IMU3. PX4: SCALED_IMU, SCALED_IMU2, SCALED_IMU3.
    for mid in ((27, 116, 129) if is_ap else (26, 116, 129)):
        interval(mid, 50)
    names = {"RAW_IMU": 1, "SCALED_IMU": 1, "SCALED_IMU2": 2, "SCALED_IMU3": 3}
    data = {1: [], 2: [], 3: []}
    t0 = time.time()
    while time.time() - t0 < args.seconds:
        msg = m.recv_match(type=list(names), blocking=True, timeout=0.5)
        if msg:
            data[names[msg.get_type()]].append((msg.xacc, msg.yacc, msg.zacc,
                                                msg.xgyro, msg.ygyro, msg.zgyro))
    print("\nlive %.0f s (keep it still)   msgs  |acc| mG   acc z mG   gyro std mrad/s"
          % args.seconds)
    n_live = 0
    for i in (1, 2, 3):
        d = data[i]
        if not d:
            print("  IMU %d                       0     -" % i)
            continue
        amag = [math.sqrt(x[0] ** 2 + x[1] ** 2 + x[2] ** 2) for x in d]
        gstd = max(st.pstdev([x[k] for x in d]) for k in (3, 4, 5))
        zero = all(abs(v) < 1e-6 for x in d for v in x)
        ok = (not zero) and 900 < st.mean(amag) < 1100
        n_live += ok
        print("  IMU %d                    %5d   %7.0f    %7.0f      %6.1f   %s" % (
            i, len(d), st.mean(amag), st.mean(x[2] for x in d), gstd,
            "ok" if ok else "BAD (all zero)" if zero else "BAD |acc|"))

    print("\nresult: %d IMU(s) in params, %d giving sane live data" % (n_found, n_live))
    sys.exit(0 if n_found >= 2 and n_live >= 2 else 1)


if __name__ == "__main__":
    main()
