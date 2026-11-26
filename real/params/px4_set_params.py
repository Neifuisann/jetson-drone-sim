#!/usr/bin/env python3
"""Set PX4 params from a QGC .params file (SYS COMP NAME VALUE TYPE) and read each back.

  python3 real/params/px4_set_params.py FILE [--port /dev/ttyACM0] [--reboot]

Uses PX4's raw-bit IEEE-754 packing for MAV_PARAM_TYPE_INT32 (type 6) so integer values
(including negative ones like PWM_MAIN_TIM0 = -4) are not float-converted.
Refuses to run while the vehicle is armed or if the autopilot is not PX4 (12).
"""
import argparse
import glob
import math
import struct
import sys
import time

from pymavlink import mavutil

MAV_PARAM_TYPE_INT32 = 6
MAV_PARAM_TYPE_REAL32 = 9


def pack_px4(value, ptype):
    if ptype == MAV_PARAM_TYPE_INT32:
        return struct.unpack("<f", struct.pack("<i", int(value)))[0]
    return float(value)


def unpack_px4(raw_float, ptype):
    if ptype == MAV_PARAM_TYPE_INT32:
        return struct.unpack("<i", struct.pack("<f", raw_float))[0]
    return float(raw_float)


def parse_file(path):
    rows = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                sys.exit("%s:%d: expected 5 fields, got %r" % (path, lineno, line))
            _, _, name, val_s, type_s = parts
            ptype = int(type_s)
            if ptype == MAV_PARAM_TYPE_INT32:
                val = int(float(val_s))
            elif ptype == MAV_PARAM_TYPE_REAL32:
                val = float(val_s)
            else:
                sys.exit("%s:%d: unsupported param type %d" % (path, lineno, ptype))
            rows.append((name, val, ptype))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--reboot", action="store_true", help="reboot FC after setting params")
    ap.add_argument("--verify-only", action="store_true", help="only read back and compare")
    args = ap.parse_args()

    rows = parse_file(args.file)
    ports = sorted(glob.glob(args.port))
    if len(ports) != 1:
        sys.exit("need exactly one port matching %s, found %s" % (args.port, ports))

    m = mavutil.mavlink_connection(ports[0], baud=115200, source_system=255)
    hb = m.wait_heartbeat(timeout=15)
    if hb is None:
        sys.exit("no heartbeat on %s" % ports[0])
    if hb.autopilot != mavutil.mavlink.MAV_AUTOPILOT_PX4:
        sys.exit("autopilot=%d (expected PX4=12); refusing" % hb.autopilot)
    if hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED:
        sys.exit("ARMED - refusing to change parameters")

    def get_param(name):
        m.mav.param_request_read_send(m.target_system, m.target_component, name.encode(), -1)
        t0 = time.time()
        while time.time() - t0 < 2.0:
            p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
            if p and p.param_id == name:
                return p
        return None

    missing, mismatched, changed, unchanged = 0, 0, 0, 0
    for name, val, ptype in rows:
        old = get_param(name)
        if old is None:
            print("%-22s MISSING" % name)
            missing += 1
            continue
        if old.param_type != ptype:
            print("%-22s TYPE MISMATCH (fc=%d file=%d)" % (name, old.param_type, ptype))
            mismatched += 1
            continue
        old_val = unpack_px4(old.param_value, ptype)
        same = (old_val == val) if ptype == MAV_PARAM_TYPE_INT32 else math.isclose(old_val, val, rel_tol=1e-5, abs_tol=1e-5)
        if same:
            print("%-22s = %s (ok)" % (name, val))
            unchanged += 1
            continue
        if args.verify_only:
            print("%-22s MISMATCH fc=%s file=%s" % (name, old_val, val))
            mismatched += 1
            continue

        packed = pack_px4(val, ptype)
        ack_val = None
        for _ in range(3):
            m.mav.param_set_send(m.target_system, m.target_component, name.encode(), packed, ptype)
            t0 = time.time()
            while time.time() - t0 < 1.5:
                p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
                if p and p.param_id == name:
                    ack_val = unpack_px4(p.param_value, ptype)
                    break
            if ack_val is not None:
                ok = (ack_val == val) if ptype == MAV_PARAM_TYPE_INT32 else math.isclose(ack_val, val, rel_tol=1e-5, abs_tol=1e-5)
                if ok:
                    break
        if ack_val is None:
            print("%-22s %s -> NO ACK" % (name, old_val))
            mismatched += 1
        else:
            ok = (ack_val == val) if ptype == MAV_PARAM_TYPE_INT32 else math.isclose(ack_val, val, rel_tol=1e-5, abs_tol=1e-5)
            status = "" if ok else " [MISMATCH want=%s]" % val
            print("%-22s %s -> %s%s" % (name, old_val, ack_val, status))
            if ok:
                changed += 1
            else:
                mismatched += 1

    print("\nsummary: %d ok, %d changed, %d missing, %d mismatched (total %d)" % (
        unchanged, changed, missing, mismatched, len(rows)))

    if args.reboot and not args.verify_only:
        print("sending MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN (reboot autopilot)...")
        m.mav.command_long_send(
            m.target_system, m.target_component,
            mavutil.mavlink.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN,
            0, 1, 0, 0, 0, 0, 0, 0)
        time.sleep(0.5)

    if missing or mismatched:
        sys.exit(1)


if __name__ == "__main__":
    main()
