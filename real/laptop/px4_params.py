#!/usr/bin/env python3
"""PX4 params and shell over MAVLink, for the Kakute H7 (docs/kakute-h7.md):

  python3 real/laptop/px4_params.py [--port P] dump OUT.params
  python3 real/laptop/px4_params.py [--port P] get NAME [NAME ...]
  python3 real/laptop/px4_params.py [--port P] apply FILE.params [--dry-run] [--force]
  python3 real/laptop/px4_params.py [--port P] shell "cmd" ["cmd" ...]
  python3 real/laptop/px4_params.py [--port P] reboot

--port: the FC's USB on this laptop (default /dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00), or through
the Jetson: tcp:192.168.55.1:5760 with real/jetson/fc_tcp_relay.py running there.

apply: reads a QGC-style .params file (vehicle, component, name, value, type), prints old -> new for each
line, sets only the ones that differ and reads each back. It never saves a backup itself: run dump first
(real/params/fc_backup/kakuteh7_px4_1170_<YYYYMMDD_HHMM>.params). Port/driver params (SER_*, *_CONFIG,
UXRCE_DDS_*) only take effect after a reboot.
shell: PX4's nsh over MAVLink SERIAL_CONTROL (as QGC's MAVLink Console; there is no serial console since
usart3_tel3.patch). Prints each command's output.
--force writes every line even when the FC already reads that value. Needed for pin files: a value that only
matches a board/airframe default (or a default the FC has dropped from RAM, journal 2026-12_kakute-h7-px4
'SENS_IMU_MODE flipping') is not a saved user value, so the next boot falls back to the default. Run
`shell "param save"` after a forced apply (PX4 only autosaves when the value changed).
apply and reboot refuse while the FC reports armed. real/params/px4_set_params.py is the older apply-only tool
(USB only); this one adds dump/get/shell, the dry run and the TCP relay (2026-12-02).
After a MAVLink session on the FC's USB, PX4 refuses to arm until it reboots ("Flying with USB is not
safe") unless CBRK_USB_CHK is 197848 (it is on the Kakute, real/params/fc_backup/*20261202_1239*).
"""
import argparse
import struct
import sys
import time

from pymavlink import mavutil

DEFAULT_PORT = "/dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00"


def connect(port):
    m = mavutil.mavlink_connection(port, baud=115200, source_system=255, source_component=190)
    hb = None
    t0 = time.time()
    while time.time() - t0 < 10:
        # PX4 only starts MAVLink on USB once it hears a heartbeat (cdcacm_autostart)
        m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
        hb = m.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
        if hb is not None and hb.get_srcComponent() == 1:
            break
        hb = None
    if hb is None:
        sys.exit("no heartbeat on %s (QGC or another tool still open?)" % port)
    if hb.autopilot != mavutil.mavlink.MAV_AUTOPILOT_PX4:
        sys.exit("autopilot %d is not PX4" % hb.autopilot)
    m.target_system, m.target_component = hb.get_srcSystem(), 1
    m.armed = bool(hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
    return m


def decode(p):
    if p.param_type in (mavutil.mavlink.MAV_PARAM_TYPE_INT32, mavutil.mavlink.MAV_PARAM_TYPE_UINT8,
                        mavutil.mavlink.MAV_PARAM_TYPE_INT8, mavutil.mavlink.MAV_PARAM_TYPE_INT16,
                        mavutil.mavlink.MAV_PARAM_TYPE_UINT16, mavutil.mavlink.MAV_PARAM_TYPE_UINT32):
        return struct.unpack("<i", struct.pack("<f", p.param_value))[0]
    return p.param_value


def get_param(m, name, tries=3):
    for _ in range(tries):
        m.mav.param_request_read_send(m.target_system, m.target_component, name.encode(), -1)
        t0 = time.time()
        while time.time() - t0 < 1.5:
            p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
            if p is not None and p.param_id == name:
                return decode(p), p.param_type
    return None, None


def set_param(m, name, value, ptype):
    if ptype == mavutil.mavlink.MAV_PARAM_TYPE_INT32:
        raw = struct.unpack("<f", struct.pack("<i", int(value)))[0]
    else:
        raw = float(value)
    for _ in range(3):
        m.mav.param_set_send(m.target_system, m.target_component, name.encode(), raw, ptype)
        t0 = time.time()
        while time.time() - t0 < 1.5:
            p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
            if p is not None and p.param_id == name:
                return decode(p)
    return None


def dump(m, out):
    m.mav.param_request_list_send(m.target_system, m.target_component)
    got, total, last = {}, None, time.time()
    while time.time() - last < 5:
        p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1)
        if p is None:
            continue
        last = time.time()
        total = p.param_count
        got[p.param_id] = (decode(p), p.param_type)
        if total and len(got) >= total:
            break
    # fill the gaps one by one (lossy links drop a few)
    if total and len(got) < total:
        m.mav.param_request_list_send(m.target_system, m.target_component)
        last = time.time()
        while time.time() - last < 5 and len(got) < total:
            p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1)
            if p is not None:
                last = time.time()
                got[p.param_id] = (decode(p), p.param_type)
    with open(out, "w") as f:
        f.write("# Onboard parameters for Vehicle 1 (px4_params.py %s)\n#\n"
                "# Vehicle-Id Component-Id Name Value Type\n" % time.strftime("%Y-%m-%d %H:%M"))
        for k in sorted(got):
            v, t = got[k]
            f.write("1\t1\t%s\t%s\t%d\n" % (k, v if t == 6 else repr(float(v)), t))
    print("%d/%s params -> %s" % (len(got), total, out))
    if total is None or len(got) < total:
        sys.exit("incomplete dump")


def read_params_file(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        f = line.split()
        rows.append((f[2], f[3], int(f[4])))
    return rows


def apply(m, path, dry, force=False):
    bad = 0
    for name, val, ptype in read_params_file(path):
        cur, ctype = get_param(m, name)
        if cur is None:
            print("  %-18s MISSING on the FC (firmware without it?)" % name)
            bad += 1
            continue
        want = int(val) if ptype == 6 else float(val)
        same = (cur == want) if ptype == 6 else abs(cur - want) < 1e-6 * max(1.0, abs(want))
        if same and not force:
            print("  %-18s %s (already)" % (name, cur))
            continue
        if dry:
            print("  %-18s %s -> %s (dry run)" % (name, cur, want))
            continue
        got = set_param(m, name, want, ctype)
        ok = got is not None and ((got == want) if ptype == 6 else abs(got - want) < 1e-6 * max(1.0, abs(want)))
        print("  %-18s %s -> %s %s" % (name, cur, got, "ok" if ok else "FAILED"))
        bad += 0 if ok else 1
    if bad:
        sys.exit("%d param(s) not set" % bad)


def shell(m, cmds):
    dev = mavutil.mavlink.SERIAL_CONTROL_DEV_SHELL
    flags = mavutil.mavlink.SERIAL_CONTROL_FLAG_EXCLUSIVE | mavutil.mavlink.SERIAL_CONTROL_FLAG_RESPOND

    def send(text):
        b = text.encode()
        while b:
            chunk, b = b[:70], b[70:]
            m.mav.serial_control_send(dev, flags, 0, 0, len(chunk), list(chunk) + [0] * (70 - len(chunk)))

    def drain(secs):
        out, t0 = b"", time.time()
        while time.time() - t0 < secs:
            p = m.recv_match(type="SERIAL_CONTROL", blocking=True, timeout=0.2)
            if p is not None and p.count:
                out += bytes(p.data[:p.count])
                t0 = time.time()
            else:
                m.mav.serial_control_send(dev, flags, 0, 0, 0, [0] * 70)  # poll
        return out.decode(errors="replace")

    send("\n")
    drain(0.5)
    for c in cmds:
        send(c + "\n")
        print(drain(1.5).replace("\r", ""), end="", flush=True)
    m.mav.serial_control_send(dev, 0, 0, 0, 0, [0] * 70)
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=DEFAULT_PORT)
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("dump")
    p.add_argument("out")
    p = sub.add_parser("get")
    p.add_argument("names", nargs="+")
    p = sub.add_parser("apply")
    p.add_argument("file")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="write even if the FC already reads the value")
    p = sub.add_parser("shell")
    p.add_argument("cmds", nargs="+")
    sub.add_parser("reboot")
    a = ap.parse_args()
    if a.cmd is None:
        ap.error("command needed")
    m = connect(a.port)
    if a.cmd in ("apply", "reboot") and m.armed:
        sys.exit("FC is armed: refusing to %s" % a.cmd)
    if a.cmd == "dump":
        dump(m, a.out)
    elif a.cmd == "get":
        for n in a.names:
            v, _ = get_param(m, n)
            print("%s %s" % (n, "MISSING" if v is None else v))
    elif a.cmd == "apply":
        apply(m, a.file, a.dry_run, a.force)
    elif a.cmd == "shell":
        shell(m, a.cmds)
    elif a.cmd == "reboot":
        m.mav.command_long_send(m.target_system, 1, mavutil.mavlink.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN, 0,
                                1, 0, 0, 0, 0, 0, 0)
        ack = m.recv_match(type="COMMAND_ACK", blocking=True, timeout=3)
        print("reboot: %s" % ("ack %d" % ack.result if ack else "no ack (may still reboot)"))


if __name__ == "__main__":
    main()
