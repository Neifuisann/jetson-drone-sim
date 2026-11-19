#!/usr/bin/env python3
"""Set ArduPilot params from a .param file (NAME,VALUE per line, # comments) and read each back.

  python3 ap_set_params.py FILE [--port /dev/ttyACM0]

Refuses to run while the vehicle is armed. Needs pymavlink.
"""
import argparse
import sys
import time

from pymavlink import mavutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--port", default="/dev/ttyACM0")
    args = ap.parse_args()

    rows = []
    for line in open(args.file):
        line = line.split("#")[0].strip()
        if line:
            k, v = line.split(",")
            rows.append((k.strip(), float(v)))

    m = mavutil.mavlink_connection(args.port, baud=115200, source_system=255)
    hb = m.wait_heartbeat(timeout=10)
    if hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED:
        sys.exit("ARMED - refusing to change parameters")

    def get(name):
        m.mav.param_request_read_send(m.target_system, m.target_component, name.encode(), -1)
        t0 = time.time()
        while time.time() - t0 < 1.5:
            p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
            if p and p.param_id == name:
                return p
        return None

    for k, v in rows:
        old = get(k)
        if old is None:
            print("%-18s MISSING (needs a reboot after enabling its feature?)" % k)
            continue
        if abs(old.param_value - v) < 1e-6:
            print("%-18s = %g (unchanged)" % (k, v))
            continue
        p = None
        for _ in range(3):
            m.mav.param_set_send(m.target_system, m.target_component, k.encode(), v, old.param_type)
            p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1.5)
            while p and p.param_id != k:
                p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1.5)
            if p and abs(p.param_value - v) < 1e-4:
                break
        print("%-18s %g -> %s" % (k, old.param_value, ("%g" % p.param_value) if p else "NO ACK"))


if __name__ == "__main__":
    main()
