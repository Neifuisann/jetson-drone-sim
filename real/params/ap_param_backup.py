#!/usr/bin/env python3
"""Dump every ArduPilot parameter to a NAME,VALUE file (same format ap_set_params.py reads).

  python3 ap_param_backup.py OUT.param [--port /dev/serial/by-id/usb-ArduPilot_<board>_*-if00]

Run it before any reflash: a flash that resets storage (the MicoAir743v2 over SWD, 2026-11-19)
loses calibration, RC and motor order. Missing indexes are re-requested one by one, so the file
is complete or the script fails. Close Mission Planner / MAVProxy first: two readers on one
serial port steal bytes from each other and the link drops.
"""
import argparse
import glob
import sys
import time

from pymavlink import mavutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--port", default="/dev/serial/by-id/usb-ArduPilot_*-if00")
    args = ap.parse_args()
    ports = sorted(glob.glob(args.port))
    if len(ports) != 1:
        sys.exit("need exactly one port matching %s, found %s" % (args.port, ports))

    m = mavutil.mavlink_connection(ports[0], baud=115200, source_system=255)
    m.wait_heartbeat(timeout=10)
    params, total, last = {}, None, time.time()
    m.mav.param_request_list_send(m.target_system, m.target_component)
    while True:
        p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1)
        if p:
            params[p.param_id] = (p.param_index, p.param_value)
            total, last = p.param_count, time.time()
        if total and len(params) >= total:
            break
        if time.time() - last > 3:
            if not total:
                sys.exit("no PARAM_VALUE received")
            have = {v[0] for v in params.values()}
            missing = [i for i in range(total) if i not in have]
            print("re-requesting %d missing" % len(missing))
            for i in missing:
                m.mav.param_request_read_send(m.target_system, m.target_component, b"", i)
            last = time.time()

    with open(args.out, "w") as f:
        for k in sorted(params):
            v = params[k][1]
            f.write("%s,%s\n" % (k, ("%d" % v) if v == int(v) else repr(v)))
    print("wrote %d / %d params to %s" % (len(params), total, args.out))


if __name__ == "__main__":
    main()
