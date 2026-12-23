#!/usr/bin/env python3
"""Identify an ArduPilot FC and sample its health: firmware, CPU load, supply, errors, stacks.

  python3 real/laptop/fc_health.py [--port GLOB] [--seconds 20] [--stress] [--threads]

- Prints board ID (upper 16 bits of board_version, e.g. 0x418 = 1048 = KakuteH7), version and
  the 8-char git hash. A patched build on the same commit shows the same hash: the uploader's
  verify pass is the proof of what was flashed.
- --stress asks for 12 extra messages at 200 Hz each (~2000 msgs/s on USB) to load the CPU.
  Kakute H7 on 4.7.3 at SCHED_LOOP_RATE 400 (2026-11-23): 16 % idle, 20 % stressed.
- Vcc/Vservo read 0 on boards without a 5 V sense pin (Kakute H7). Then the BEC cannot be checked
  from the FC; see docs/journal/2026-11_kakute-h7-bring-up.md.
- --threads fetches @SYS/threads.txt and @SYS/uarts.txt over MAVFTP (stack use, UART errors).
- Refuses if another process holds the port (Mission Planner on the same port drops both links).
"""
import argparse
import glob
import os
import statistics as st
import subprocess
import sys
import time

from pymavlink import mavutil

STRESS_IDS = (27, 116, 129, 30, 31, 32, 33, 36, 65, 74, 241, 105)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/serial/by-id/usb-ArduPilot_*-if00")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--stress", action="store_true")
    ap.add_argument("--threads", action="store_true")
    args = ap.parse_args()
    ports = sorted(glob.glob(args.port))
    if len(ports) != 1:
        sys.exit("need exactly one port matching %s, found %s" % (args.port, ports))
    real = os.path.realpath(ports[0])
    busy = subprocess.run(["fuser", real], capture_output=True, text=True).stdout.strip()
    if busy:
        sys.exit("%s is held by PID %s (Mission Planner?); close it first" % (real, busy))

    m = mavutil.mavlink_connection(ports[0], baud=115200, source_system=255)
    hb = m.wait_heartbeat(timeout=10)
    print("port %s  autopilot=%d (3=ArduPilot, 12=PX4) type=%d armed=%s"
          % (ports[0], hb.autopilot, hb.type, bool(hb.base_mode & 128)))

    def interval(msgid, hz):
        m.mav.command_long_send(m.target_system, m.target_component, 511, 0, msgid,
                                1e6 / hz if hz else -1, 0, 0, 0, 0, 0)

    m.mav.command_long_send(m.target_system, m.target_component, 512, 0, 148, 0, 0, 0, 0, 0, 0)
    for mid, hz in ((1, 10), (125, 10)):  # SYS_STATUS, POWER_STATUS
        interval(mid, hz)
    if args.stress:
        for mid in STRESS_IDS:
            interval(mid, 200)

    load, vcc, vservo, flags, texts, n, errs = [], [], [], set(), [], 0, None
    t0 = time.time()
    try:
        while time.time() - t0 < args.seconds:
            msg = m.recv_match(blocking=True, timeout=0.5)
            if not msg:
                continue
            n += 1
            t = msg.get_type()
            if t == "AUTOPILOT_VERSION":
                v = msg.flight_sw_version
                git = bytes(msg.flight_custom_version).decode("ascii", "replace")
                print("firmware %d.%d.%d (type %d) git %s  board id %d (0x%x)"
                      % (v >> 24, (v >> 16) & 255, (v >> 8) & 255, v & 255, git,
                         msg.board_version >> 16, msg.board_version >> 16))
            elif t == "SYS_STATUS":
                load.append(msg.load / 10.0)
                errs = (msg.errors_count1, msg.errors_count2, msg.errors_count3,
                        msg.errors_count4, msg.drop_rate_comm)
            elif t == "POWER_STATUS":
                vcc.append(msg.Vcc / 1000.0)
                vservo.append(msg.Vservo / 1000.0)
                flags.add(msg.flags)
            elif t == "STATUSTEXT":
                texts.append(msg.text)
    finally:
        for mid in STRESS_IDS:
            interval(mid, 0)

    def s(x):
        return "mean %.2f min %.2f max %.2f (n=%d)" % (st.mean(x), min(x), max(x), len(x)) if x else "none"
    print("msgs/s %.0f" % (n / args.seconds))
    print("CPU load %%  %s" % s(load))
    print("Vcc V      %s   Vservo V %s   flags %s (4 = USB powered)" % (s(vcc), s(vservo), sorted(flags)))
    print("errors_count1-4, drop_rate_comm: %s" % (errs,))
    for x in sorted(set(texts)):
        print("STATUSTEXT", x)

    if args.threads:
        from pymavlink import mavftp
        ftp = mavftp.MAVFTP(m, m.target_system, m.target_component)
        for f in ("@SYS/threads.txt", "@SYS/uarts.txt"):
            local = "/tmp/fc_health_" + f.split("/")[1]
            ftp.cmd_get([f, local])
            ftp.process_ftp_reply("OpenFileRO", timeout=10)
            print("=====", f)
            try:
                print(open(local).read())
            except OSError as e:
                print("not fetched:", e)


if __name__ == "__main__":
    main()
