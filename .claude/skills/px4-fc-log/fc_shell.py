#!/usr/bin/env python3
"""Run NuttShell commands on the PX4 FC over its USB (MAVLink SERIAL_CONTROL, device 10 = shell).

Usage (from the repo root):
  python3 .claude/skills/px4-fc-log/fc_shell.py "ls /fs/microsd/log" "ls -l /fs/microsd/log/sess223"
  python3 .claude/skills/px4-fc-log/fc_shell.py --list-ids      # every LOG_ENTRY id + size
Read-only use only: never run param set / rm / reboot through this without the user asking.
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "real", "laptop"))
import preflight as pf  # noqa: E402

FLAGS = 2 | 4 | 16  # RESPOND | EXCLUSIVE | MULTI


def shell(m, cmd, wait=4.0):
    data = list((cmd + "\n").encode())
    m.mav.serial_control_send(10, FLAGS, 0, 0, len(data), data + [0] * (70 - len(data)))
    out, t_end = b"", time.time() + wait
    while time.time() < t_end:
        r = m.recv_match(type="SERIAL_CONTROL", blocking=True, timeout=0.3)
        if r and r.count:
            out += bytes(r.data[:r.count])
            t_end = time.time() + 1.0
        elif r is None:  # poll for more output
            m.mav.serial_control_send(10, FLAGS, 0, 0, 0, [0] * 70)
    return out.decode(errors="replace")


def list_ids(m):
    m.mav.log_request_list_send(m.target_system, 1, 0, 0xFFFF)
    entries, t_end = {}, time.time() + 5
    while time.time() < t_end:
        e = m.recv_match(type="LOG_ENTRY", blocking=True, timeout=0.5)
        if e:
            entries[e.id] = e
            t_end = time.time() + 1.0
    return entries


def main():
    fc = pf.Fc()
    try:
        if sys.argv[1:] == ["--list-ids"]:
            for i, e in sorted(list_ids(fc.m).items()):
                print(i, e.size, e.time_utc)
        else:
            for cmd in sys.argv[1:]:
                print(shell(fc.m, cmd))
    finally:
        fc.close()


if __name__ == "__main__":
    main()
