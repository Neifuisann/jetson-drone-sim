#!/usr/bin/env python3
"""Which link reaches the Jetson from this laptop: radio (wfb-ng tunnel 10.5.0.2), cable (USB 192.168.55.1)
or Wi-Fi (the Jetson's wlan0 as a client on the laptop's network, the fallback when the wfb radio is not used).
Shared by bench_gui.py, flight_console.py, preflight.py and field_start.sh:

  python3 real/laptop/jetson_link.py            print the links that are up here, best first
  python3 real/laptop/jetson_link.py --ssh      print ssh arguments for the best link (field_start.sh)
  python3 real/laptop/jetson_link.py --remember 10.118.80.181   store the Jetson's Wi-Fi address

Why each piece:
  - A link is only tried when its laptop end exists (wfb-gs interface for the radio, a 192.168.55.x address
    for the cable): an HTTP try at 10.5.0.2 with no tunnel goes out the default route and waits the whole
    timeout (2-4 s per call), which made every check slow with the radio unplugged (2026-12-03).
  - The Jetson's Wi-Fi address comes from DHCP and its .local name resolves to the cable address
    (2026-12-03), so it is cached in ~/.cache/bench-field/jetson_wifi whenever bench_ctl's /status reports it
    (any link), or set with JETSON_WIFI=<ip>.
  - ssh over Wi-Fi checks the host key stored for the cable address (HostKeyAlias=192.168.55.1): same Jetson,
    same key, and a new DHCP address does not trip "Host key verification failed".
"""
import os
import socket
import sys

PORT = 8093
RADIO, CABLE = "10.5.0.2", "192.168.55.1"
CACHE = os.path.expanduser("~/.cache/bench-field/jetson_wifi")
USER = "neifui"


def wifi_ip():
    ip = os.environ.get("JETSON_WIFI")
    if ip:
        return ip.strip()
    try:
        return open(CACHE).read().strip() or None
    except OSError:
        return None


def remember_wifi(ip):
    if not ip or ip == wifi_ip():
        return
    try:
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        with open(CACHE, "w") as f:
            f.write(ip + "\n")
    except OSError:
        pass


def _local_addrs():
    try:
        import subprocess
        out = subprocess.run(["ip", "-4", "-o", "addr"], stdout=subprocess.PIPE, universal_newlines=True,
                             timeout=3).stdout
        return [w.split("/")[0] for w in out.split() if "/" in w and w[0].isdigit()]
    except Exception:  # noqa: BLE001
        return []


def hosts():
    """[(name, ip)] whose laptop end exists, in order of preference: radio, cable, wifi."""
    out = []
    if os.path.exists("/sys/class/net/wfb-gs"):
        out.append(("radio", RADIO))
    if any(a.startswith("192.168.55.") for a in _local_addrs()):
        out.append(("cable", CABLE))
    w = wifi_ip()
    if w:
        out.append(("wifi", w))
    return out


def port_open(ip, port, timeout=1.5):
    try:
        socket.create_connection((ip, port), timeout=timeout).close()
        return True
    except OSError:
        return False


def ssh_args(prefer=("cable", "radio", "wifi")):
    """ssh arguments (options + destination) for the first link in `prefer` whose ssh port answers, or None.
    The cable first: it is the fastest and the only one for big copies."""
    hs = dict(hosts())
    for name in prefer:
        ip = hs.get(name)
        if ip and port_open(ip, 22):
            if name == "cable":
                return ["jetson"]
            return ["-o", "HostKeyAlias=%s" % CABLE, "%s@%s" % (USER, ip)]
    return None


def ssh_link_name(args):
    if not args:
        return None
    return "cable" if args == ["jetson"] else ("radio" if args[-1].endswith(RADIO) else "wifi")


def main():
    a = sys.argv[1:]
    if a[:1] == ["--remember"] and len(a) == 2:
        remember_wifi(a[1])
        return 0
    if a[:1] == ["--ssh"]:
        s = ssh_args()
        if not s:
            return 1
        print(" ".join(s))
        return 0
    for n, ip in hosts():
        print(n, ip, "up" if port_open(ip, PORT) else "no answer")
    return 0


if __name__ == "__main__":
    sys.exit(main())
