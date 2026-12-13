#!/usr/bin/env python3
"""Which link reaches the Jetson from this laptop, in order of preference:
  1. cable    USB gadget 192.168.55.1 (when 192.168.55.x exists here: fastest, used on the bench / copies)
  2. radio    wfb-ng tunnel 10.5.0.2 (when /sys/class/net/wfb-gs exists)
  3. wifi_ap  direct 1-hop 5 GHz Wi-Fi: the Jetson's own AP DroneJetson5G (Jetson fixed 10.43.0.1, laptop
              10.43.0.x, default since 2026-12-09, wifi_mode.sh ap) or the fallback laptop AP DroneLink5G
              (10.42.0.x on wlp1s0); both via real/laptop/wifi_ap.sh
  4. wifi     client Wi-Fi fallback (cached ~/.cache/bench-field/jetson_wifi or JETSON_WIFI=<ip>)

Shared by bench_gui.py, flight_console.py, preflight.py, wifi_ap.sh and field_start.sh:

  python3 real/laptop/jetson_link.py            print the links that are up here, best first
  python3 real/laptop/jetson_link.py --ssh      print ssh arguments for the best link (field_start.sh)
  python3 real/laptop/jetson_link.py --remember 10.42.0.42   store the Jetson's Wi-Fi address

Why each piece:
  - A link is only tried when its laptop end exists (192.168.55.x for the cable, wfb-gs for the radio,
    10.42.0.x on a Wi-Fi AP interface for DroneLink5G): an HTTP try at 10.5.0.2 with no tunnel or at a
    stale hotspot address while wlp1s0 is in AP mode waits the whole timeout (2-4 s per call).
  - On DroneLink5G (ipv4.method=shared, 10.42.0.1/24), NetworkManager's dnsmasq writes leases to
    /var/lib/NetworkManager/dnsmasq-<if>.leases and populates /proc/net/arp, so the Jetson's 10.42.0.x
    address is discovered automatically even before /status caches it.
  - ssh over Wi-Fi checks the host key stored for the cable address (HostKeyAlias=192.168.55.1): same Jetson,
    same key, and a new DHCP address does not trip "Host key verification failed".
"""
import glob
import os
import socket
import subprocess
import sys
import time

PORT = 8093
RADIO, CABLE = "10.5.0.2", "192.168.55.1"
AP_PREFIX = "10.42.0."
JAP_PREFIX, JAP_GW = "10.43.0.", "10.43.0.1"   # the Jetson's own AP (wifi_mode.sh ap)
CACHE = os.path.expanduser("~/.cache/bench-field/jetson_wifi")
LEASE_DIR = "/var/lib/NetworkManager"
USER = "neifui"

_ADDR_CACHE = {"t": 0.0, "ifs": []}
_AP_CACHE = {"t": 0.0, "ip": None}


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


def _local_if_addrs(ttl=2.0):
    """Cached [(ifname, ipv4)] on this laptop so 5 Hz callers do not spawn `ip` every 200 ms."""
    now = time.time()
    if now - _ADDR_CACHE["t"] < ttl:
        return list(_ADDR_CACHE["ifs"])
    ifs = []
    try:
        out = subprocess.run(["ip", "-4", "-o", "addr"], stdout=subprocess.PIPE, universal_newlines=True,
                             timeout=2).stdout
        for line in out.splitlines():
            p = line.split()
            if len(p) >= 4 and "/" in p[3] and p[3][0].isdigit():
                ifs.append((p[1], p[3].split("/")[0]))
    except Exception:  # noqa: BLE001
        pass
    _ADDR_CACHE["t"] = now
    _ADDR_CACHE["ifs"] = ifs
    return list(ifs)


def _local_addrs():
    return [ip for _, ip in _local_if_addrs()]


def _is_wifi_if(ifname):
    override = os.environ.get("JETSON_AP_IF")
    if override:
        return ifname == override
    return os.path.isdir("/sys/class/net/%s/wireless" % ifname) or ifname.startswith("wl")


def ap_local_if():
    """Return (ifname, gw_ip) when a laptop Wi-Fi interface holds 10.42.0.x (5 GHz AP mode), else (None, None)."""
    for ifname, ip in _local_if_addrs():
        if ip.startswith(AP_PREFIX) and _is_wifi_if(ifname):
            return ifname, ip
    return None, None


def jetson_ap_if():
    """Laptop Wi-Fi interface holding 10.43.0.x as a client of the Jetson's AP, else None."""
    for ifname, ip in _local_if_addrs():
        if ip.startswith(JAP_PREFIX) and ip != JAP_GW and _is_wifi_if(ifname):
            return ifname
    return None


def ap_client_ip(lease_dir=LEASE_DIR, arp_path="/proc/net/arp"):
    """Discover the Jetson's 10.42.0.x IP on the laptop's 5 GHz AP from leases, ARP, or cache."""
    ifname, gw = ap_local_if()
    if not ifname:
        return None
    env_ip = os.environ.get("JETSON_WIFI", "").strip()
    if env_ip.startswith(AP_PREFIX) and env_ip != gw:
        return env_ip
    now = time.time()
    if _AP_CACHE["ip"] and now - _AP_CACHE["t"] < 3.0:
        return _AP_CACHE["ip"]

    preferred, others = [], []

    def add_cand(ip, pref=False):
        if not ip or not ip.startswith(AP_PREFIX) or ip == gw:
            return
        target = preferred if pref else others
        if ip not in preferred and ip not in others:
            target.append(ip)

    lease_files = [os.path.join(lease_dir, "dnsmasq-%s.leases" % ifname)] + \
        sorted(glob.glob(os.path.join(lease_dir, "dnsmasq-*.leases")))
    seen_files = set()
    for lf in lease_files:
        if lf in seen_files or not os.path.isfile(lf):
            continue
        seen_files.add(lf)
        try:
            for line in open(lf):
                p = line.split()
                if len(p) >= 4:
                    mac, ip, host = p[1].lower(), p[2], p[3].lower()
                    is_jet = ("neifui" in host or "jetson" in host or mac.startswith("fc:23:cd:"))
                    add_cand(ip, pref=is_jet)
        except OSError:
            pass

    try:
        for line in open(arp_path).read().splitlines()[1:]:
            p = line.split()
            if len(p) >= 6 and p[5] == ifname and p[2] != "0x0":
                add_cand(p[0], pref=p[3].lower().startswith("fc:23:cd:"))
    except OSError:
        pass

    w = wifi_ip()
    if w and w.startswith(AP_PREFIX):
        add_cand(w, pref=False)

    cands = preferred + others
    chosen = None
    if len(cands) == 1:
        chosen = cands[0]
    elif len(cands) > 1:
        for c in cands:
            if port_open(c, PORT, timeout=0.25) or port_open(c, 22, timeout=0.25):
                chosen = c
                break
        chosen = chosen or cands[0]

    _AP_CACHE["t"] = now
    _AP_CACHE["ip"] = chosen
    if chosen:
        remember_wifi(chosen)
    return chosen


def hosts():
    """[(name, ip)] whose laptop end exists, in order: cable > radio > wifi_ap (10.42.0.x) > wifi."""
    out = []
    if_addrs = _local_if_addrs()
    addrs = [ip for _, ip in if_addrs]
    if any(a.startswith("192.168.55.") for a in addrs):
        out.append(("cable", CABLE))
    if os.path.exists("/sys/class/net/wfb-gs"):
        out.append(("radio", RADIO))
    ap_if, _gw = ap_local_if()
    ap_ip = ap_client_ip() if ap_if else None
    if jetson_ap_if():
        ap_ip = JAP_GW
    if ap_ip:
        out.append(("wifi_ap", ap_ip))
    w = wifi_ip()
    if w and w != ap_ip:
        # While wlp1s0 is in isolated 10.42.0.1/24 AP mode, skip stale hotspot IPs from another subnet.
        same_sub = any(a.rsplit(".", 1)[0] == w.rsplit(".", 1)[0] for a in addrs)
        if os.environ.get("JETSON_WIFI") or same_sub or (not ap_if and not w.startswith((AP_PREFIX, JAP_PREFIX))):
            out.append(("wifi", w))
    return out


def port_open(ip, port, timeout=1.5):
    try:
        socket.create_connection((ip, port), timeout=timeout).close()
        return True
    except OSError:
        return False


def ssh_args(prefer=("cable", "radio", "wifi_ap", "wifi")):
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
    if args == ["jetson"]:
        return "cable"
    if args[-1].endswith(RADIO):
        return "radio"
    if ("@" + AP_PREFIX) in args[-1] or args[-1].endswith("@" + JAP_GW):
        return "wifi_ap"
    return "wifi"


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
