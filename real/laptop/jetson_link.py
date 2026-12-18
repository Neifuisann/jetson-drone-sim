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
import ipaddress
import math
import os
import socket
import subprocess
import sys
import threading
import time

PORT = 8093
RADIO, CABLE = "10.5.0.2", "192.168.55.1"
AP_PREFIX = "10.42.0."
JAP_PREFIX, JAP_GW = "10.43.0.", "10.43.0.1"   # the Jetson's own AP (wifi_mode.sh ap)
CACHE = os.path.expanduser("~/.cache/bench-field/jetson_wifi")
LEASE_DIR = "/var/lib/NetworkManager"
USER = "neifui"

_CACHE_LOCK = threading.Lock()
_ADDR_CACHE = {"t": None, "ifs": []}
_AP_CACHE = {"t": None, "ip": None, "key": None}


def _valid_ipv4(ip):
    """Return normalized IPv4 string if ip is a single valid IPv4 address, else None."""
    if not isinstance(ip, str):
        return None
    s = ip.strip()
    if not s or any(ch.isspace() for ch in s):
        return None
    try:
        return str(ipaddress.IPv4Address(s))
    except ValueError:
        return None


def _valid_wifi_ipv4(ip):
    """Return normalized routable Wi-Fi IPv4 (rejects loopback, unspecified, multicast, broadcast, cable, radio)."""
    s = _valid_ipv4(ip)
    if not s or s in (CABLE, RADIO, "255.255.255.255"):
        return None
    addr = ipaddress.IPv4Address(s)
    if addr.is_unspecified or addr.is_loopback or addr.is_multicast:
        return None
    return s


def _read_cached_wifi():
    try:
        with open(CACHE, "r", encoding="utf-8", errors="replace") as fh:
            raw = fh.read().strip()
    except OSError:
        return None
    return _valid_wifi_ipv4(raw)


def wifi_ip():
    env_ip = os.environ.get("JETSON_WIFI")
    if env_ip is not None and env_ip.strip():
        return _valid_wifi_ipv4(env_ip)
    return _read_cached_wifi()


def remember_wifi(ip):
    norm = _valid_wifi_ipv4(ip)
    if not norm:
        return False
    if norm == _read_cached_wifi():
        return True
    tmp = "%s.tmp.%d.%d" % (CACHE, os.getpid(), threading.get_ident())
    try:
        parent = os.path.dirname(CACHE)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(norm + "\n")
        os.replace(tmp, CACHE)
        return True
    except OSError:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
        return False


def _local_if_addrs(ttl=2.0):
    """Cached [(ifname, ipv4)] on this laptop so 5 Hz callers do not spawn `ip` every 200 ms."""
    now = time.monotonic()
    with _CACHE_LOCK:
        t_prev = _ADDR_CACHE["t"]
        if t_prev is not None and 0.0 <= now - t_prev < ttl:
            return list(_ADDR_CACHE["ifs"])
    ifs = []
    ok = False
    try:
        res = subprocess.run(["ip", "-4", "-o", "addr"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             universal_newlines=True, timeout=2)
        if res.returncode == 0:
            ok = True
            for line in res.stdout.splitlines():
                p = line.split()
                if len(p) >= 4 and "/" in p[3]:
                    ip_s = _valid_ipv4(p[3].split("/", 1)[0])
                    if ip_s:
                        ifs.append((p[1], ip_s))
    except Exception:  # noqa: BLE001
        pass
    if ok:
        with _CACHE_LOCK:
            _ADDR_CACHE["t"] = time.monotonic()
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
    env_ip = _valid_wifi_ipv4(os.environ.get("JETSON_WIFI", ""))
    if env_ip and env_ip.startswith(AP_PREFIX) and env_ip != gw:
        return env_ip
    cache_key = (ifname, gw, lease_dir, arp_path)
    now = time.monotonic()
    with _CACHE_LOCK:
        t_prev = _AP_CACHE["t"]
        if (_AP_CACHE["ip"] and _AP_CACHE["key"] == cache_key
                and t_prev is not None and 0.0 <= now - t_prev < 3.0):
            return _AP_CACHE["ip"]

    preferred, others = [], []

    def add_cand(ip, pref=False):
        norm = _valid_wifi_ipv4(ip)
        if not norm or not norm.startswith(AP_PREFIX) or norm == gw:
            return
        if norm in preferred:
            return
        if pref:
            if norm in others:
                others.remove(norm)
            preferred.append(norm)
        elif norm not in others:
            others.append(norm)

    lease_files = [os.path.join(lease_dir, "dnsmasq-%s.leases" % ifname)] + \
        sorted(glob.glob(os.path.join(lease_dir, "dnsmasq-*.leases")))
    seen_files = set()
    for lf in lease_files:
        if lf in seen_files or not os.path.isfile(lf):
            continue
        seen_files.add(lf)
        try:
            with open(lf, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    p = line.split()
                    if len(p) >= 4:
                        mac, ip, host = p[1].lower(), p[2], p[3].lower()
                        is_jet = ("neifui" in host or "jetson" in host or mac.startswith("fc:23:cd:"))
                        add_cand(ip, pref=is_jet)
        except OSError:
            pass

    try:
        with open(arp_path, "r", encoding="utf-8", errors="replace") as fh:
            arp_lines = fh.read().splitlines()[1:]
        for line in arp_lines:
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

    with _CACHE_LOCK:
        _AP_CACHE["t"] = time.monotonic()
        _AP_CACHE["ip"] = chosen
        _AP_CACHE["key"] = cache_key
    if chosen:
        remember_wifi(chosen)
    return chosen


def hosts():
    """[(name, ip)] whose laptop end exists, in order: cable > radio > wifi_ap (10.43.0.1 / 10.42.0.x) > wifi."""
    out = []
    seen_ips = set()
    if_addrs = _local_if_addrs()
    addrs = [ip for _, ip in if_addrs]
    if any(a.startswith("192.168.55.") for a in addrs):
        out.append(("cable", CABLE))
        seen_ips.add(CABLE)
    if os.path.exists("/sys/class/net/wfb-gs"):
        out.append(("radio", RADIO))
        seen_ips.add(RADIO)
    jap_if = jetson_ap_if()
    ap_if, _gw = ap_local_if()
    if jap_if:
        ap_ip = JAP_GW
    elif ap_if:
        ap_ip = ap_client_ip()
    else:
        ap_ip = None
    if ap_ip and ap_ip not in seen_ips:
        out.append(("wifi_ap", ap_ip))
        seen_ips.add(ap_ip)
    w = wifi_ip()
    if w and w not in seen_ips and not w.startswith("192.168.55."):
        # While wlp1s0 is in isolated AP mode (10.42.0.x or 10.43.0.x), skip stale hotspot IPs from another subnet.
        same_sub = any(a.rsplit(".", 1)[0] == w.rsplit(".", 1)[0] for a in addrs)
        explicit_env = bool(_valid_wifi_ipv4(os.environ.get("JETSON_WIFI", "")))
        if explicit_env or same_sub or (not ap_if and not jap_if and not w.startswith((AP_PREFIX, JAP_PREFIX))):
            out.append(("wifi", w))
    return out


def port_open(ip, port, timeout=1.5):
    ip_s = _valid_ipv4(ip)
    if not ip_s:
        return False
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        return False
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        t_val = 1.5
    else:
        t_val = float(timeout)
    try:
        with socket.create_connection((ip_s, port), timeout=t_val):
            return True
    except (OSError, ValueError, TypeError):
        return False


def ssh_args(prefer=("cable", "radio", "wifi_ap", "wifi"), timeout=1.5):
    """ssh arguments (options + destination) for the first link in `prefer` whose ssh port answers, or None.
    The cable first: it is the fastest and the only one for big copies."""
    hs = dict(hosts())
    for name in prefer:
        ip = hs.get(name)
        if ip and port_open(ip, 22, timeout=timeout):
            if name == "cable":
                return ["jetson"]
            return ["-o", "HostKeyAlias=%s" % CABLE, "%s@%s" % (USER, ip)]
    return None


def ssh_link_name(args):
    if not args:
        return None
    if args == ["jetson"]:
        return "cable"
    if args[-1].endswith("@" + RADIO):
        return "radio"
    if ("@" + AP_PREFIX) in args[-1] or args[-1].endswith("@" + JAP_GW):
        return "wifi_ap"
    return "wifi"


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if a[:1] == ["--remember"]:
        if len(a) != 2 or not remember_wifi(a[1]):
            print("usage: jetson_link.py --remember <valid-ipv4>", file=sys.stderr)
            return 1
        return 0
    if a[:1] == ["--ssh"] and len(a) == 1:
        s = ssh_args()
        if not s:
            return 1
        print(" ".join(s))
        return 0
    if a:
        print("usage: jetson_link.py [--ssh | --remember <ipv4>]", file=sys.stderr)
        return 2
    for n, ip in hosts():
        print(n, ip, "up" if port_open(ip, PORT) else "no answer")
    return 0


if __name__ == "__main__":
    sys.exit(main())
