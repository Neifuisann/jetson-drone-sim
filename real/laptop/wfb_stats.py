#!/usr/bin/env python3
"""Radio link statistics for the pilot, read from the wfb_rx / wfb_tx logs (one stats line per second).

    from wfb_stats import link_quality
    q = link_quality()              # reads the last 64 KB of /run/wfb-gs/*.log, about 1 ms, no sudo; call it at 1 Hz
    q["level"]                      # "good" | "weak" | "bad" | "off"
    q["text"]                       # one line for a status bar
    q["advice"]                     # what to do, "" when good

    python3 real/laptop/wfb_stats.py                       # the same as text (wfb_gs.sh status prints it)
    python3 real/laptop/wfb_stats.py --watch               # one line per second
    python3 real/laptop/wfb_stats.py --report [--last 300] # the whole log or its last 300 s, for the 5-minute
                                                           # measurement in docs/wfb-field.md

Fields of link_quality(): level, text, advice, why (list), age (s since the last stats line), seconds (looked at), and
over the last 10 s of video: packets (per s, on air), kbps (delivered), lost (packets FEC could not repair, sum),
lost_seconds (how many of the seconds lost something), recovered (repaired by FEC, sum), raw_loss (% of packets lost on
air, before FEC), rssi and snr (best antenna, dBm / dB), ants ([{id, rssi, snr}]), mcs, fec ("8/12"), tunnel_lost,
uplink_refused (the laptop's card threw our packets away).

What "good" means, from the 47 min of log of 2026-12-23 (FEC 4/6): in the calm part at -53 dBm 6 % of the seconds lost
a packet, so one bad second in ten says nothing; in the bad 8 min it was 31 %. A lost packet freezes the picture until
the next I-frame (up to 0.5 s). The dBm and dB limits are estimates for MCS 3, not measured at range.
Runs on Python 3.6 too.
"""
from __future__ import print_function

import argparse
import os
import re
import sys
import time

LOG_DIR = "/run/wfb-gs"
WINDOW = 10            # seconds the verdict looks at
OFF_AGE = 3.0          # no stats line for this long: the receiver is not running
WEAK_SEC, BAD_SEC = 2, 4       # of the last 10 seconds with loss after FEC
WEAK_RAW, BAD_RAW = 5.0, 15.0  # % lost on air
WEAK_RSSI, BAD_RSSI = -72, -80  # dBm, best antenna, at MCS 3; each MCS step is worth about 3 dB
WEAK_SNR, BAD_SNR = 18, 12     # dB
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def _ints(text):
    return [int(x) for x in text.split(":")]


def parse(lines):
    """wfb_rx log lines -> {"seconds": [...], "fec": "8/12" or None, "session_t": ms}. Lines that are cut short or
    are not stats ("2 packets lost") are skipped. Times are ms of the monotonic clock."""
    secs, ants, fec, st = [], [], None, None
    for line in lines:
        f = line.rstrip("\r\n").split("\t")
        if len(f) < 3:
            continue
        try:
            t = int(f[0])
            if f[1] == "RX_ANT" and len(f) >= 5:
                mcs = _ints(f[2])[1]
                v = _ints(f[4])
                ants.append({"t": t, "id": int(f[3], 16) & 0xff, "n": v[0], "rssi": v[2], "rssi_min": v[1],
                             "snr": v[5], "snr_min": v[4], "mcs": mcs})
            elif f[1] == "SESSION":
                v = _ints(f[2])
                fec, st = "%d/%d" % (v[2], v[3]), t
            elif f[1] == "PKT":
                v = _ints(f[2])
                if len(v) < 11:
                    continue
                secs.append({"t": t, "packets": v[0], "undecodable": v[2], "recovered": v[6], "lost": v[7],
                             "out": v[9], "bytes": v[10], "frags": v[11] if len(v) > 12 else 0,
                             "frags_lost": v[12] if len(v) > 12 else 0, "ants": [a for a in ants if a["t"] == t]})
                ants = []
        except (ValueError, IndexError):
            continue
    return {"seconds": secs, "fec": fec, "session_t": st}


def parse_tx(lines):
    """wfb_tx log lines -> [{t, sent, refused}], from the last start of wfb_tx on."""
    out = []
    for line in lines:
        if line.startswith("Listen on"):
            out = []
        f = line.rstrip("\r\n").split("\t")
        if len(f) >= 3 and f[1] == "PKT":
            try:
                v = _ints(f[2])
                out.append({"t": int(f[0]), "sent": v[3], "refused": v[5]})
            except (ValueError, IndexError):
                continue
    return out


def _tail(path, size=65536):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - size))
            return f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []


def _session_fec(path):
    """FEC of the last session anywhere in the log: the line is written once, when a session starts."""
    fec = None
    try:
        with open(path, "rb") as f:
            for line in f:
                if b"\tSESSION\t" in line:
                    fec = parse([line.decode("utf-8", "replace")])["fec"] or fec
    except OSError:
        pass
    return fec


def expected():
    """What wfb_drone.sh sends when nobody overrides it: {"mcs": 3, "fec": "8/12"}; empty without the script."""
    try:
        with open(os.path.join(_REPO, "real", "jetson", "wfb_drone.sh")) as f:
            txt = f.read()
    except OSError:
        return {}
    d = dict(re.findall(r"^[A-Z_]+=\$\{(WFB_[A-Z_]+):-([^}]*)\}", txt, re.M))
    try:
        return {"mcs": int(d["WFB_MCS"]), "fec": "%s/%s" % (d["WFB_VIDEO_K"], d["WFB_VIDEO_N"])}
    except (KeyError, ValueError):
        return {}


_FEC_CACHE = {}


def _fec_cached(path, parsed):
    """The SESSION line leaves the 64 KB tail after some minutes: look it up once per log file and keep it."""
    try:
        ino = os.stat(path).st_ino
    except OSError:
        return None
    if parsed["fec"]:
        _FEC_CACHE[path] = (ino, parsed["fec"])
    elif _FEC_CACHE.get(path, (None,))[0] != ino:
        _FEC_CACHE[path] = (ino, _session_fec(path))
    return _FEC_CACHE[path][1]


def summary(secs, fec=None):
    """Sums and averages over parsed seconds (parse()["seconds"])."""
    act = [s for s in secs if s["packets"] > 0]
    n = float(max(1, len(act)))
    ants = {}
    for s in act:
        for a in s["ants"]:
            ants.setdefault(a["id"], []).append(a)
    alist = [{"id": i, "rssi": int(round(sum(a["rssi"] for a in v) / float(len(v)))),
              "snr": int(round(sum(a["snr"] for a in v) / float(len(v))))} for i, v in sorted(ants.items())]
    frags = sum(s["frags"] for s in act)
    mcs = [a["mcs"] for s in act for a in s["ants"]]
    return {"seconds": len(secs), "active": len(act), "packets": int(sum(s["packets"] for s in act) / n),
            "kbps": int(sum(s["bytes"] for s in act) * 8 / 1000 / n), "lost": sum(s["lost"] for s in secs),
            "lost_seconds": sum(1 for s in secs if s["lost"]), "recovered": sum(s["recovered"] for s in secs),
            "raw_loss": round(100.0 * sum(s["frags_lost"] for s in act) / frags, 1) if frags else None,
            "undecodable": sum(s["undecodable"] for s in secs), "ants": alist, "mcs": mcs[-1] if mcs else None,
            "rssi": max(a["rssi"] for a in alist) if alist else None,
            "snr": max(a["snr"] for a in alist) if alist else None, "fec": fec}


def judge(s, refused=False, age=0.0, want=None, no_card=False):
    """summary() -> (level, [reasons], advice)."""
    if no_card:
        return "off", ["the laptop's RTL8812 radio is not on USB"], "Plug it in, or use another USB port; the link comes back by itself."
    if age is None or age > OFF_AGE:
        return "off", ["the laptop's receiver is not running"], "Start it: sudo real/laptop/wfb_gs.sh start"
    if refused:
        return "bad", ["the laptop's radio refuses every packet"], "wfb_gs.sh resets it by itself; if not, replug the radio."
    if not s["active"]:
        return "off", ["nothing received"], ("Is the Jetson on and in wfb mode? Channel, link id and keys must be the same "
                                             "on both ends (docs/wfb-field.md).")
    if s["undecodable"] and not s["kbps"] and s["active"] >= 3:
        return "bad", ["packets arrive but cannot be decrypted"], "The keys of the two ends do not match (wfb_build_jetson.sh)."
    bad, weak, far, noisy = [], [], False, False
    # a link that just came up or went away: the last 3 s count more than the average
    if s.get("silent", 0) >= 3:
        bad.append("nothing received for %d s" % s["silent"])
        far = True
    for val, w, b, what in ((s["rssi"], WEAK_RSSI, BAD_RSSI, "signal %s dBm"), (s["snr"], WEAK_SNR, BAD_SNR, "SNR %s dB")):
        if val is not None and val <= w:
            (bad if val <= b else weak).append(what % val)
            far = True
    if s["lost_seconds"] >= WEAK_SEC:
        (bad if s["lost_seconds"] >= BAD_SEC else weak).append("picture hit in %d of %d s" % (s["lost_seconds"], s["seconds"]))
        noisy = True
    if s["raw_loss"] is not None and s["raw_loss"] >= WEAK_RAW:
        (bad if s["raw_loss"] >= BAD_RAW else weak).append("%.0f %% lost on air" % s["raw_loss"])
        noisy = True
    level = "bad" if bad else "weak" if weak else "good"
    advice = ""
    if far:
        advice = "Too far or blocked: come closer, point the laptop's antennas at the drone, clear the line of sight."
    elif noisy:
        advice = "Strong signal but lost packets: another network on the channel, or traffic over the tunnel. Close ssh copies."
    why = bad + weak
    for key, name in (("mcs", "MCS"), ("fec", "FEC")):
        if want and s.get(key) is not None and want.get(key) is not None and s[key] != want[key]:
            why.append("the Jetson sends %s %s, its script here says %s: not synced, or set in /etc/default/wfb-link"
                       % (name, s[key], want[key]))
    return level, why, advice


def link_quality(log_dir=LOG_DIR, window=WINDOW, now=None):
    """The link as the laptop sees it now. Never raises on missing or half-written logs."""
    now = time.monotonic() if now is None else now  # the clock of the log's time stamps
    vpath = os.path.join(log_dir, "video_rx.log")
    p = parse(_tail(vpath))
    secs = [s for s in p["seconds"] if now * 1000 - s["t"] <= window * 1000 + 500]
    age = max(0.0, now - p["seconds"][-1]["t"] / 1000.0) if p["seconds"] else None
    s = summary(secs, _fec_cached(vpath, p))
    s["silent"] = 0
    for x in reversed(secs):
        if x["packets"]:
            break
        s["silent"] += 1
    tun = [x for x in parse(_tail(os.path.join(log_dir, "tun_rx.log")))["seconds"] if now * 1000 - x["t"] <= window * 1000 + 500]
    up = [x for x in parse_tx(_tail(os.path.join(log_dir, "tun_tx.log"), 8192)) if now * 1000 - x["t"] <= 5500]
    s["tunnel_lost"] = sum(x["lost"] for x in tun)
    s["uplink_refused"] = sum(x["refused"] for x in up)
    refused = len(up) >= 3 and all(x["sent"] == 0 and x["refused"] > 0 for x in up[-3:])
    s["age"] = age
    sup = _tail(os.path.join(log_dir, "supervisor.log"), 400)
    no_card = bool(sup) and "no RTL8812 card" in sup[-1] and (age is None or age > OFF_AGE)
    s["level"], s["why"], s["advice"] = judge(s, refused, age, expected(), no_card)
    s["text"] = line(s)
    return s


def line(s):
    if s["level"] == "off" or not s["active"]:
        return "radio %s: %s" % (s["level"], "; ".join(s["why"]))
    t = "radio %s: %s dBm, SNR %s dB, %d pkt/s, %s %% lost on air, %d repaired, %d lost in %d s" % (
        s["level"], s["rssi"], s["snr"], s["packets"], s["raw_loss"], s["recovered"], s["lost"], s["seconds"])
    return t + ("; " + "; ".join(s["why"]) if s["why"] else "")


def report(log_dir=LOG_DIR, last=None):
    """Text for the measurement procedure: loss before and after FEC over the whole log, by signal strength."""
    out = []
    for name in ("video_rx", "tun_rx"):
        path = os.path.join(log_dir, name + ".log")
        p = parse(_tail(path, 1 << 26))
        secs = p["seconds"]
        if last and secs:
            secs = [s for s in secs if s["t"] > secs[-1]["t"] - last * 1000]
        act = [s for s in secs if s["packets"]]
        if not act:
            out.append("%s: no packets" % name)
            continue
        s = summary(act, p["fec"])
        m = len(act) / 60.0
        dead = len(secs) - len(act)
        out.append("%s: %.1f min with packets (+ %d s silent), MCS %s, FEC %s, %d pkt/s, %d kbit/s delivered" % (
            name, m, dead, s["mcs"], s["fec"], s["packets"], s["kbps"]))
        out.append("  lost on air %s %%, repaired %.1f/min, lost after FEC %.1f/min, seconds with loss %.1f %%" % (
            s["raw_loss"], s["recovered"] / m, s["lost"] / m, 100.0 * s["lost_seconds"] / len(act)))
        for lo, hi in ((-45, 0), (-55, -45), (-65, -55), (-75, -65), (-100, -75)):
            sel = [x for x in act if x["ants"] and lo <= max(a["rssi"] for a in x["ants"]) < hi]
            if len(sel) >= 5:
                q = summary(sel)
                out.append("  %4d..%4d dBm: %5d s, SNR %s dB, lost on air %s %%, after FEC %.1f/min" % (
                    lo, hi, len(sel), q["snr"], q["raw_loss"], q["lost"] / (len(sel) / 60.0)))
    tx = parse_tx(_tail(os.path.join(log_dir, "tun_tx.log"), 1 << 26))
    if tx:
        out.append("uplink since the last start: %.0f pkt/s, %d refused by the laptop's card" % (
            sum(x["sent"] for x in tx) / float(len(tx)), sum(x["refused"] for x in tx)))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="wfb-ng link statistics")
    ap.add_argument("--log-dir", default=LOG_DIR)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--last", type=float, default=None, help="seconds, with --report")
    a = ap.parse_args()
    if a.report:
        print(report(a.log_dir, a.last))
        return 0
    while True:
        q = link_quality(a.log_dir)
        print(q["text"] + ("\n  -> " + q["advice"] if q["advice"] and not a.watch else ""), flush=True)
        if not a.watch:
            return 0
        time.sleep(1)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
