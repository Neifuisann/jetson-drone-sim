#!/usr/bin/env python3
"""Fetch the FC's new flight logs over its USB-C and say which flight each one is.

Usage (FC on USB, disarmed, QGroundControl closed):
  python3 real/laptop/fc_logs.py                 every log not on the laptop yet -> data_bench/fclog/fc_<date>/<folder>_<file>.ulg
  python3 real/laptop/fc_logs.py --list          only show what is on the card and what is new
  python3 real/laptop/fc_logs.py --all-old-known mark everything on the card as already fetched (first use on a full card)
The console's "Download FC log" button runs the same thing.

Why: PX4 numbers logs for download in folder order, so the highest id is not the newest (2026-12-14: the crash was id 0), and without
a clock every log was dated 2000-01-01. Three flights on 2026-12-23 were matched to the console and the Jetson bags by hand.
  - the files are listed by path in the FC's shell and found among the download ids by their exact size
  - only the 8 newest boots and the 8 newest days are looked at
  - "new" = path + size not in data_bench/fclog/index.json. Nothing on the card is changed
  - logs under 1 MB are skipped (a boot without a flight); an open log is skipped too: disarm first
  - the logs of one boot are matched together to the armed times the console saw (same lengths within 2.5 s, one clock offset within
    3 s), which gives the wall clock time and the Jetson's clock, the name of its Jetson bag
With UXRCE_DDS_SYNCC 1 the FC takes the time from the Jetson: later logs are in /log/<date>/<time>.ulg (docs/kakute-h7.md).
"""
import argparse
import glob
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import preflight as pf  # noqa: E402

OUT = os.path.join(pf.REPO, "data_bench", "fclog")
INDEX = os.path.join(OUT, "index.json")
CARD = "/fs/microsd/log"
MIN_B = 1000000
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def shell(m, cmd, wait=4.0):
    """Run one NuttShell command over MAVLink (read-only commands only)."""
    flags = 2 | 4 | 16  # RESPOND | EXCLUSIVE | MULTI
    data = list((cmd + "\n").encode())
    m.mav.serial_control_send(10, flags, 0, 0, len(data), data + [0] * (70 - len(data)))
    out, t_end = b"", time.time() + wait
    while time.time() < t_end:
        r = m.recv_match(type="SERIAL_CONTROL", blocking=True, timeout=0.3)
        if r and r.count:
            out += bytes(bytearray(r.data[:r.count]))
            t_end = time.time() + 1.0
        elif r is None:
            m.mav.serial_control_send(10, flags, 0, 0, 0, [0] * 70)
    return _ANSI.sub("", out.decode(errors="replace"))


def parse_ls(txt):
    """'ls -l' of NuttX -> [(name, size or None for a folder)]."""
    out = []
    for ln in txt.replace("\r", "").split("\n"):
        q = re.match(r"\s*([d-])[rwx-]{9}\s*(\d+)\s+(\S+)\s*$", ln)
        if q:
            out.append((q.group(3).rstrip("/"), None if q.group(1) == "d" else int(q.group(2))))
    return out


def card_logs(run, newest=8):
    """run(cmd) -> text. -> {'sess265/log100.ulg': size} of the newest boots and days. One listing takes 1-2 s, and a full card
    has over 100 folders."""
    logs = {}
    dirs = [d for d, size in parse_ls(run("ls -l %s" % CARD)) if size is None]
    boots = sorted((d for d in dirs if re.match(r"^sess\d+$", d)), key=lambda d: int(d[4:]))
    for d in boots[-newest:] + sorted(d for d in dirs if re.match(r"^\d{4}-\d\d-\d\d$", d))[-newest:]:
        for f, n in parse_ls(run("ls -l %s/%s" % (CARD, d))):
            if n is not None and f.endswith(".ulg"):
                logs["%s/%s" % (d, f)] = n
    return logs


def match_ids(new, entries):
    """new: {path: size}, entries: {id: size}. -> {path: id}; only when exactly one id has that size."""
    return {p: ids[0] for p, n in new.items() for ids in [[i for i, s in entries.items() if s == n]] if len(ids) == 1}


def armed_times(path):
    """[(start s, length s)] of the armed times in a ULog."""
    from pyulog import ULog
    q = [d for d in ULog(path, ["vehicle_status"]).data_list if d.name == "vehicle_status"]
    out, t0 = [], None
    if not q:
        return out
    t, a = q[0].data["timestamp"] / 1e6, q[0].data["arming_state"]
    for i in range(len(t)):
        if a[i] == 2 and t0 is None:
            t0 = t[i]
        elif a[i] != 2 and t0 is not None:
            out.append((float(t0), float(t[i] - t0)))
            t0 = None
    if t0 is not None:
        out.append((float(t0), float(t[-1] - t0)))
    return out


def console_armed(days=30):
    """Armed times seen by the console: [{wall, jetson, len, session}], newest session last."""
    out = []
    for f in sorted(glob.glob(os.path.join(pf.REPO, "data_bench", "flight_sessions", "*", "console.jsonl"))):
        if time.time() - os.path.getmtime(f) > days * 86400:
            continue
        cur = None
        for ln in open(f, errors="replace"):
            if '"arming_state"' not in ln:
                continue
            try:
                j = json.loads(ln)
                fl = j["data"]
                s = fl["vio_px4"]["fc"]["status"]
            except (ValueError, KeyError, TypeError):
                continue
            if not isinstance(s, dict) or s.get("age", 9) > 3.0:
                continue
            armed = s.get("arming_state") == 2
            if armed and cur is None:
                cur = {"wall": j["t"], "jetson": fl.get("jetson_clock_s"), "session": os.path.basename(os.path.dirname(f))}
            elif not armed and cur is not None:
                out.append(dict(cur, len=j["t"] - cur["wall"]))
                cur = None
    return out


def match_boot(arms, seen, tol_len=2.5, tol_t=3.0):
    """Match all armed times of one boot at once. arms: [(start, length)] on the FC's clock, which runs through one boot, so one
    offset (wall - FC time) must fit them all. -> {index in arms: console flight}. Length alone mixed up flights of 109 and 111 s."""
    best = (0, 0.0, {})
    for t0, n0 in arms:
        for c0 in seen:
            if n0 < 5.0 or abs(c0["len"] - n0) > tol_len:
                continue
            off, hit, err = c0["wall"] - t0, {}, 0.0
            for i, (t, n) in enumerate(arms):
                q = [(abs(c["wall"] - t - off), k) for k, c in enumerate(seen)]
                if q and min(q)[0] <= tol_t:  # by time only: the console can miss the end of a flight
                    hit[i], err = seen[min(q)[1]], err + min(q)[0] + min(5.0, abs(seen[min(q)[1]]["len"] - n))
            if (len(hit), -err) > (best[0], -best[1]):
                best = (len(hit), err, hit)
    return best[2]


def describe(arms, hits):
    """arms of one log, hits: {index in arms: console flight}."""
    if not arms:
        return {"armed_s": [], "text": "never armed"}
    d = {"armed_s": [round(n, 1) for _t, n in arms], "arm_t": [round(t, 1) for t, _n in arms]}
    txt = "armed " + ", ".join("%.0f s" % n for _t, n in arms)
    if hits:
        c = hits[min(hits)]
        d.update(wall=round(c["wall"], 1), jetson=c["jetson"], session=c["session"])
        txt += ", flown %s (console %s)" % (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(c["wall"])), c["session"])
        if c["jetson"]:
            txt += ", Jetson clock %s" % time.strftime("%Y%m%d_%H%M%S", time.gmtime(c["jetson"]))
    return dict(d, text=txt)


def label(ix, seen):
    """Fill in which flight each fetched log is, boot by boot."""
    boots = {}
    for p in ix:
        if ix[p].get("arm_t"):
            boots.setdefault(p.split("/")[0], []).append(p)
    for ps in boots.values():
        arms = [(p, t, n) for p in sorted(ps) for t, n in zip(ix[p]["arm_t"], ix[p]["armed_s"])]
        hit = match_boot([(t, n) for _p, t, n in arms], seen)
        for p in ps:
            k0 = [i for i, a in enumerate(arms) if a[0] == p]
            ix[p].update(describe([arms[i][1:] for i in k0], {i: hit[i] for i in k0 if i in hit}))


def load_index():
    try:
        with open(INDEX) as f:
            return json.load(f)
    except (IOError, OSError, ValueError):
        return {}


def save_index(ix):
    os.makedirs(OUT, exist_ok=True)
    with open(INDEX + ".tmp", "w") as f:
        json.dump(ix, f, indent=1, sort_keys=True)
    os.replace(INDEX + ".tmp", INDEX)


def fetch_new(fc, say=print, only_list=False, mark_known=False):
    """-> (ok, summary, [paths])"""
    hb = fc.m.recv_match(type="HEARTBEAT", blocking=True, timeout=3.0)
    if hb is not None and hb.base_mode & 128:
        return False, "the FC is armed: disarm first", []
    say("reading the log list on the FC")
    logs = card_logs(lambda c: shell(fc.m, c))
    if not logs:
        return False, "no logs found on the FC's card (is QGroundControl open?)", []
    ix = load_index()
    new = {p: n for p, n in logs.items() if ix.get(p, {}).get("size") != n}
    if mark_known:
        for p, n in new.items():
            ix[p] = {"size": n, "file": None}
        save_index(ix)
        return True, "%d logs marked as already fetched" % len(new), []
    big = {p: n for p, n in new.items() if n >= MIN_B}
    say("%d logs on the card, %d new, %d of them over 1 MB: %s" % (
        len(logs), len(new), len(big), ", ".join("%s %.1f MB" % (p, n / 1e6) for p, n in sorted(big.items())) or "-"))
    if only_list:
        return True, "%d new" % len(big), []
    if not big:
        return True, "no new flight log on the FC", []
    ids = match_ids(big, {i: e.size for i, e in pf.fc_log_entries(fc).items()})
    seen, got, bad = console_armed(), [], [p for p in big if p not in ids]
    d = os.path.join(OUT, "fc_%s" % time.strftime("%Y%m%d"))
    for p in sorted(ids):
        path, m = pf.fc_log_download(fc, log_id=ids[p], out_dir=d, progress=say, name=p.replace("/", "_"))
        if path is None:
            bad.append(p)
            say("%s: %s" % (p, m))
            continue
        try:
            info = describe(armed_times(path), {})
        except Exception as e:  # noqa: BLE001  a damaged log still counts as fetched
            info = {"text": "could not be read: %s" % e}
        ix[p] = dict(info, size=big[p], file=os.path.relpath(path, pf.REPO))
        save_index(ix)
        got.append(p)
    label(ix, seen)
    save_index(ix)
    for p in got:
        say("%s: %s" % (ix[p]["file"], ix[p]["text"]))
    s = "%d new FC log%s" % (len(got), "" if len(got) == 1 else "s")
    if bad:
        s += ", NOT fetched: %s (still open, or two of the same size)" % ", ".join(sorted(bad))
    return bool(got) or not bad, s, [os.path.join(pf.REPO, ix[p]["file"]) for p in got]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--all-old-known", action="store_true")
    a = ap.parse_args()
    fc = pf.Fc()
    try:
        ok, m, _p = fetch_new(fc, only_list=a.list, mark_known=a.all_old_known)
    finally:
        fc.close()
    print(m)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
