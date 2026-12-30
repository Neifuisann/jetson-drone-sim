#!/usr/bin/env python3
"""Offline comparison of wfb-ng settings (MCS, FEC k/n, end-of-frame timeout -T) for the belly video.

Why: the radio is rarely on the desk, and "a bigger FEC" or "a lower MCS" can make the picture worse (more
airtime, longer queue). This plays the same bursty radio against every candidate and counts what the pilot sees:
broken pictures, freezes, and how late a complete frame arrives. docs/wfb-field.md "FEC and MCS, simulated".

    python3 real/laptop/wfb_fec_sim.py                      # the table in the doc (about 4 min)
    python3 real/laptop/wfb_fec_sim.py --minutes 4 --only 4/6 8/12
    python3 real/laptop/wfb_fec_sim.py --real 60            # same traffic through the real wfb_tx / wfb_rx (no root,
                                                            # no radio, wfb_tx -D and wfb_rx -a), to check the model

Model, one Jetson radio sending two streams through one first-in first-out driver queue:
  - video: 30 fps H.264, 3 Mbit/s, an I-frame every 15 frames, 5x the size of a P-frame; 1400 B RTP packets
  - tunnel: 1.5 Mbit/s at 15 bursts/s, FEC 1/2 (every packet twice): IR preview + HTTP, the rate in the log
  - airtime per packet: 802.11n HT20, preamble + symbols + the average channel-access wait, no ACK and no retry
  - driver queue 64 frames (NR_XMIT_EXTBUFF, rtl8812eu include/rtw_xmit.h); when it is full a packet waits up to
    2.4 ms and is then thrown away without an error (monitor_alloc_mgtxmitframe, core/rtw_xmit.c)
  - loss: single packets at random (collisions) + rare outages that swallow everything on air for a few ms.
    Both are fitted to the 46 min of receiver log of 2026-12-23 (CHANNELS below), at MCS 3 and FEC 4/6. The outage
    length is the uncertain part: a per-second log does not show it, so the ranking is checked with 2 ms and 8 ms.
  - receiver: wfb_rx's rules (rx.cpp): packets without a gap go out at once, a gap waits for k of n, a block that
    cannot be repaired is given up when a later block is complete or after wfb_rx -T.
Not in the model: a change of MCS keeps the same loss. At -53 dBm that is right (30 dB of margin); at the edge of
the range a lower MCS loses less, which is what it is for.
"""
import argparse
import heapq
import math
import os
import random
import socket
import subprocess
import sys
import tempfile
import threading
import time

HT20_LGI = [6.5, 13.0, 19.5, 26.0, 39.0, 52.0, 58.5, 65.0]  # Mbit/s, one stream, long guard interval
# single-packet loss video / tunnel, outages per minute, mean outage in ms; fitted at FEC 4/6 MCS 3 (--fit)
CHANNELS = {
    "good": dict(pv=0.0080, pt=0.0215, per_min=11.0, ms=3.0),
    "bad": dict(pv=0.0270, pt=0.038, per_min=75.0, ms=3.0),
}
QUEUE = 64
QUEUE_WAIT = 0.0024
HDR = 24 + 9 + 16 + 3 + 4  # 802.11 header, wfb block header, auth tag, wfb packet header, FCS


def airtime(payload, mcs=3, short_gi=True, stbc=True):
    """Seconds one injected packet holds the channel, with DIFS and the mean backoff (CWmin 15)."""
    ndbps = HT20_LGI[mcs] * 4  # data bits per 4 us symbol
    nsym = math.ceil((16 + 8 * (payload + HDR) + 6) / ndbps)
    if stbc:
        nsym += nsym % 2
    pre = 36 + (4 if stbc else 0)
    return (pre + nsym * (3.6 if short_gi else 4.0) + 34 + 7.5 * 9) * 1e-6


def make_frames(minutes, kbps, fps=30, gop=15, ratio=5.0, rng=random, start=0.0, mtu=1400):
    """[(time, is_i, [packet sizes])]"""
    out = []
    p_bytes = kbps * 1000 / 8 / fps * gop / (gop - 1 + ratio)
    for i in range(int(minutes * 60 * fps)):
        isi = i % gop == 0
        n = p_bytes * (ratio if isi else 1.0) * rng.lognormvariate(0, 0.15)
        full, rest = divmod(int(n), mtu)
        out.append((start + i / fps, isi, [mtu] * full + ([rest] if rest > 20 else [])))
    return out


class Rx:
    """wfb_rx's block logic (rx.cpp process_packet / flush) for one stream."""

    def __init__(self, k, timeout=0.0):
        self.k, self.timeout = k, timeout
        self.ring = []       # [block, {frag: item}, next_to_send, alloc time]
        self.last = -1
        self.out = []        # (time, item)

    def _give(self, b, t):
        for f in range(b[2], self.k):
            if f in b[1]:
                self.out.append((t, b[1][f]))

    def expire(self, t):
        while self.timeout > 0 and self.ring and t >= self.ring[0][3] + self.timeout:
            b = self.ring.pop(0)
            self._give(b, b[3] + self.timeout)

    def packet(self, t, block, frag, items):
        """items: the k data items of this block (what FEC would rebuild)."""
        self.expire(t)
        b = next((x for x in self.ring if x[0] == block), None)
        if b is None:
            if block <= self.last:
                return
            for nb in range(max(self.last + 1, block - 39), block + 1):
                self.ring.append([nb, {}, 0, t])
            self.last = block
            while len(self.ring) > 40:
                self._give(self.ring.pop(0), t)
            b = self.ring[-1]
        if frag in b[1]:
            return
        b[1][frag] = items[frag] if frag < self.k else None
        if b is self.ring[0]:
            while b[2] < self.k and b[2] in b[1]:
                self.out.append((t, b[1][b[2]]))
                b[2] += 1
            if b[2] == self.k:
                self.ring.pop(0)
                return
        if len(b[1]) >= self.k:
            while self.ring[0] is not b:
                self._give(self.ring.pop(0), t)
            for f in range(b[2], self.k):
                self.out.append((t, items[f]))
            self.ring.pop(0)


def simulate(k=4, n=6, mcs=3, short_gi=True, tx_t=0, rx_t=0, kbps=3000, tun_kbps=1500, channel="good",
             minutes=10.0, seed=1, burst_ms=None, tun_n=2, ratio=5.0):
    """Play `minutes` of traffic; returns the numbers the table prints. tx_t / rx_t: wfb_tx -T / wfb_rx -T in ms."""
    ch = dict(CHANNELS[channel])
    if burst_ms:  # keep the total dead time, change how it is cut up
        ch["per_min"] *= ch["ms"] / burst_ms
        ch["ms"] = burst_ms
    rng, crng = random.Random(seed), random.Random(seed + 1000)
    frames = make_frames(minutes, kbps, rng=rng)
    tun = make_frames(minutes, tun_kbps, fps=15, rng=rng, start=0.011, ratio=3.0)
    outages, t = [], 0.0
    while t < minutes * 60:
        t += crng.expovariate(ch["per_min"] / 60)
        outages.append((t, t + crng.expovariate(1000 / ch["ms"])))
    # arrivals at the two wfb_tx sockets
    ev = []
    for fi, (t0, _i, sizes) in enumerate(frames):
        for pi, s in enumerate(sizes):
            heapq.heappush(ev, (t0 + pi * 30e-6, len(ev), "v", (fi, pi, s)))
    for fi, (t0, _i, sizes) in enumerate(tun):
        for pi, s in enumerate(sizes):
            heapq.heappush(ev, (t0 + pi * 30e-6, len(ev), "t", (fi, pi, s)))
    seq = len(ev)
    busy = 0.0                     # when the radio has sent all it has
    done = []                      # send times of the queued packets (first in, first out)
    vt = tt = 0.0                  # when each wfb_tx can take its next packet
    air_used = drops = 0
    rx_v, rx_t_ = Rx(k, rx_t / 1e3), Rx(1)
    block, items, frag, biggest, tb = 0, [], 0, 0, 0
    close_at = None
    oi = 0
    frags = frags_lost = tun_frags = tun_lost = 0
    pending = []                   # deliveries (time, stream, block, frag, items), in time order by construction

    def radio(t, size, p_single):
        """Queue one packet at t; returns (when wfb_tx is free again, end of the packet on air or None if lost)."""
        nonlocal busy, air_used, drops, oi
        while done and done[0] <= t:
            done.pop(0)
        if len(done) >= QUEUE:
            free = done[len(done) - QUEUE]
            if free - t > QUEUE_WAIT:
                drops += 1
                return t + QUEUE_WAIT, None
            t = free
        a = airtime(size, mcs, short_gi)
        s = max(t, busy)
        busy = s + a
        air_used += a
        done.append(busy)
        while oi < len(outages) and outages[oi][1] < s:
            oi += 1
        lost = crng.random() < p_single or (oi < len(outages) and outages[oi][0] < busy)
        return t + 20e-6, (None if lost else busy)

    def send_v(t, item, size):
        nonlocal block, items, frag, biggest, frags, frags_lost
        items.append(item)
        biggest = max(biggest, size)
        todo = [size]
        if len(items) == k:
            todo += [biggest] * (n - k)
        cur = items
        for s in todo:
            t, end = radio(t, s, ch["pv"])
            frags += 1
            if end is None:
                frags_lost += 1
            else:
                pending.append((end, block, frag, cur))
            frag += 1
        if len(items) == k:
            block, items, frag, biggest = block + 1, [], 0, 0
        return t

    while ev:
        t, _s, kind, it = heapq.heappop(ev)
        if kind == "v":
            if vt > t:
                seq += 1
                heapq.heappush(ev, (vt, _s, kind, it))
                continue
            vt = send_v(t, it, it[2])
            close_at = vt + tx_t / 1e3
            if tx_t > 0 and items:
                heapq.heappush(ev, (close_at, seq, "c", close_at))
                seq += 1
        elif kind == "c":
            if it != close_at or not items:
                continue
            vt = send_v(max(t, vt), None, 0)
            close_at = vt + tx_t / 1e3
            if items:
                heapq.heappush(ev, (close_at, seq, "c", close_at))
                seq += 1
        else:
            if tt > t:
                heapq.heappush(ev, (tt, _s, kind, it))
                continue
            for f in range(tun_n):
                t, end = radio(t, it[2], ch["pt"])
                tun_frags += 1
                tun_lost += end is None
                if end is not None:
                    rx_t_.packet(end, tb, f, [it])
            tb += 1
            tt = t
    for end, b, f, cur in pending:
        rx_v.packet(end, b, f, cur)
    rx_v.expire(1e12)
    tun_total = sum(len(f[2]) for f in tun)
    res = score(frames, [(t, i) for t, i in rx_v.out if i is not None])
    res.update(air=100 * air_used / (minutes * 60), drops=drops / minutes,
               frag_loss=100 * frags_lost / max(1, frags), tun_loss=100 * tun_lost / max(1, tun_frags),
               tun_lost_min=(tun_total - len(rx_t_.out)) / minutes, frags_s=frags / minutes / 60)
    return res


def score(frames, out, fps=30, gop=15):
    """What the pilot gets. A frame counts when all its packets are there; after a hole the decoder shows nothing
    good until the next whole I-frame (bench_gui.video_pipe: output-corrupt=false), so that is one freeze."""
    got, when = {}, {}
    for t, (fi, _p, _s) in out:
        got[fi] = got.get(fi, 0) + 1
        when[fi] = max(when.get(fi, 0), t)
    lat, broken, shown, last_ok = [], 0, [], True
    lost_pkts = 0
    for fi, (t0, isi, sizes) in enumerate(frames):
        whole = got.get(fi, 0) == len(sizes)
        lost_pkts += len(sizes) - got.get(fi, 0)
        broken += not whole
        last_ok = whole if isi else (last_ok and whole)
        if whole:
            lat.append((when[fi] - t0) * 1e3)
        if last_ok:
            shown.append(when[fi])
    lat.sort()
    gaps = [b - a for a, b in zip(shown, shown[1:])]
    m = len(frames) / fps / 60
    return dict(lost_min=lost_pkts / m, broken_min=broken / m, freezes_min=sum(g > 0.1 for g in gaps) / m,
                frozen_pct=100 * (1 - len(shown) / len(frames)), p50=lat[len(lat) // 2], p95=lat[int(len(lat) * .95)],
                p99=lat[int(len(lat) * .99)], late_min=sum(x > 33.3 for x in lat) / m, worst=max(gaps) * 1e3)


# ---------------------------------------------------------------- the real wfb_tx / wfb_rx, without a radio

def find_bin(name):
    for d in (os.environ.get("WFB_BIN", ""), "/usr/local/bin", os.path.expanduser("~/src/wfb-ng")):
        p = os.path.join(d, name)
        if d and os.access(p, os.X_OK):
            return p
    return None


def _port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def real_run(k, n, tx_t=0, rx_t=0, seconds=30, mcs=3, channel="good", seed=1, kbps=3000, loss=True):
    """Video only, in real time: wfb_tx -D -> a small 'radio' here (airtime, loss) -> wfb_rx -a -> scored."""
    tools = [find_bin(b) for b in ("wfb_tx", "wfb_rx", "wfb_keygen")]
    if None in tools:
        raise RuntimeError("wfb_tx / wfb_rx / wfb_keygen not found")
    ch = CHANNELS[channel]
    rng = random.Random(seed)
    frames = make_frames(seconds / 60.0, kbps, rng=rng)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([tools[2]], cwd=tmp, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        p_in, p_air, p_agg, p_out = _port(), _port(), _port(), _port()
        air = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        air.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        air.bind(("127.0.0.1", p_air))
        sink = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sink.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        sink.bind(("127.0.0.1", p_out))
        air.settimeout(0.3)
        sink.settimeout(0.3)
        log = open(os.path.join(tmp, "rx.log"), "w")
        rx = subprocess.Popen([tools[1], "-K", "gs.key", "-a", str(p_agg), "-u", str(p_out), "-i", "7669",
                               "-R", "1048576", "-T", str(rx_t)], cwd=tmp, stdout=log, stderr=subprocess.DEVNULL)
        tx = subprocess.Popen([tools[0], "-K", "drone.key", "-u", str(p_in), "-D", str(p_air), "-k", str(k), "-n",
                               str(n), "-T", str(tx_t), "-i", "7669", "wlan0"], cwd=tmp,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        stop, out, sent = [False], [], []

        def radio():
            busy, dead_from, dead_to = 0.0, None, 0.0
            while not stop[0]:
                try:
                    d = air.recv(4096)
                except socket.timeout:
                    continue
                now = time.monotonic()
                s = max(now, busy)
                size = max(0, len(d) - 48)
                busy = s + airtime(size, mcs)
                if dead_from is None:
                    dead_from = now + 1.0
                while dead_to < s:
                    dead_from = max(dead_to, dead_from) + rng.expovariate(ch["per_min"] / 60)
                    dead_to = dead_from + rng.expovariate(1000 / ch["ms"])
                sent.append(size)
                if loss and size > 200 and (rng.random() < ch["pv"] or dead_from < busy):
                    continue  # the session key (small) always passes: this is about FEC
                w = busy - time.monotonic()
                if w > 0:
                    time.sleep(w)
                air.sendto(d, ("127.0.0.1", p_agg))

        def collect():
            while not stop[0]:
                try:
                    d = sink.recv(4096)
                except socket.timeout:
                    continue
                out.append((time.monotonic(), (int.from_bytes(d[:4], "big"), int.from_bytes(d[4:6], "big"), len(d))))

        th = [threading.Thread(target=f, daemon=True) for f in (radio, collect)]
        for x in th:
            x.start()
        time.sleep(0.6)
        src = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        warm = 0xFFFFFFFF
        for i in range(2 * k):  # the first packet carries the session key
            src.sendto(warm.to_bytes(4, "big") + bytes(100), ("127.0.0.1", p_in))
            time.sleep(0.02)
        base = time.monotonic() + 0.2
        for fi, (t0, _i, sizes) in enumerate(frames):
            w = base + t0 - time.monotonic()
            if w > 0:
                time.sleep(w)
            for pi, s in enumerate(sizes):
                src.sendto(fi.to_bytes(4, "big") + pi.to_bytes(2, "big") + bytes(max(0, s - 6)), ("127.0.0.1", p_in))
        time.sleep(0.6)
        stop[0] = True
        for x in th:
            x.join(2)
        for p in (tx, rx):
            p.terminate()
            p.wait(5)
        log.close()
        for s in (air, sink, src):
            s.close()
    res = score(frames, [(t - base, it) for t, it in out if it[0] != warm])
    res["frags_s"] = len(sent) / float(seconds)
    return res


COLS = (("air", "air %", 6, 1), ("lost_min", "lost pkt/min", 13, 1), ("freezes_min", "freezes/min", 12, 2),
        ("frozen_pct", "frozen %", 9, 2), ("p50", "p50 ms", 7, 1), ("p95", "p95", 6, 1), ("p99", "p99", 6, 1),
        ("late_min", ">33 ms/min", 11, 1), ("worst", "longest ms", 11, 0))
SETS = [  # k, n, mcs, wfb_tx -T, wfb_rx -T
    (4, 6, 3, 0, 0), (4, 6, 3, 1, 0), (8, 12, 3, 0, 0), (8, 12, 3, 1, 0), (8, 12, 3, 1, 25), (6, 10, 3, 1, 25),
    (4, 8, 3, 1, 25), (8, 14, 3, 1, 25), (8, 16, 3, 1, 25), (8, 12, 1, 1, 0), (8, 12, 2, 1, 0), (8, 12, 4, 1, 25)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--only", nargs="*", default=[], help="k/n values to keep, e.g. 4/6 8/12")
    ap.add_argument("--burst-ms", type=float, default=None, help="other outage length, the same total dead time")
    ap.add_argument("--channel", nargs="*", default=["good", "bad"], choices=list(CHANNELS))
    ap.add_argument("--fit", action="store_true", help="print the numbers the log of 2026-12-23 is compared with")
    ap.add_argument("--real", type=float, default=0, metavar="SECONDS", help="run the real wfb_tx/wfb_rx this long each")
    a = ap.parse_args()
    if a.fit:
        for c in a.channel:
            r = simulate(channel=c, minutes=a.minutes, burst_ms=a.burst_ms)
            print("%-5s video loss %.2f %%, %.1f lost/min after FEC | tunnel loss %.2f %%, %.1f lost/min | %.0f frags/s"
                  % (c, r["frag_loss"], r["lost_min"], r["tun_loss"], r["tun_lost_min"], r["frags_s"]))
        print("log   good: 0.93 %, 9.8/min | 2.38 %, 14.3/min | 454; bad: 3.53 %, 67.8/min | 4.72 %, 115/min")
        return
    for c in a.channel:
        print("\nchannel '%s'%s" % (c, " (real wfb_tx/wfb_rx, video only)" if a.real else ""))
        print("%-22s" % "FEC  MCS  tx-T rx-T" + "".join("%*s" % (w, h) for _k, h, w, _d in COLS))
        for k, n, mcs, tt, rt in SETS:
            if a.only and "%d/%d" % (k, n) not in a.only:
                continue
            if a.real:
                rs = [real_run(k, n, tt, rt, a.real, mcs, c)]
            else:
                rs = [simulate(k, n, mcs, True, tt, rt, channel=c, minutes=a.minutes, seed=s + 1, burst_ms=a.burst_ms)
                      for s in range(a.seeds)]
            r = {x: (max if x == "worst" else lambda v: sum(v) / len(v))([q[x] for q in rs]) for x in rs[0]}
            print("%-22s" % ("%d/%-3d  %d    %d   %d" % (k, n, mcs, tt, rt)) + "".join(
                "%*s" % (w, "-" if x not in r else "%.*f" % (d, r[x])) for x, _h, w, d in COLS), flush=True)


if __name__ == "__main__":
    sys.exit(main())
