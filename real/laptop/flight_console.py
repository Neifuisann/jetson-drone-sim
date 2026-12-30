#!/usr/bin/env python3
"""Drone Flight Console: pre-flight checks with fixes, VIO/lidar supervisor for flight, belly + IR
video, VIO/EKF map with home point and return line, obstacles + depth, live FC/Battery HUD, and logging,
in one window. DJI-style screen (docs/flight-console.md "Screen"): one big view (belly / map / IR /
obstacles; click a tile or press 1-4), top status bar, warnings, attitude ball with home direction and near
obstacles, flight numbers (distance / height to home, speeds, AGL). Home = EKF position when the FC arms.
Desktop icon "Drone Flight Console" (real/laptop/field_start.sh --flight: Jetson clock + link first), or:

    python3 real/laptop/flight_console.py

Order of a flight day (docs/flight-console.md):
  1 Run checks       laptop link (wfb radio or 5 GHz Hotspot), Jetson (scripts in sync, D430, USB-TTL to
                     the FC, services, disk), FC over its USB-C on this laptop (pre-arm, sensors, battery,
                     RC + kill switch, critical params, smooth_move profile, last motor test) or over DDS.
                     Problems first: what is wrong, what to do, the Fix button beside it, the full text. "Copy all"
                     and <session>/checks_<time>.txt have the whole report. Checks are real/laptop/preflight.py.
  2 Motor test       props OFF: each motor alone at 15 % for 2 s; it must draw current (log67's motor 1
                     drew none at full command). Once per day / after any crash.
  3 Start VIO        Jetson: vio_bench.sh --px4 --lidar --supervisor [--lidar-map <map>.npz]
                     (pos_supervisor.py / vio_px4.py -> EKF2, depth + lidar -> obstacle_px4.py -> collision
                     prevention). Keep the drone still until "initialised". Battery, FC state / RC, VIO -> FC,
                     EKF, and Obstacles auto-update live at 5 Hz over persistent HTTP/1.1 Keep-Alive (and
                     refresh live check-table rows in-place without resetting static USB parameter checks).
  4 Start flight log ros2 bag on the Jetson (bench_ctl.py FLIGHT_TOPICS, max 600 s). The console also writes
                     data_bench/flight_sessions/<time>/console.jsonl (checks, actions, 1 Hz VIO/EKF/FC/obstacle
                     state), which survives a Jetson that dies in a crash as long as the link was up.
  5 After landing    Stop flight log, Copy last recording (cable), Download FC log (FC USB on this laptop).
HOLDOVER means the supervisor propagates the EKF without an independent position fix.
A fresh publication and q >= 50 do not imply fresh tracking. See position_status.py.
The FC is never armed or changed from here except by the Fix / Motor test buttons, each after a
confirmation; parameter fixes dump a backup to real/params/fc_backup first.
"""
import base64
import collections
import html
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fc_logs  # noqa: E402
import preflight as pf  # noqa: E402
from position_status import position_announcement, position_status, status_age, waiting_on_ground  # noqa: E402
# RTH cruise height: RTH climbs to this (or keeps a higher current height, capped at 2.5 m in rth.py) before flying
# home, so low furniture is under it (pilot request after flight #10, 2026-12-19; was 1.05 m). No upward sensor.
RTH_HEIGHT_M = 1.5
from bench_gui import BELLY_PORT, IR_PORT, IrPoller, Link, Poller, lab, video_pipe  # noqa: E402
from wfb_stats import link_quality  # noqa: E402

REPO = pf.REPO
UNKNOWN = 65535
ALT_DEFAULT = pf.VIO_ALTERNATE  # "dots" checkbox; preflight.py's "Start VIO" fix uses the same (docs/flight-console.md)
DEFAULT_LIDAR_MAP = "auto"

_TTS_BACKENDS = (
    ("spd-say", ("-r", "-10")),
    ("espeak-ng", ("-s", "155")),
    ("espeak", ("-s", "155")),
)


def _find_tts_cmd(which_fn=None):
    """Find first available non-blocking Linux TTS backend: spd-say -> espeak-ng -> espeak."""
    wfn = shutil.which if which_fn is None else which_fn
    for bin_name, extra_args in _TTS_BACKENDS:
        exe = wfn(bin_name)
        if exe:
            return [exe] + list(extra_args)
    return None


def say(text, which_fn=None, popen_fn=None):
    """Non-blocking spoken callout using spd-say / espeak-ng / espeak fallback."""
    if not text or os.environ.get("FLIGHT_CONSOLE_MUTE") == "1":
        return False
    cmd = _find_tts_cmd(which_fn=which_fn)
    if not cmd:
        return False
    pfn = subprocess.Popen if popen_fn is None else popen_fn
    try:
        pfn(cmd + [str(text)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except OSError:
        return False


def map_note(am):
    """(text, trusted) for a matched lidar map, from auto_map in .vio_px4.json; ("", False) while none is matched.
    auto_map_*.npz are the small maps the drone builds in one flight: flight #13 locked one and had no lidar position beyond
    ~4 m from home. `lock` is "checking" until a second look has confirmed the first match, which can be ~1 m off."""
    if not isinstance(am, dict) or am.get("status") not in ("matched", "updating"):
        return "", False
    if am.get("lock") == "checking":
        return "checking the match, wait", False
    if str(am.get("active_map") or "").startswith("auto_map_"):
        return "SMALL MAP: stay within 4 m", False
    return "", True


def rth_note(rth_d):
    """Where RTH is heading, from rth.py status_dict: next breadcrumb, detour points, how long it has found no way."""
    bits = []
    cr = rth_d.get("crumb")
    if isinstance(cr, (list, tuple)) and cr:
        bits.append("crumb %d" % int(_num(cr[0], 0)))
    dt = rth_d.get("detour")
    if isinstance(dt, (list, tuple)) and dt:
        bits.append("detour %d pt" % len(dt))
    nw = _num(rth_d.get("no_way_s"))
    if nw is not None and nw >= 1.0:
        bits.append("NO WAY %.0f s" % nw)
    return "".join(", " + b for b in bits)


def concise_rth_reason(raw_reason):
    """Translate internal executive/RTH reason strings into short pilot-clear spoken phrases."""
    raw = str(raw_reason or "").strip()
    if not raw:
        return ""
    parts = [p.strip() for p in raw.split(";") if p.strip()]
    spoken = []
    for p in parts:
        pl = p.lower()
        msg = None
        if "lidar odometry alone" in pl:
            msg = "V I O not ready"
        elif "vio_ok" in pl or "vio/supervisor" in pl:
            if "holdover" in pl:
                msg = "no position, holdover"
            elif "src=none" in pl or "lost" in pl:
                msg = "no position"
            elif "lag=" in pl and ("200" in pl or "stale" in pl):
                msg = "V I O stale"
            else:
                msg = "no position"
        elif "airborne" in pl or "not_airborne" in pl:
            if "disarmed" in pl:
                msg = "disarmed"
            elif "stale" in pl:
                msg = "no F C status"
            else:
                msg = "not airborne"
        elif "posctl_sb_mid" in pl or "not_posctl" in pl:
            if "failsafe" in pl:
                msg = "failsafe active"
            elif "sb" in pl and "aux" in pl:
                msg = "switch S B not middle"
            else:
                msg = "not in position mode"
        elif "sticks_centered" in pl or "sticks_not_centered" in pl or "not centered" in pl:
            msg = "sticks not centered"
        elif "local_pos" in pl:
            msg = "no local position"
        elif "home_valid" in pl or "home_invalid" in pl or "home position not captured" in pl:
            msg = "no home point"
        elif "depth camera" in pl or "depth_camera" in pl:
            msg = "depth camera silent"
        elif "obs_fresh" in pl or "obstacle bins missing" in pl:
            msg = "no obstacle data"
        elif "no_critical_obstacle" in pl or "nearest obstacle" in pl:
            msg = "obstacle too close"
        elif "battery" in pl:
            msg = "critical battery"
        elif "geofence" in pl:
            msg = "outside geofence"
        elif "home blocked" in pl:
            msg = "home blocked"
        elif "route blocked" in pl or "dead end" in pl or "no clear detour" in pl:
            msg = "path blocked"
        elif "ekf reset" in pl or "position jump" in pl:
            msg = "E K F reset"
        elif "sc switch" in pl:
            msg = "switch cancelled"
        elif "stick" in pl and "override" in pl:
            msg = "pilot stick override"
        elif "mode changed" in pl or "sb switch" in pl:
            msg = "mode changed"
        elif "http_cancel" in pl or "operator_cancel" in pl:
            msg = "operator cancelled"
        elif "pad lost" in pl:
            msg = "pad lost"
        elif "range edge" in pl or "range unstable" in pl:
            msg = "range jump"
        elif "forward sector unknown" in pl:
            msg = "forward sector unknown"
        elif "landing spot blocked" in pl:
            msg = "landing spot blocked"
        elif "landing spot not clear" in pl:
            msg = "landing spot not clear"
        elif "fc heartbeat" in pl:
            msg = "F C link lost"
        elif "disarmed" in pl:
            msg = "disarmed"
        if msg and msg not in spoken:
            spoken.append(msg)
        if len(spoken) >= 2:
            break
    if spoken:
        return ", ".join(spoken)
    # Compact fallback: strip technical key=val clutter
    cleaned = re.sub(r"\([^)]*\)", "", raw).strip()
    cleaned = re.sub(r"[_:]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:48]


class VoiceAnnouncer(object):
    """Non-blocking, rate-limited spoken callout dispatcher with spd-say/espeak-ng/espeak fallback.

    Headless-testable via injectable `speaker_fn`, `which_fn`, `popen_fn`, and `clock_fn`.
    When `speaker_fn` is None, routes through module-level `flight_console.say` so existing
    headless tests that patch `flight_console.say` remain 100% silent and compatible.
    """

    def __init__(self, speaker_fn=None, which_fn=None, popen_fn=None, clock_fn=None,
                 min_repeat_s=4.0, min_gap_s=0.5, enabled=True):
        self._speaker_fn = speaker_fn
        self._which_fn = which_fn
        self._popen_fn = popen_fn
        self._clock = time.monotonic if clock_fn is None else clock_fn
        self.min_repeat_s = float(min_repeat_s)
        self.min_gap_s = float(min_gap_s)
        self.enabled = bool(enabled)
        self._lock = threading.Lock()
        self._last_by_key = {}
        self._last_any_t = -1e9
        self.history = []

    def speak(self, key, text, priority=False, cooldown_s=None, now=None):
        """Speak `text` if rate limits allow. Returns True if dispatched, False if suppressed."""
        if not self.enabled or not text:
            return False
        t = float(self._clock()) if now is None else float(now)
        cd = self.min_repeat_s if cooldown_s is None else float(cooldown_s)
        with self._lock:
            last_k = self._last_by_key.get(key)
            if last_k is not None and (t - last_k) < cd:
                return False
            if (not priority) and (t - self._last_any_t) < self.min_gap_s:
                return False
            self._last_by_key[key] = t
            self._last_any_t = t
            self.history.append((t, str(key), str(text)))
        if self._speaker_fn is not None:
            self._speaker_fn(str(text))
            return True
        if self._which_fn is not None or self._popen_fn is not None:
            return say(str(text), which_fn=self._which_fn, popen_fn=self._popen_fn)
        return say(str(text))


class RthVoiceMonitor(object):
    """Detects RTH state transitions and critical low battery from /flight snapshots (Handover #3).

    Covers: started, refused (+ concise reason), holding (+ reason), resumed, cancelled, landing,
    and sustained critical low battery. Pure Python, zero Qt dependency for clean headless tests.
    """

    def __init__(self, crit_bat_v_cell=3.50, crit_bat_clear_v_cell=3.58,
                 crit_bat_debounce_s=1.5, crit_bat_repeat_s=10.0,
                 crit_bat_hard_loaded_v_cell=3.30):
        self.crit_bat_v_cell = float(crit_bat_v_cell)
        self.crit_bat_clear_v_cell = float(crit_bat_clear_v_cell)
        self.crit_bat_debounce_s = float(crit_bat_debounce_s)
        self.crit_bat_repeat_s = float(crit_bat_repeat_s)
        self.crit_bat_hard_loaded_v_cell = float(crit_bat_hard_loaded_v_cell)
        self._last_state = "IDLE"
        self._last_active_mode = "none"
        self._last_target_mode = "none"
        self._last_cmd_seq = 0
        self._last_event_tail = None
        self._was_rth_context = False
        self._map_said = None
        self._esc_since = None
        self._crit_bat_since = None
        self._crit_bat_last_spoken = -1e9
        self._crit_bat_active = False
        self._short_since = None
        self._short_said = -1e9
        self._obs_bad = (None, 0.0)

    @staticmethod
    def _tail_is_rth_refusal(ev_tail):
        if not ev_tail:
            return False
        el = str(ev_tail).lower()
        return ("rth refused" in el) or ("rth entry rejected" in el)

    @staticmethod
    def _is_rth_refusal(ob):
        events = ob.get("events") if isinstance(ob.get("events"), (list, tuple)) else []
        for ev in reversed(events[-4:]):
            el = str(ev).lower()
            if "rth refused" in el or "rth entry rejected" in el:
                return True
            if "mission entry rejected" in el:
                return False
        lr = str(ob.get("last_reason") or "").lower()
        return "rth" in lr or ("mission" not in lr)

    @staticmethod
    def _is_rth_entering(ob):
        tm = str(ob.get("target_mode") or "").lower()
        if tm == "rth":
            return True
        if tm == "mission":
            return False
        rc_rth = ob.get("rc_rth") if isinstance(ob.get("rc_rth"), dict) else {}
        if rc_rth.get("active"):
            return True
        lr = str(ob.get("last_reason") or "").lower()
        if "rth" in lr:
            return True
        events = ob.get("events") if isinstance(ob.get("events"), (list, tuple)) else []
        for ev in reversed(events[-4:]):
            el = str(ev).lower()
            if "entering offboard (rth)" in el or "rth started" in el:
                return True
            if "entering offboard (mission)" in el:
                return False
        return False

    def _map_callout(self, v):
        out = []
        fc = v.get("fc") if isinstance(v, dict) and isinstance(v.get("fc"), dict) else {}
        land = fc.get("land") if isinstance(fc.get("land"), dict) else {}
        st = fc.get("status") if isinstance(fc.get("status"), dict) else {}
        if not (isinstance(v, dict) and status_age(v) < 3.5 and st.get("arming_state") == 2 and land.get("landed") is False):
            if st.get("arming_state") == 1:
                self._map_said = None
            return out
        am = v.get("auto_map") if isinstance(v.get("auto_map"), dict) else {}
        note, sure = map_note(am)
        key = (am.get("active_map"), sure)
        if am.get("status") in ("matched", "updating") and am.get("lock") != "checking" and key != self._map_said:
            self._map_said = key
            out.append(("map_lock", "Lidar map matched." if sure else "Small map only. Stay close.", True, 3.0))
        return out

    def _esc_callout(self, v, t):
        """On the ground with the battery on, but no ESC answers: PX4 refuses to arm and nothing says why. After a landing the FC stops
        for about 1 s while it erases its parameter flash; the ESCs take that for a lost signal and wait in their bootloader until
        the battery is unplugged (2026-12-23, flight #17; docs/gotchas.md)."""
        fc = v.get("fc") if isinstance(v, dict) and isinstance(v.get("fc"), dict) else {}
        st, fs, bat = [fc.get(k) if isinstance(fc.get(k), dict) else {} for k in ("status", "failsafe", "battery")]
        if not (isinstance(v, dict) and status_age(v) < 3.5 and st.get("arming_state") == 1 and (_num(bat.get("voltage_v")) or 0.0) > 10.0
                and "fd_motor_failure" in (fs.get("set") or [])):
            self._esc_since = None
            return []
        if self._esc_since is None or t < self._esc_since:
            self._esc_since = t
        if t - self._esc_since < 4.0:
            return []
        return [("esc_silent", "Motor controllers do not answer. Unplug the battery, wait, and plug it in again.", True, 30.0)]

    def _obstacle_callout(self, v, o, t):
        """Armed and the lidar is silent, or nothing sends obstacles at all: the drone then stops by itself, also under RTH, and nothing else
        says why. After 1.5 s, so one late state file stays quiet (25 of the 26 flown sessions since 2026-12-12 had not one such
        snapshot)."""
        fc = v.get("fc") if isinstance(v, dict) and isinstance(v.get("fc"), dict) else {}
        st = fc.get("status") if isinstance(fc.get("status"), dict) else {}
        bad = None
        if isinstance(v, dict) and status_age(v) < 3.5 and st.get("arming_state") == 2:
            if not isinstance(o, dict) or _age(o) >= 2.0:
                bad = ("obs_none", "No obstacle data. The drone does not see walls.")
            elif o.get("lidar_on") and not o.get("lidar"):
                bad = ("lidar_silent", "Lidar silent. Obstacles only seen in front.")
            elif (_num(o.get("lidar_bad_pct")) or 0.0) >= 15.0:
                bad = ("lidar_wire", "Lidar data damaged. Land and check the lidar wire.")
        if bad is None or bad[0] != self._obs_bad[0] or t < self._obs_bad[1]:
            self._obs_bad = (bad[0] if bad else None, t)
        if bad is None or t - self._obs_bad[1] < 1.5:
            return []
        return [(bad[0], bad[1], True, 15.0)]

    def update(self, ob, v_px4, now, obstacles=False):
        """Process one /flight snapshot. Returns list of (key, spoken_text, priority, cooldown_s).
        obstacles: the obstacle state of the snapshot, None when it has none; False = not asked."""
        t = float(now)
        out = [] if obstacles is False else self._obstacle_callout(v_px4, obstacles, t)

        # 1. RTH executive state transitions
        if isinstance(ob, dict) and _age(ob, 0.0) < 3.5:
            st = str(ob.get("state") or "IDLE")
            am = str(ob.get("active_mode") or "none").lower()
            tm = str(ob.get("target_mode") or "none").lower()
            cseq = int(_num(ob.get("cmd_seq"), self._last_cmd_seq))
            reason = str(ob.get("last_reason") or "")
            dry = bool(ob.get("dry_run", False))
            ev_list = ob.get("events") if isinstance(ob.get("events"), (list, tuple)) else []
            ev_tail = str(ev_list[-1]) if ev_list else None

            prev_st = self._last_state
            seq_changed = (cseq != self._last_cmd_seq)
            state_changed = (st != prev_st)
            event_changed = (ev_tail is not None and ev_tail != self._last_event_tail)

            in_rth_now = (
                st == "ACTIVE_RTH"
                or (st == "ENTERING" and self._is_rth_entering(ob))
                or (st in ("HOLDING", "LANDING") and (am == "rth" or self._was_rth_context))
            )

            # Started (ENTERING RTH or direct Mission -> ACTIVE_RTH handoff)
            if st == "ENTERING" and self._is_rth_entering(ob) and (state_changed or seq_changed):
                tag = "Return to home dry run started." if dry else "Return to home started."
                out.append(("rth_started", tag, True, 1.5))
                self._was_rth_context = True
            elif st == "ACTIVE_RTH" and state_changed:
                if prev_st == "HOLDING":
                    out.append(("rth_resumed", "Return to home resumed.", True, 1.5))
                elif prev_st != "ENTERING":
                    tag = "Return to home dry run started." if dry else "Return to home started."
                    out.append(("rth_started", tag, True, 1.5))
                self._was_rth_context = True
            # Refused (PREFLIGHT_FAIL — triggers on state entry, cmd_seq increment on repeated SC flip,
            # or a brand-new tail event explicitly reporting an RTH refusal; NEVER on unrelated tail
            # events like disarm / LIVE toggle / home capture while state stays PREFLIGHT_FAIL!)
            elif st == "PREFLIGHT_FAIL" and (
                ((state_changed or seq_changed) and self._is_rth_refusal(ob))
                or (event_changed and self._tail_is_rth_refusal(ev_tail))
            ):
                why = concise_rth_reason(reason)
                msg = ("Return to home refused: %s." % why) if why else "Return to home refused."
                out.append(("rth_refused", msg, True, 1.0))
                self._was_rth_context = False
            # Holding
            elif st == "HOLDING" and state_changed and (am == "rth" or self._was_rth_context):
                why = concise_rth_reason(reason)
                msg = ("Return to home holding: %s." % why) if why else "Return to home holding."
                out.append(("rth_holding", msg, True, 2.0))
                self._was_rth_context = True
            # Landing
            elif st == "LANDING" and state_changed:
                if "battery" in reason.lower():
                    out.append(("rth_landing", "Critical battery. Landing now.", True, 2.0))
                elif am == "rth" or self._was_rth_context:
                    out.append(("rth_landing", "Return to home landing.", True, 2.0))
                self._was_rth_context = False
            # Dry-run landing completes straight to IDLE ("dry-run: would command Auto.Land here")
            elif (st == "IDLE" and state_changed and prev_st == "ACTIVE_RTH"
                  and "auto.land" in reason.lower()):
                out.append(("rth_landing", "Return to home landing, dry run.", True, 2.0))
                self._was_rth_context = False
            # Cancelled
            elif st == "CANCELLED" and (state_changed or seq_changed) and (
                self._was_rth_context or prev_st in ("ENTERING", "ACTIVE_RTH", "HOLDING", "LANDING")
            ):
                why = concise_rth_reason(reason)
                if why and why not in ("operator cancelled", "switch cancelled"):
                    msg = "Return to home cancelled: %s." % why
                else:
                    msg = "Return to home cancelled."
                out.append(("rth_cancelled", msg, True, 1.5))
                self._was_rth_context = False
            elif st in ("IDLE", "FAULT"):
                self._was_rth_context = False
            elif in_rth_now:
                self._was_rth_context = True

            self._last_state = st
            self._last_active_mode = am
            self._last_target_mode = tm
            self._last_cmd_seq = cseq
            self._last_event_tail = ev_tail

        # 1b. Which lidar map is locked, in the air only (lost position: position_status.position_announcement)
        out += self._map_callout(v_px4)
        out += self._esc_callout(v_px4, t)

        # 2. Critical low battery callout (debounced so 0.2 s sag spikes never false-alarm)
        v_cell = None
        armed = False
        bat_warn = 0
        if isinstance(v_px4, dict) and status_age(v_px4) < 3.5:
            fc = v_px4.get("fc") if isinstance(v_px4.get("fc"), dict) else {}
            stf = fc.get("status") if isinstance(fc.get("status"), dict) else {}
            if _age(stf, 0.0) <= 3.5:
                armed = (stf.get("arming_state") == 2)
            bat = fc.get("battery") if isinstance(fc.get("battery"), dict) else None
            if bat and _age(bat, 0.0) < 5.0 and bat.get("connected"):
                vv = _num(bat.get("voltage_v"))
                cells = max(1, int(_num(bat.get("cell_count"), 4)))
                if vv is not None and vv > 1.0:
                    v_cell = vv / cells
                bat_warn = int(_num(bat.get("warning"), 0))
        v_cell_rest = None
        sag_comp = False
        if isinstance(ob, dict) and _age(ob, 0.0) < 3.5:
            saf = ob.get("safety") if isinstance(ob.get("safety"), dict) else {}
            ema = _num(saf.get("battery_v_cell_ema"))
            if ema is not None:
                v_cell = ema
            sag_comp = bool(saf.get("bat_sag_comp_enabled", False))
            rest_ema = _num(saf.get("battery_v_cell_rest_ema"))
            if rest_ema is not None:
                v_cell_rest = rest_ema

        # Stay consistent with offboard_exec.py sag-compensated gating + absolute hard loaded floor.
        if sag_comp and v_cell_rest is not None:
            v_gate = v_cell_rest
            hard_floor = (v_cell is not None and v_cell <= self.crit_bat_hard_loaded_v_cell)
        else:
            v_gate = v_cell
            hard_floor = False

        # Flying by hand: the pack only just covers the way home (offboard_exec.py return_margin). A mission turns by itself.
        margin = _num(saf.get("return_margin")) if isinstance(ob, dict) and _age(ob, 0.0) < 3.5 else None
        if armed and margin is not None and margin <= 0.0 and str(ob.get("active_mode") or "none") == "none":
            if self._short_since is None or t < self._short_since:
                self._short_since = t
            if t - self._short_since >= 3.0 and t - self._short_said >= 30.0:
                self._short_said = t
                out.append(("return_charge", "Battery only just covers the way back. Come home now.", True, 30.0))
        else:
            self._short_since = None

        err = _num(saf.get("pos_err_m")) if isinstance(ob, dict) and _age(ob, 0.0) < 3.5 else None
        if (err is not None and err >= 1.0 and str(ob.get("active_mode") or "") == "rth"
                and str((ob.get("rth") or {}).get("phase") or "") == "acquire"):
            out.append(("pos_err", "Home may be %.0f metres off. Watch the landing." % max(1.0, round(err)), True, 60.0))

        is_crit = bool(
            (armed or bat_warn >= 2)
            and ((v_gate is not None and v_gate <= self.crit_bat_v_cell) or hard_floor or bat_warn >= 2)
        )
        if is_crit:
            if self._crit_bat_since is None or t < self._crit_bat_since:
                self._crit_bat_since = t
            if (t - self._crit_bat_since) >= self.crit_bat_debounce_s:
                self._crit_bat_active = True
                if (t - self._crit_bat_last_spoken) >= self.crit_bat_repeat_s:
                    self._crit_bat_last_spoken = t
                    v_say = v_cell if (hard_floor and v_cell is not None) else v_gate
                    if v_say is not None:
                        msg = "Critical battery, %.2f volts per cell. Land now." % v_say
                    else:
                        msg = "Critical battery. Land now."
                    out.append(("critical_battery", msg, True, self.crit_bat_repeat_s))
        else:
            self._crit_bat_since = None
            if (not armed) or (v_gate is not None and v_gate >= self.crit_bat_clear_v_cell):
                self._crit_bat_active = False

        return out


def _num(v, default=None):
    if v is None or isinstance(v, bool):
        return default
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _age(d, default=99.0):
    if not isinstance(d, dict):
        return default
    return _num(d.get("age"), default)


def _xy(seq):
    if isinstance(seq, (list, tuple)) and len(seq) >= 2:
        a, b = _num(seq[0]), _num(seq[1])
        if a is not None and b is not None:
            return (a, b)
    return None


def _xyz(seq):
    if isinstance(seq, (list, tuple)) and len(seq) >= 3:
        a, b, c = _num(seq[0]), _num(seq[1]), _num(seq[2])
        if a is not None and b is not None and c is not None:
            return (a, b, c)
    return None


def _sanitize_bins(raw_bins):
    if not isinstance(raw_bins, (list, tuple)) or len(raw_bins) == 0:
        return None
    out = []
    for b in raw_bins:
        v = _num(b)
        if v is None or v < 0:
            out.append(UNKNOWN)
        else:
            out.append(min(UNKNOWN, int(round(v))))
    return out


def _pill(text, bg, fg="#ffffff", bold=True):
    wt = "font-weight:bold;" if bold else ""
    return '<span style="background-color:%s;color:%s;%s">&nbsp;%s&nbsp;</span>' % (
        bg, fg, wt, html.escape(str(text))
    )


def wfb_sup_running(pid_path="/run/wfb-gs/supervisor.pid"):
    """True when the local wfb-ng ground-station supervisor is running."""
    try:
        pid = int(open(pid_path).read().strip())
        return pid > 0 and os.path.exists("/proc/%d" % pid)
    except (OSError, ValueError):
        return False


def wifi_ap_active(conn_name="DroneJetson5G", ifname=None):
    """True when NetworkManager reports `conn_name` activated on `ifname`."""
    try:
        p = subprocess.run(
            ["nmcli", "-t", "-f", "NAME,DEVICE,STATE", "connection", "show", "--active"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True, timeout=4,
        )
        if p.returncode == 0:
            for line in p.stdout.splitlines():
                parts = line.strip().split(":")
                if len(parts) >= 3 and parts[0] == conn_name and ifname in (None, parts[1]) and parts[2] == "activated":
                    return True
    except (OSError, subprocess.SubprocessError):
        pass
    return False


class FlightPoller(QtCore.QThread):
    """10 Hz (wifi_ap/cable) or 5 Hz (radio/wifi) /flight poller over persistent HTTP/1.1 Keep-Alive."""
    flight = QtCore.pyqtSignal(object)

    def __init__(self, link):
        super().__init__()
        self.link = link
        self.scan_warn = False  # GNOME's Wi-Fi settings are open. Looked up here: reading all of /proc took the GUI thread 5-10 ms

    def run(self):
        t_scan = -1e9
        while True:
            t0 = time.monotonic()
            if t0 - t_scan > 3.0:
                t_scan = t0
                self.scan_warn = self.link.name in ("wifi_ap", "wifi") and pf.gnome_settings_running()
            self.flight.emit(self.link.get("/flight", timeout=1.2) if self.link.base else None)
            dt = time.monotonic() - t0
            period = 0.10 if self.link.name in ("wifi_ap", "cable") else 0.20
            if dt < period:
                time.sleep(period - dt)


class Newest(QtCore.QObject):
    """Hands the newest object of a poller thread to the GUI thread. When the GUI was busy, the ones in between are dropped: a plain
    queued signal would play them all, late, one after the other. put() runs in the poller's thread (direct connection)."""
    _wake = QtCore.pyqtSignal()

    def __init__(self, slot, parent=None):
        super().__init__(parent)
        self._slot, self._lock, self._obj, self._pending = slot, threading.Lock(), None, False
        self.dropped = 0
        self._wake.connect(self._deliver, QtCore.Qt.QueuedConnection)

    def put(self, obj):
        with self._lock:
            self._obj, wake = obj, not self._pending
            self._pending = True
            self.dropped += not wake
        if wake:
            self._wake.emit()

    def _deliver(self):
        with self._lock:
            obj, self._obj, self._pending = self._obj, None, False
        self._slot(obj)


def _script_text(out):
    """(last line, everything) a script printed, without colour codes and empty lines."""
    lines = [ln.rstrip() for ln in re.sub(r"\x1b\[[0-9;]*m", "", out or "").splitlines() if ln.strip()]
    return (lines[-1].strip() if lines else ""), "\n".join(lines)


def _css(w, css):
    """setStyleSheet() only when it changes: Qt re-styles and re-lays out the widget even for the same text."""
    if w.styleSheet() != css:
        w.setStyleSheet(css)


C_GREEN, C_ORANGE, C_RED, C_BLUE, C_HOME, C_DIM = "#30d158", "#ff9f0a", "#ff453a", "#0a84ff", "#ffd60a", "#9aa4b2"
LVL_HUD = {"ok": C_GREEN, "warn": C_ORANGE, "fail": C_RED, "info": C_BLUE, "dim": C_DIM}


def _font(g, px, bold=False):
    f = QtGui.QFont(g.font())
    f.setPixelSize(max(6, int(px)))
    f.setBold(bold)
    g.setFont(f)
    return QtGui.QFontMetricsF(f)


def _text(g, x, y, s, col="#ffffff", px=14, bold=False, align="l", shadow=True):
    """Text with a dark shadow so it reads over video; (x, y) is the baseline at left / centre / right."""
    fm = _font(g, px, bold)
    w = fm.horizontalAdvance(s)
    if align == "c":
        x -= w / 2.0
    elif align == "r":
        x -= w
    if shadow:
        g.setPen(QtGui.QColor(0, 0, 0, 210))
        g.drawText(QtCore.QPointF(x + 1, y + 1), s)
    g.setPen(QtGui.QColor(col))
    g.drawText(QtCore.QPointF(x, y), s)
    return w


def _chip(g, x, y, s, bg, fg="#ffffff", px=13, bold=True, align="l", h=None):
    """Rounded label with its top edge at y; x is its left (align l), centre (c) or right (r) edge."""
    fm = _font(g, px, bold)
    h = h or fm.height() + 6
    w = fm.horizontalAdvance(s) + 16
    if align == "r":
        x -= w
    elif align == "c":
        x -= w / 2.0
    r = QtCore.QRectF(x, y, w, h)
    g.setPen(QtCore.Qt.NoPen)
    g.setBrush(QtGui.QColor(bg))
    g.drawRoundedRect(r, 5, 5)
    g.setPen(QtGui.QColor(fg))
    g.drawText(r, QtCore.Qt.AlignCenter, s)
    return r


class FrameSource(QtCore.QThread):
    """Decoder thread for one RTP H.264 port (bench_gui.video_pipe). It builds the QImage here and keeps
    only the newest one; the GUI is told once per frame it has not fetched yet. The old console sent
    every decoded numpy frame through the Qt event queue to a QLabel: while the GUI thread was busy
    (labels re-laid out the window at 10 Hz) frames piled up and then played in bursts.
    The decoder thread also scales the frame to the size it is drawn at (`want`, set by paint_video) and turns it into the
    screen's pixel format, so the GUI thread only copies pixels (2026-12-24: docs/flight-console.md "Video path")."""
    ready = QtCore.pyqtSignal()

    def __init__(self, port):
        super().__init__()
        self.port = port
        self.img = None
        self.want = None       # (w, h) in pixels of the place it is drawn at, None = not drawn yet
        self.last_mono = 0.0   # IrPoller reads this to switch its /ir.jpg fallback off
        self.http_img = None   # IR only: /ir.jpg fallback when no UDP video arrives
        self.http_mono = 0.0
        self._lock = threading.Lock()
        self._pending = False
        self._ts = collections.deque(maxlen=400)

    def take(self):
        with self._lock:
            self._pending = False

    def current(self):
        with self._lock:
            img, m = self.img, self.last_mono
        if self.http_img is not None and self.http_mono > m:
            return self.http_img
        return img

    def age(self):
        m = max(self.last_mono, self.http_mono)
        return time.monotonic() - m if m > 0 else float("inf")

    def active(self, max_age=2.0):
        return self.last_mono > 0.0 and (time.monotonic() - self.last_mono) <= max_age

    def _recent(self, window):
        now = time.monotonic()
        with self._lock:
            return [t for t in self._ts if now - t <= window]

    def fps(self, window=2.0):
        ts = self._recent(window)
        if len(ts) < 2 or time.monotonic() - ts[-1] > 1.0:
            return 0.0
        return (len(ts) - 1) / max(ts[-1] - ts[0], 0.05)

    def gaps(self, window=10.0, gap=0.15):
        """Pauses longer than `gap` s between frames in the last `window` s: the stutter count."""
        ts = self._recent(window)
        return sum(1 for a, b in zip(ts, ts[1:]) if b - a > gap)

    def put_frame(self, a):
        """Decoder thread: a BGR frame in, the newest QImage out. An older one the GUI has not drawn yet is replaced, never queued."""
        h, w = a.shape[:2]
        want = self.want
        if want and want != (w, h):
            a = cv2.resize(a, want, interpolation=cv2.INTER_AREA if want[0] * 2 <= w else cv2.INTER_LINEAR)
            w, h = want
        px = cv2.cvtColor(a, cv2.COLOR_BGR2BGRA)
        q = QtGui.QImage(px.data, w, h, int(px.strides[0]), QtGui.QImage.Format_RGB32)
        q.pixels = px  # QImage only points at the array: keep it alive as long as the image
        m = time.monotonic()
        with self._lock:
            self.img = q
            self.last_mono = m
            self._ts.append(m)
            emit = not self._pending
            self._pending = True
        if emit:
            self.ready.emit()

    def run(self):
        while True:
            cap = cv2.VideoCapture(video_pipe(self.port), cv2.CAP_GSTREAMER)
            if not cap.isOpened():
                time.sleep(1.5)
                continue
            while True:
                ok, a = cap.read()
                if not ok:
                    break
                self.put_frame(a)
            cap.release()
            time.sleep(0.5)


def paint_video(g, r, src, big):
    g.fillRect(r, QtGui.QColor("#000000"))
    img = src.current()
    if img is not None and img.width() > 0:
        s = min(r.width() / img.width(), r.height() / img.height())
        w, h = img.width() * s, img.height() * s
        dpr = g.device().devicePixelRatioF()
        src.want = (max(2, int(w * dpr)), max(2, int(h * dpr)))
        if (img.width(), img.height()) == src.want:  # the normal case: scaled in the decoder thread, copy the pixels 1:1
            t = QtCore.QRectF(int(r.x() + (r.width() - w) / 2.0), int(r.y() + (r.height() - h) / 2.0), src.want[0] / dpr, src.want[1] / dpr)
        else:
            t = QtCore.QRectF(r.x() + (r.width() - w) / 2.0, r.y() + (r.height() - h) / 2.0, w, h)
        g.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, not big)
        g.drawImage(t, img)
        g.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, False)
    age = src.age()
    if img is None or age > 1.5:
        g.fillRect(r, QtGui.QColor(0, 0, 0, 120 if img is not None else 0))
        msg = "NO SIGNAL" if img is None else "FROZEN %.0f s" % age
        _text(g, r.center().x(), r.center().y() + 6, msg, C_DIM if img is None else C_ORANGE,
              22 if big else 13, True, "c")


class MapModel:
    """Top-down map, north up, east right: EKF track (what the FC flies on), VIO/supervisor reference,
    home point and the return line from the drone to it. Bench mode (no /flight state): OpenVINS path."""

    def __init__(self):
        self.ekf, self.vio, self.ov = [], [], []
        self.waypoints = []   # [(n, e), ...] NED mission waypoints from /flight.offboard.mission
        self.active_wp_idx = None
        self.pos = None       # (n, e) EKF
        self.frozen = False   # True from touchdown until take-off: pos (and the home distance) stop at touchdown
        self.yaw_deg = None   # NED yaw, clockwise from north
        self.home = None      # (n, e, d) EKF
        self.home_locked = False
        self._polys = {}      # _poly()

    def _poly(self, key, lst):
        """The track as a QPolygonF in metres (east, -north), kept between repaints: only new points are added. Turning up to 12000 points
        into pixels one by one in Python took longer than the rest of the map."""
        c = self._polys.get(key)
        if c is None or c[0] is not lst or c[1] > len(lst) or (lst and c[2] is not lst[0]):
            c = self._polys[key] = [lst, 0, lst[0] if lst else None, QtGui.QPolygonF()]
        for p in lst[c[1]:]:
            xy = _xy(p)
            if xy is not None:
                c[3].append(QtCore.QPointF(xy[1], -xy[0]))
        c[1], c[2] = len(lst), lst[0] if lst else None
        return c[3]

    def clear(self):
        self.ekf, self.vio, self.ov = [], [], []

    @staticmethod
    def _push(lst, p):
        xy = _xy(p)
        if xy is None:
            return
        if not lst or math.hypot(xy[0] - lst[-1][0], xy[1] - lst[-1][1]) > 0.02:
            lst.append(xy)
            if len(lst) > 6600:  # in blocks: each cut makes _poly() start over
                del lst[:-6000]

    def add(self, ekf, vio):
        ekf_xy = _xy(ekf)
        if ekf_xy is not None and not self.frozen:
            self._push(self.ekf, ekf_xy)
            self.pos = ekf_xy
        vio_xy = _xy(vio)
        if vio_xy is not None:
            self._push(self.vio, vio_xy)

    def paint(self, g, r, big):
        g.fillRect(r, QtGui.QColor("#0f1317"))
        if r.width() <= 1.0 or r.height() <= 1.0:
            return
        ekf_pts, vio_pts, ov_pts = (self._poly(k, getattr(self, k)) for k in ("ekf", "vio", "ov"))
        wp_pts = [xy for xy in (_xy(p) for p in self.waypoints) if xy is not None]
        pos_xy = _xy(self.pos)
        home_xy = _xy(self.home)
        pts = list(wp_pts)
        for poly in (ekf_pts, vio_pts, ov_pts):
            if poly.size():
                b = poly.boundingRect()
                pts += [(-b.top(), b.left()), (-b.bottom(), b.right())]
        if pos_xy is not None:
            pts = pts + [pos_xy]
        if home_xy is not None:
            pts = pts + [home_xy]
        if not pts:
            pts = [(0.0, 0.0)]
        ns, es = [p[0] for p in pts], [p[1] for p in pts]
        span = max(max(ns) - min(ns), max(es) - min(es), 3.0 if big else 2.0) * 1.25
        if not math.isfinite(span) or span <= 1e-6:
            span = 3.0 if big else 2.0
        cn, ce = (max(ns) + min(ns)) / 2.0, (max(es) + min(es)) / 2.0
        s = min(r.width(), r.height()) / span
        if not math.isfinite(s) or s <= 1e-12:
            return
        cx, cy = r.center().x(), r.center().y()

        def m(n, e):
            return QtCore.QPointF(cx + (e - ce) * s, cy - (n - cn) * s)

        min_px = 60 if big else 34
        step = next((v for v in (0.25, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if v * s >= min_px), None)
        if step is None:
            raw_step = min_px / s
            p10 = 10.0 ** math.floor(math.log10(max(raw_step, 1e-6)))
            step = next((mul * p10 for mul in (1.0, 2.0, 5.0, 10.0) if mul * p10 >= raw_step), 10.0 * p10)
        g.setPen(QtGui.QPen(QtGui.QColor("#1f262e"), 1))
        e = math.floor((ce - r.width() / 2.0 / s) / step) * step
        e_max = ce + r.width() / 2.0 / s
        for _ in range(256):
            if e >= e_max:
                break
            x = m(0, e).x()
            g.drawLine(QtCore.QPointF(x, r.top()), QtCore.QPointF(x, r.bottom()))
            e += step
        n = math.floor((cn - r.height() / 2.0 / s) / step) * step
        n_max = cn + r.height() / 2.0 / s
        for _ in range(256):
            if n >= n_max:
                break
            y = m(n, 0).y()
            g.drawLine(QtCore.QPointF(r.left(), y), QtCore.QPointF(r.right(), y))
            n += step
        for lst, col, wd in ((ov_pts, "#55606e", 2), (vio_pts, "#6b7785", 1.5), (ekf_pts, "#4fc3f7", 2.2)):
            if len(lst) >= 2:
                pen = QtGui.QPen(QtGui.QColor(col), wd)
                pen.setCosmetic(True)  # its width in pixels, not metres
                g.save()
                g.translate(cx - ce * s, cy + cn * s)
                g.scale(s, s)
                g.setPen(pen)
                g.drawPolyline(lst)
                g.restore()
        if wp_pts:
            if len(wp_pts) >= 2:
                g.setPen(QtGui.QPen(QtGui.QColor(C_GREEN), 1.8 if big else 1.2, QtCore.Qt.DashLine))
                g.drawPolyline(QtGui.QPolygonF([m(a, b) for a, b in wp_pts]))
            wrad = 9 if big else 6
            for wi, (wn, we) in enumerate(wp_pts):
                wp = m(wn, we)
                is_cur = (self.active_wp_idx == wi)
                g.setPen(QtGui.QPen(QtGui.QColor("#ffffff" if is_cur else C_GREEN), 2 if is_cur else 1.5))
                g.setBrush(QtGui.QColor(C_GREEN) if is_cur else QtGui.QColor(16, 42, 24, 210))
                g.drawEllipse(wp, wrad, wrad)
                if big:
                    _font(g, wrad * 1.2, True)
                    g.setPen(QtGui.QColor("#000000" if is_cur else "#ffffff"))
                    g.drawText(QtCore.QRectF(wp.x() - wrad, wp.y() - wrad, 2 * wrad, 2 * wrad),
                               QtCore.Qt.AlignCenter, str(wi + 1))
        # EKF origin (where the FC's EKF started)
        o = m(0, 0)
        g.setPen(QtGui.QPen(QtGui.QColor("#5f6b78"), 1))
        g.drawLine(o + QtCore.QPointF(-5, 0), o + QtCore.QPointF(5, 0))
        g.drawLine(o + QtCore.QPointF(0, -5), o + QtCore.QPointF(0, 5))
        if home_xy is not None:
            hp = m(home_xy[0], home_xy[1])
            if pos_xy is not None:
                dp = m(pos_xy[0], pos_xy[1])
                pen = QtGui.QPen(QtGui.QColor(C_HOME), 2 if big else 1.5, QtCore.Qt.DashLine)
                g.setPen(pen)
                g.drawLine(dp, hp)
                dist = math.hypot(pos_xy[0] - home_xy[0], pos_xy[1] - home_xy[1])
                if dist > 0.15:
                    mid = (dp + hp) / 2.0
                    _text(g, mid.x() + 6, mid.y() - 6, "%.1f m" % dist, C_HOME, 15 if big else 11, True)
            rad = 11 if big else 8
            g.setPen(QtGui.QPen(QtGui.QColor(C_HOME), 2))
            g.setBrush(QtGui.QColor(C_HOME) if self.home_locked else QtGui.QColor(0, 0, 0, 160))
            g.drawEllipse(hp, rad, rad)
            _font(g, rad * 1.3, True)
            g.setPen(QtGui.QColor("#000000" if self.home_locked else C_HOME))
            g.drawText(QtCore.QRectF(hp.x() - rad, hp.y() - rad, 2 * rad, 2 * rad), QtCore.Qt.AlignCenter, "H")
        if pos_xy is not None:
            p = m(pos_xy[0], pos_xy[1])
            yaw = math.radians(_num(self.yaw_deg, 0.0))
            k = 13 if big else 9

            def rot(dx, dy):  # body (forward = up on a north-up map when yaw = 0)
                return QtCore.QPointF(p.x() + dx * math.cos(yaw) - dy * math.sin(yaw),
                                      p.y() + dx * math.sin(yaw) + dy * math.cos(yaw))
            g.setPen(QtGui.QPen(QtGui.QColor("#000000"), 1))
            g.setBrush(QtGui.QColor("#ff6b35"))
            g.drawPolygon(QtGui.QPolygonF([rot(0, -k), rot(-0.65 * k, 0.75 * k), rot(0, 0.35 * k),
                                           rot(0.65 * k, 0.75 * k)]))
        # north arrow + scale
        nx, ny = r.right() - (22 if big else 14), r.top() + (34 if big else 26)
        g.setPen(QtCore.Qt.NoPen)
        g.setBrush(QtGui.QColor(C_RED))
        g.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(nx, ny - 12), QtCore.QPointF(nx - 6, ny + 4),
                                       QtCore.QPointF(nx + 6, ny + 4)]))
        _text(g, nx, ny + 18, "N", "#ffffff", 12 if big else 10, True, "c")
        _text(g, r.left() + 8, r.bottom() - 8, "grid %g m" % step, C_DIM, 12 if big else 10)
        if big:
            _text(g, r.left() + 12, r.bottom() - 28,
                  "EKF (blue)   VIO / lidar (grey)   H home   dashed = return line", C_DIM, 12)


class ObstacleModel:
    """The 72 x 5 deg bins PX4 gets (forward up, clockwise), the CP_DIST ring, and the D430 depth preview."""

    def __init__(self):
        self.bins = None
        self.cp = 1.2
        self.rmax = 4.0
        self.depth = None
        self.depth_mono = 0.0
        self.near = None  # (cm, deg) of the nearest bin
        self.note = "no obstacle data"

    def paint(self, g, r, big):
        g.fillRect(r, QtGui.QColor("#0f1317"))
        pr = QtCore.QRectF(r)  # where the polar plot goes
        if self.depth is not None:
            img = self.depth
            if big:  # side by side: polar left, depth right
                dw = min(r.width() * 0.42, (r.height() - 60) * img.width() / max(img.height(), 1))
                dh = dw * img.height() / max(img.width(), 1)
                t = QtCore.QRectF(r.right() - dw - 16, r.center().y() - dh / 2.0, dw, dh)
                pr = QtCore.QRectF(r.left(), r.top(), r.width() - dw - 24, r.height())
            else:  # small inset bottom-left, polar shifted right
                dw = r.width() * 0.36
                dh = dw * img.height() / max(img.width(), 1)
                t = QtCore.QRectF(r.left() + 6, r.bottom() - dh - 6, dw, dh)
                pr = QtCore.QRectF(r.left() + r.width() * 0.24, r.top(), r.width() * 0.76, r.height())
            g.drawImage(t, img)
            age = time.monotonic() - self.depth_mono
            _text(g, t.left() + 4, t.top() - 6, "D430 depth%s" % (", %.1f s old" % age if age > 1.0 else ""),
                  C_ORANGE if age > 1.0 else C_DIM, 13 if big else 10)
        cx = pr.center().x()
        cy = pr.center().y() - (0 if big else 4)
        R = max(16.0, min(pr.width(), pr.height()) / 2.0 - (30 if big else 12))
        s = R / self.rmax
        g.setBrush(QtCore.Qt.NoBrush)
        g.setPen(QtGui.QPen(QtGui.QColor("#26303a"), 1))
        for k in (1, 2, 3, 4):
            g.drawEllipse(QtCore.QPointF(cx, cy), k * s, k * s)
        g.setPen(QtGui.QPen(QtGui.QColor(C_RED), 1, QtCore.Qt.DashLine))
        g.drawEllipse(QtCore.QPointF(cx, cy), self.cp * s, self.cp * s)
        if self.bins:
            inc = 360.0 / len(self.bins)
            g.setPen(QtCore.Qt.NoPen)
            for i, d_raw in enumerate(self.bins):
                d = _num(d_raw)
                a0, a1 = math.radians(i * inc - inc / 2), math.radians(i * inc + inc / 2)
                if d is None or d < 0 or d >= UNKNOWN:
                    col, rr = QtGui.QColor(80, 80, 80, 70), self.rmax
                else:
                    rr = min(d / 100.0, self.rmax)
                    warn_m = max(1.5, self.cp + 0.6)
                    col = QtGui.QColor(C_RED if rr < self.cp + 0.2 else (C_ORANGE if rr < warn_m else "#2e9e5b"))
                    col.setAlpha(190 if d < 790 else 35)  # >= 790 cm: nothing seen (clear to 8 m), faint
                pts = [QtCore.QPointF(cx, cy)] + [QtCore.QPointF(cx + rr * s * math.sin(a), cy - rr * s * math.cos(a))
                                                  for a in (a0, a1)]
                g.setBrush(col)
                g.drawPolygon(QtGui.QPolygonF(pts))
        g.setBrush(QtGui.QColor("#ffffff"))
        g.setPen(QtCore.Qt.NoPen)
        k = 9 if big else 6
        g.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(cx, cy - k), QtCore.QPointF(cx - 0.6 * k, cy + 0.6 * k),
                                       QtCore.QPointF(cx + 0.6 * k, cy + 0.6 * k)]))
        if big:
            _text(g, r.left() + 12, r.bottom() - 10, "1 m rings, red dashed = CP_DIST, forward up   %s" % self.note,
                  C_DIM, 12)
        else:
            _text(g, r.right() - 6, r.bottom() - 6, self.note, C_DIM, 10, align="r")


class Stage(QtWidgets.QWidget):
    """DJI-style main screen: one big view (belly / IR / map / obstacles), the other three as tiles in the
    bottom dock (click one, or press 1-4, to swap it in), a top status bar, an attitude/heading ball with
    the home direction and near obstacles, and big flight numbers. Everything is painted here: no QLabel
    re-layouts, one repaint per new frame or state."""
    VIEWS = ("belly", "map", "ir", "radar")
    TITLE = {"belly": "BELLY CAM", "map": "MAP", "ir": "LEFT IR", "radar": "OBSTACLES"}
    TOP = 44

    def __init__(self, main):
        super().__init__()
        self.m = main
        self.order = list(self.VIEWS)
        self.hits = []      # (rect, action)
        self.top_hits = []  # the ones of the top bar
        self.setMinimumSize(640, 420)  # was 900 x 640: with the side panel the window could not fit a 1366 x 768 screen
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setAttribute(QtCore.Qt.WA_OpaquePaintEvent)

    def show_main(self, name):
        if name in self.order and self.order[0] != name:
            i = self.order.index(name)
            self.order[0], self.order[i] = self.order[i], self.order[0]
            self.update()

    def mousePressEvent(self, ev):
        for r, act in self.hits:
            if r.contains(QtCore.QPointF(ev.pos())):
                act()
                return

    def keyPressEvent(self, ev):
        k = ev.key() - QtCore.Qt.Key_1
        if 0 <= k < len(self.VIEWS):
            self.show_main(self.VIEWS[k])
        else:
            super().keyPressEvent(ev)

    def rects(self):
        """{view: its rectangle}, plus "ball" and "numbers". One place for the layout: painting and update_view() use it."""
        W, H = float(self.width()), float(self.height())
        B = float(int(max(180.0, min(270.0, H * 0.25))))
        pad, tele_w = 8.0, 300.0
        th = B - 2 * pad
        tw = max(1.0, min(th * 4.0 / 3.0, (W - tele_w - th - 6 * pad) / 3.0))
        out = {self.order[0]: QtCore.QRectF(0, self.TOP, W, H - self.TOP - B)}
        x = pad
        for name in self.order[1:]:
            out[name] = QtCore.QRectF(x, H - B + pad, tw, th)
            x += tw + pad
        ball = out["ball"] = QtCore.QRectF(x + pad, H - B + pad, th, th)
        out["numbers"] = QtCore.QRectF(ball.right() + 2 * pad, H - B + pad, W - ball.right() - 3 * pad, th)
        return out

    def update_view(self, name):
        """Repaint one view only: a new video frame does not need a new map, ball and top bar."""
        self.update(self.rects()[name].toAlignedRect())

    def paintEvent(self, ev):
        m, rc = self.m, self.rects()
        dirty = ev.region()

        def needs(r):
            return dirty.intersects(r.toAlignedRect())
        g = QtGui.QPainter(self)
        g.setRenderHint(QtGui.QPainter.Antialiasing)
        W, H = float(self.width()), float(self.height())
        main_r = rc[self.order[0]]
        dock = QtCore.QRectF(0, main_r.bottom(), W, H - main_r.bottom())
        self.hits = []
        if needs(main_r):
            g.save()
            g.setClipRect(main_r)
            m.paint_view(self.order[0], g, main_r, True)
            m.paint_main_overlay(g, main_r, self.order[0])
            g.restore()
        if needs(dock):
            g.fillRect(dock, QtGui.QColor("#0b0d10"))
        for name in self.order[1:]:
            rr = rc[name]
            self.hits.append((rr, lambda n=name: self.show_main(n)))
            if not needs(rr):
                continue
            g.save()
            g.setClipRect(rr)
            m.paint_view(name, g, rr, False)
            g.restore()
            g.setBrush(QtCore.Qt.NoBrush)
            g.setPen(QtGui.QPen(QtGui.QColor("#3a424d"), 1))
            g.drawRoundedRect(rr, 4, 4)
            _chip(g, rr.left() + 4, rr.top() + 4, "%d  %s" % (self.VIEWS.index(name) + 1, self.TITLE[name]),
                  QtGui.QColor(0, 0, 0, 170), "#ffffff", 11)
        if needs(rc["ball"].adjusted(-2, -4, 2, 2)):
            m.paint_compass(g, rc["ball"])
        if needs(rc["numbers"]):
            m.paint_telemetry(g, rc["numbers"])
        top = QtCore.QRectF(0, 0, W, self.TOP)
        if needs(top):
            self.top_hits = []
            m.paint_topbar(g, top, self)
        self.hits += self.top_hits


class AutoText(QtWidgets.QTextEdit):
    """Read-only text as tall as its content: wraps anywhere (paths and Python errors have no spaces), can be selected and copied, and
    leaves the mouse wheel to the list around it. While something is selected the text is not replaced, so live values cannot take a
    selection away."""

    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setWordWrapMode(QtGui.QTextOption.WrapAtWordBoundaryOrAnywhere)
        self.setFocusPolicy(QtCore.Qt.ClickFocus)
        self.document().setDocumentMargin(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self._html = None

    def show_html(self, h):
        """True when the height changed."""
        if h == self._html or self.textCursor().hasSelection():
            return False
        self._html = h
        self.setHtml(h)
        return self.fit()

    def fit(self):
        self.document().setTextWidth(self.viewport().width())
        h = max(1, int(math.ceil(self.document().size().height())))
        if h == self.height():
            return False
        self.setFixedHeight(h)
        return True

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if ev.size().width() != ev.oldSize().width():
            self.fit()

    def wheelEvent(self, ev):
        ev.ignore()


class CheckCard(QtWidgets.QFrame):
    """One problem: what is wrong (bold), what to do, the Fix button beside it, and the whole text of the check. A long text (Python or
    ssh error, list of files) is folded behind "Show the full text"."""
    LONG, BADGE = 260, {"fail": ("FAIL", "#c62828", "#ffffff"), "warn": ("WARN", "#ffb300", "#000000"), "ok": ("NOW OK", "#2e7d32", "#ffffff"),
                        "info": ("INFO", "#0277bd", "#ffffff")}

    def __init__(self, view, c, say=None):
        super().__init__()
        self.view, self.c, self.open, self.level = view, c, say is not None, None
        self.say = say  # (what is wrong, what to do) for a card that is no check
        self.setObjectName("card")
        self.badge = QtWidgets.QLabel()
        self.badge.setAlignment(QtCore.Qt.AlignCenter)
        self.text = AutoText()
        self.more = QtWidgets.QPushButton()
        self.more.setCursor(QtCore.Qt.PointingHandCursor)
        self.more.setStyleSheet("text-align:left;border:0;padding:2px 0;color:#ffffff;text-decoration:underline")
        self.more.clicked.connect(self._toggle)
        self.fix = QtWidgets.QPushButton("Fix")
        self.fix.setMinimumSize(64, 36)
        self.fix.setStyleSheet("QPushButton{font-weight:bold;background:#0a63c9;color:#ffffff;border:0;border-radius:5px}"
                               "QPushButton:disabled{background:#39424e;color:#aab3bf}")
        self.fix.clicked.connect(lambda: view.on_fix(self.c["fix"]))
        g = QtWidgets.QGridLayout(self)
        g.setContentsMargins(8, 8, 8, 8)
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(2)
        g.addWidget(self.badge, 0, 0, QtCore.Qt.AlignTop)
        g.addWidget(self.text, 0, 1)
        g.addWidget(self.fix, 0, 2, QtCore.Qt.AlignTop)
        g.addWidget(self.more, 1, 1)
        g.setColumnStretch(1, 1)
        self.refresh()

    def _toggle(self):
        self.open = not self.open
        self.text.setTextCursor(QtGui.QTextCursor(self.text.document()))  # a selection would hold the old text
        self.refresh()

    def refresh(self):
        """True when the height changed."""
        c, px = self.c, self.view.px
        lvl, detail = c["level"], str(c["detail"])
        if (lvl, px) != self.level:
            self.level = (lvl, px)
            t, bg, fg = self.BADGE.get(lvl, self.BADGE["fail"])
            self.badge.setText(t)
            self.badge.setFixedWidth(int(px * 4.3))
            self.badge.setStyleSheet("background:%s;color:%s;font-weight:bold;font-size:%dpx;border-radius:4px;padding:3px 0" % (bg, fg, px - 1))
            self.setStyleSheet("#card{background:#1c222b;border:0;border-left:5px solid %s;border-radius:4px}" % bg)
        head, todo = self.say or pf.explain(c) if lvl in ("fail", "warn") else ("%s: good now" % c["name"], "")
        lines = detail.count("\n") + 1
        long = lines > 2 or len(detail) > self.LONG
        body = html.escape(detail)
        if long and lines > 2:
            body = '<span style="font-family:monospace">%s</span>' % body
        h = ['<p style="margin:0;font-size:%dpx;font-weight:bold;color:#ffffff">%s</p>' % (px + 2, html.escape(head))]
        if todo:
            h.append('<p style="margin:3px 0 0 0;font-size:%dpx;color:#9bd8ff"><b>Do:</b> %s</p>' % (px, html.escape(todo)))
        name = html.escape("%s / %s" % (pf.GROUP_NAME.get(c["group"], c["group"]), c["name"]))
        h.append('<p style="margin:3px 0 0 0;font-size:%dpx;color:#e3e7ec;white-space:pre-wrap">%s%s</p>' % (
            px - 1, name, "" if long and not self.open else ": " + body))
        self.more.setText("Hide the full text" if self.open else "Show the full text (%s)" % (
            "%d lines" % lines if lines > 2 else "%d characters" % len(detail)))
        moved = self.more.isHidden() == long
        self.more.setVisible(long)
        self.fix.setVisible(c.get("fix") in pf.FIXES and lvl != "ok")
        return self.text.show_html("".join(h)) or moved


class ChecksView(QtWidgets.QWidget):
    """The "Pre-flight checks" tab: FAIL first, then WARN, each as a CheckCard; the rest folded into one line below.

    The old table had 4 columns in a 500 px panel. The longest check name set the width of its column, 33 px were left for the text, so
    every word was cut ("Jets...") and one row filled the screen (2026-12-24, 1920 x 1165).

    Live values (Main._refresh_live_table, 2 Hz) change a card in its place. Cards do not move or go until the next run: one that
    becomes good says NOW OK, a new problem is added below the others."""

    def __init__(self, on_fix):
        super().__init__()
        self.on_fix, self.checks, self.cards, self.path = on_fix, [], {}, None
        self.px = max(14, QtGui.QFontInfo(self.font()).pixelSize())
        self._dirty, self._busy, self._ok_open, self._action = set(), False, False, None
        self.copy = QtWidgets.QPushButton("Copy all")
        self.copy.setToolTip("The whole report as text, nothing cut")
        self.copy.clicked.connect(self._copy)
        self.small, self.large = QtWidgets.QPushButton("A-"), QtWidgets.QPushButton("A+")
        self.small.clicked.connect(lambda: self.zoom(-2))
        self.large.clicked.connect(lambda: self.zoom(2))
        self.big = QtWidgets.QPushButton("Full page")
        self.big.setCheckable(True)
        self.big.setToolTip("Wider list, without the buttons below. Goes back by itself when the FC arms")
        bar = QtWidgets.QHBoxLayout()
        for w in (self.copy, self.big, self.small, self.large):
            w.setMinimumHeight(30)
            bar.addWidget(w, 1 if w in (self.copy, self.big) else 0)
        for w in (self.small, self.large):
            w.setFixedWidth(44)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOn)  # one that comes and goes re-wraps every text
        self.inner = QtWidgets.QWidget()
        self.inner.setObjectName("inner")
        self.scroll.setStyleSheet("#inner{background:#0f1216} QTextEdit{background:transparent;border:0;selection-background-color:#0a63c9}")
        self.list = QtWidgets.QVBoxLayout(self.inner)
        self.list.setContentsMargins(0, 0, 4, 0)
        self.list.setSpacing(6)
        self.hint = AutoText()
        self.ok_btn = QtWidgets.QPushButton()
        self.ok_btn.setMinimumHeight(30)
        self.ok_btn.clicked.connect(self._toggle_ok)
        self.ok_text = AutoText()
        for w in (self.hint, self.ok_btn, self.ok_text):
            self.list.addWidget(w)
        self.list.addStretch(1)
        self.ok_btn.hide()
        self.ok_text.hide()
        self.scroll.setWidget(self.inner)
        self.file = QtWidgets.QLineEdit()  # not a label: a long path can be scrolled and copied
        self.file.setReadOnly(True)
        self.file.setFrame(False)
        self.file.hide()
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(4)
        v.addLayout(bar)
        v.addWidget(self.scroll, 1)
        v.addWidget(self.file)
        self._hint("Press Run checks.")

    # ---- content
    def show_results(self, checks, path=None):
        self.checks, self.path = checks, path
        for card in self.cards.values():
            self._drop(card)
        self.cards = {}
        self.show_action(None)
        for i in pf.problems_first(checks):
            if checks[i]["level"] in ("fail", "warn"):
                self._add(i)
        self._hint("" if self.cards else "No problems found.")
        self._fill_ok()
        self.file.setText("Full text saved: %s" % path if path else "")
        self.file.setCursorPosition(0)
        self.file.setVisible(bool(path))
        self.scroll.verticalScrollBar().setValue(0)

    def show_action(self, title, text=""):
        """A Fix that did not work: its whole answer on top of the list. None takes it away."""
        if self._action is not None:
            self._drop(self._action)
            self._action = None
        if title:
            self._action = CheckCard(self, {"group": "Fix", "name": title, "level": "fail", "detail": text, "fix": None},
                                     ("This Fix did not work: %s" % title, "Read the text below, then press Fix or run the checks again."))
            self.list.insertWidget(0, self._action)
            self.scroll.verticalScrollBar().setValue(0)

    def changed(self, i):
        """Line i has a new level or text (they are in self.checks). Drawn by flush()."""
        self._dirty.add(i)

    def flush(self):
        if not self._dirty or not self.isVisible():  # hidden: showEvent does it
            return
        dirty, self._dirty = self._dirty, set()
        bar = self.scroll.verticalScrollBar()
        top = next((w for w in self._shown() if w.geometry().bottom() > bar.value()), None)
        off = top.y() - bar.value() if top is not None else 0
        moved = rest = False
        for i in sorted(dirty):
            if i >= len(self.checks):
                continue
            if i in self.cards:
                moved |= self.cards[i].refresh()
            elif self.checks[i]["level"] in ("fail", "warn"):
                self._add(i)
                self._hint("")
                moved = rest = True
            else:
                rest = True
        if rest:
            moved |= self._fill_ok()
        if moved and top is not None:  # what the user reads stays where it is, also when a text above it needs another line
            self.list.activate()
            QtCore.QCoreApplication.sendPostedEvents(self.inner, QtCore.QEvent.LayoutRequest)
            bar.setValue(top.y() - off)

    def _shown(self):
        return [w for w in (self.list.itemAt(k).widget() for k in range(self.list.count())) if w is not None and not w.isHidden()]

    def _add(self, i):
        card = self.cards[i] = CheckCard(self, self.checks[i])
        card.fix.setEnabled(not self._busy)
        self.list.insertWidget(self.list.indexOf(self.hint), card)

    def _drop(self, w):
        self.list.removeWidget(w)
        w.hide()
        w.deleteLater()

    def _hint(self, t):
        self.hint.setVisible(bool(t))
        self.hint.show_html('<p style="margin:6px;font-size:%dpx;color:#ffffff">%s</p>' % (self.px + 1, t))

    def _fill_ok(self):
        idx = [i for i in pf.problems_first(self.checks) if i not in self.cards]
        n_info = sum(self.checks[i]["level"] == "info" for i in idx)
        self.ok_btn.setVisible(bool(idx))
        self.ok_btn.setText("%s  %d checks OK%s" % ("Hide" if self._ok_open else "Show", len(idx) - n_info, ", %d for information" % n_info if n_info else ""))
        self.ok_text.setVisible(self._ok_open and bool(idx))
        if not self._ok_open:
            return False
        return self.ok_text.show_html("".join(
            '<p style="margin:0 0 4px 0;font-size:%dpx;color:#e3e7ec;white-space:pre-wrap"><b style="color:%s">%s&nbsp; %s</b>&nbsp; %s</p>' % (
                self.px, "#7ddc84" if self.checks[i]["level"] == "ok" else "#9bd8ff", self.checks[i]["level"].upper(),
                html.escape(self.checks[i]["name"]), html.escape(str(self.checks[i]["detail"]))) for i in idx))

    # ---- buttons
    def _toggle_ok(self):
        self._ok_open = not self._ok_open
        self._fill_ok()

    def _copy(self):
        QtWidgets.QApplication.clipboard().setText(pf.report_text(self.checks) if self.checks else "Checks not run")
        self.copy.setText("Copied")
        QtCore.QTimer.singleShot(1500, lambda: self.copy.setText("Copy all"))

    def zoom(self, d):
        self.px = max(12, min(30, self.px + d))
        for w in list(self.cards.values()) + ([self._action] if self._action else []):
            w.refresh()
        self._fill_ok()

    def set_busy(self, busy):
        if busy != self._busy:
            self._busy = busy
            for w in self.cards.values():
                w.fix.setEnabled(not busy)

    def showEvent(self, ev):
        super().showEvent(ev)
        self.flush()


class AutoSplit(QtWidgets.QSplitter):
    """A splitter that sets its own sizes for the window (sizes(total) -> list) until the user drags it."""

    def __init__(self, orientation, sizes, widgets):
        super().__init__(orientation)
        self._sizes, self.dragged = sizes, False
        self.setHandleWidth(7)
        for k, w in enumerate(widgets):
            self.addWidget(w)
            self.setCollapsible(k, False)
        self.splitterMoved.connect(lambda *_: setattr(self, "dragged", True))

    def arrange(self, force=False):
        self.dragged = self.dragged and not force
        if not self.dragged:
            total = self.width() if self.orientation() == QtCore.Qt.Horizontal else self.height()
            self.setSizes([max(1, int(x)) for x in self._sizes(total)])

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.arrange()


class Main(QtWidgets.QWidget):
    done_sig = QtCore.pyqtSignal(object)
    say_sig = QtCore.pyqtSignal(str)
    exit_on_close = False

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Drone Flight Console")
        self.done_sig.connect(self._done)
        self.say_sig.connect(self.msg)
        self.slog = pf.SessionLog()
        self._clock_off_t, self._clock_next_t, self._clock_busy = None, 0.0, False  # _auto_clock
        self.link = Link()
        self.st = None
        self.fl = None
        self.busy = False
        self._checking = False
        self._flying = False  # armed, as tick() last saw it: _heights()
        self.position = None
        self.last_log_t = 0.0
        self.copy_proc = None
        self.checks = []
        self._maps_seen = None
        self._map_user_picked = False
        self._auto_log_user_set = False
        self._last_rec_active = None
        self._last_rec_auto = False
        self._last_depth_b64 = None
        self._t_labels = 0.0
        self._t_table = 0.0
        self._armed_prev = None
        self._airborne = False   # _update_touchdown
        self._esc_warn_spoken = None  # "warn" | "crit" | None (avoid repeating speech)
        self._staged_mission = None
        self.announcer = VoiceAnnouncer()
        self.voice_monitor = RthVoiceMonitor()
        self.hud = {}

        # --- models drawn by the stage
        self.map = MapModel()
        self.obs = ObstacleModel()
        self.belly = FrameSource(BELLY_PORT)
        self.ir = FrameSource(IR_PORT)
        self.stage = Stage(self)

        # --- status details (the old HUD rows, kept as a tab for the full text)
        self.lbl = {}
        grid = QtWidgets.QGridLayout()
        grid.setVerticalSpacing(5)
        grid.setHorizontalSpacing(8)
        rows = [
            ("link", "Control link"),
            ("video", "Belly / IR video"),
            ("jet", "Jetson"),
            ("bat", "Battery"),
            ("esc", "ESCs"),
            ("fc_state", "FC state / RC"),
            ("autonomy", "Autonomy"),
            ("tech", "Tech stack"),
            ("auto_map", "Lidar map"),
            ("vio", "OpenVINS"),
            ("fc", "VIO -> FC"),
            ("ekf", "EKF / attitude"),
            ("home", "Home point"),
            ("obs", "Obstacles"),
            ("rec", "Flight log"),
            ("sess", "Console log"),
        ]
        for i, (k, t) in enumerate(rows):
            grid.addWidget(lab(t + ":"), i, 0, QtCore.Qt.AlignTop)
            self.lbl[k] = lab("-", bold=k in ("bat", "fc_state", "fc", "rec"))
            self.lbl[k].setWordWrap(True)
            grid.addWidget(self.lbl[k], i, 1)
        self.lbl["fc_state"].setTextFormat(QtCore.Qt.RichText)
        self.lbl["tech"].setTextFormat(QtCore.Qt.RichText)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(len(rows), 1)
        self.lbl["sess"].setText(os.path.relpath(self.slog.dir, REPO))
        status_in = QtWidgets.QWidget()
        status_in.setLayout(grid)
        status_w = QtWidgets.QScrollArea()  # its 16 rows must not decide how tall the window is
        status_w.setWidgetResizable(True)
        status_w.setFrameShape(QtWidgets.QFrame.NoFrame)
        status_w.setWidget(status_in)

        # --- checks
        self.view = ChecksView(self.do_fix)
        self.view.big.toggled.connect(self.do_big)
        self.verdict = QtWidgets.QLabel("press Run checks")
        f = self.verdict.font()
        f.setPointSize(f.pointSize() + 4)
        f.setBold(True)
        self.verdict.setFont(f)
        self.fc_chk = QtWidgets.QCheckBox("include FC")
        self.fc_chk.setToolTip("FC over its USB-C on this laptop, else over the Jetson's DDS link")
        self.fc_chk.setChecked(True)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self.view, "Pre-flight checks")
        self.tabs.addTab(status_w, "Status details")

        # --- buttons & selectors
        self.b = {}

        def btn(key, text, fn, tip=""):
            b = QtWidgets.QPushButton(text)
            b.setMinimumHeight(32)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            self.b[key] = b
            return b

        def group(title, layout):
            gb = QtWidgets.QGroupBox(title)
            gb.setLayout(layout)
            return gb

        g1 = QtWidgets.QGridLayout()
        for i, w in enumerate((
            btn("checks", "Run checks", self.do_checks, "laptop + Jetson + FC, ~15 s"),
            btn("link", "Start radio link", lambda: self.do_fix("wfb_gs"), "sudo real/laptop/wfb_gs.sh start"),
            btn("wifi_ap", "5 GHz Wi-Fi", lambda: self.do_fix("wifi_ap"),
                "Join the Jetson's 5 GHz AP DroneJetson5G (10.43.0.1) via real/laptop/wifi_ap.sh join"),
            btn("sync", "Sync Jetson scripts", lambda: self.do_fix("sync"),
                "real/jetson/sync.sh + restart bench_ctl"),
            btn("motor", "Motor test (props OFF)", self.do_motor_test),
            btn("shutdown", "Shutdown Jetson", self.do_shutdown,
                "Stop recording & VIO cleanly, sync SD card, and power off the Jetson"),
        )):
            g1.addWidget(w, i // 3, i % 3)
        self.b["shutdown"].setStyleSheet("color:#ff6b60;font-weight:bold")

        self.lidar = QtWidgets.QCheckBox("lidar")
        self.lidar.setChecked(True)
        self.alt = QtWidgets.QCheckBox("dots")
        self.alt.setToolTip("D430 at 30 fps with the projector on every other frame: active depth (15 Hz) from the "
                            "dotted frames, VIO keeps the clean ones (rs_ir_pub.py --alternate, USB 3)")
        self.alt.setChecked(ALT_DEFAULT)
        self.sup = QtWidgets.QCheckBox("sup")
        self.sup.setToolTip("Use pos_supervisor.py (8 Hz rate-limited lidar > VIO, no EV resets) instead of legacy vio_px4.py")
        self.sup.setChecked(True)
        self.lidar_map_lbl = QtWidgets.QLabel("Map:")
        self.lidar_map = QtWidgets.QComboBox()
        self.lidar_map.setMinimumWidth(160)
        self.lidar_map.setToolTip(
            "2D lidar GridMap (.npz in ~/drone_ws/data): 'auto' matches saved maps or builds & updates one automatically; "
            "'none' skips saved-map matching (fresh SelfMap only); or pick a specific .npz")
        self.lidar_map.addItems(["auto", "none"])
        self.lidar_map.activated.connect(self._on_map_activated)
        self.lidar.toggled.connect(self.lidar_map.setEnabled)
        g2 = QtWidgets.QGridLayout()
        g2.addWidget(btn("vio", "Start VIO (flight)", self.do_start_vio), 0, 0)
        g2.addWidget(btn("viostop", "Stop VIO", self.do_stop_vio), 0, 1)
        opts = QtWidgets.QHBoxLayout()
        for w in (self.lidar, self.alt, self.sup):
            opts.addWidget(w)
        opts.addStretch(1)
        g2.addLayout(opts, 0, 2)
        mrow = QtWidgets.QHBoxLayout()
        mrow.addWidget(self.lidar_map_lbl)
        mrow.addWidget(self.lidar_map, 1)
        g2.addLayout(mrow, 1, 0, 1, 3)

        self.rec_auto = QtWidgets.QCheckBox("auto")
        self.rec_auto.setToolTip("Automatically start flight log on the Jetson when armed/flying, and stop 8 s after disarming")
        self.rec_auto.setChecked(True)
        self.rec_max = QtWidgets.QSpinBox()
        self.rec_max.setRange(30, 1800)
        self.rec_max.setValue(600)
        self.rec_max.setSuffix(" s max")
        self.rec_ir = QtWidgets.QCheckBox("+IR")
        self.rec_ir.setToolTip("Also record 9.2 MB/s raw stereo IR images (OFF by default: caused 37 s SD flush stalls "
                               "on obstacle_distance in log85; lightweight log keeps IMU, exposure, VIO, EKF, obstacles, /scan)")
        self.rec_ir.setChecked(False)
        self.rec_auto.toggled.connect(self._on_auto_log_changed)
        self.rec_max.valueChanged.connect(self._on_auto_log_changed)
        self.rec_ir.toggled.connect(self._on_auto_log_changed)
        g3 = QtWidgets.QGridLayout()
        g3.addWidget(btn("rec", "Start flight log", self.do_rec_start), 0, 0)
        g3.addWidget(btn("recstop", "Stop flight log", self.do_rec_stop), 0, 1)
        rr = QtWidgets.QHBoxLayout()
        rr.addWidget(self.rec_auto)
        rr.addWidget(self.rec_max)
        rr.addWidget(self.rec_ir)
        g3.addLayout(rr, 0, 2)
        g3.addWidget(btn("copy", "Copy rec (cable)", self.do_copy, "rsync newest rec_* from Jetson over USB cable"), 1, 0)
        g3.addWidget(btn("fclog", "FC log (USB)", self.do_fclog, "Download newest ULog over FC USB-C"), 1, 1)

        g4 = QtWidgets.QHBoxLayout()
        g4.addWidget(btn("home", "Set home here", self.do_set_home,
                         "Home is recorded automatically when the FC arms; this moves it to the drone's position now"))
        g4.addWidget(btn("clear", "Clear track", self.map.clear, "Clear the map track (keeps the home point)"))
        hint = QtWidgets.QLabel("views: click a tile or press 1-4")
        hint.setStyleSheet("color:%s" % C_DIM)
        g4.addWidget(hint, 1)

        g5 = QtWidgets.QGridLayout()
        self.aut_lbl = QtWidgets.QLabel("offboard_node offline (manual flight)")
        self.aut_lbl.setWordWrap(True)
        self.aut_lbl.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
        self.aut_lbl.setMinimumHeight(2 * self.aut_lbl.fontMetrics().lineSpacing())
        _css(self.aut_lbl, "color:%s" % C_DIM)
        g5.addWidget(self.aut_lbl, 0, 0, 1, 3)
        g5.addWidget(btn("rth_go", "Start RTH", self.do_rth_start,
                         "Start autonomous Return-to-Home via offboard_node (:14680); pilot override cancels"), 1, 0)
        g5.addWidget(btn("rth_stop", "Cancel RTH/Mis", self.do_autonomy_cancel,
                         "Immediately cancel active RTH or Mission and return to Position"), 1, 1)
        g5.addWidget(btn("mis_load", "Load Mission", self.do_mission_load,
                         "Load a mission JSON file and stage via POST /mission/upload"), 1, 2)
        g5.addWidget(btn("mis_go", "Start Mission", self.do_mission_start,
                         "Start staged autonomous mission via POST /mission/start (never arms FC)"), 2, 0)
        g5.addWidget(btn("mis_pause", "Pause", self.do_mission_pause,
                         "Hold current position (POST /mission/pause)"), 2, 1)
        g5.addWidget(btn("mis_resume", "Resume", self.do_mission_resume,
                         "Resume paused mission (POST /mission/resume)"), 2, 2)
        g5.addWidget(btn("rth_live", "RTH button: DRY-RUN", self.do_live_toggle,
                         "Only for the Start RTH and mission buttons here: dry-run logs what they would command, LIVE sends "
                         "it to the FC. SC up on the transmitter flies RTH live in either setting. "
                         "LIVE can be set only on the ground, disarmed, and lasts one flight (dry-run again at disarm)."),
                     3, 0, 1, 2)
        g5.addWidget(btn("pad_toggle", "Pad guide: OFF", self.do_pad_toggle,
                         "Toggle gated A3 belly precision-pad terminal guidance (POST /pad/set; auto-fallback if no pad seen)"),
                     3, 2, 1, 1)
        self.b["rth_stop"].setStyleSheet("color:#ff9f0a;font-weight:bold")

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(1000)
        self.log.setMinimumHeight(48)

        # Two splitters: the panel is as wide, and the list and the message log as tall, as the user wants them. The buttons scroll
        # when the screen is too low for all of them: before, the window needed 1131 px and its lower edge was off a 1080 px screen.
        self.side = side = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(side)
        sv.setContentsMargins(6, 0, 0, 0)
        sv.setSpacing(6)
        hr = QtWidgets.QHBoxLayout()
        hr.addWidget(self.verdict, 1)
        hr.addWidget(self.fc_chk)
        sv.addLayout(hr)
        self.controls = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(self.controls)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(4)
        for title, lay in (("Link / Jetson / FC", g1), ("VIO", g2), ("Autonomy (RTH / Mission)", g5), ("Flight log", g3), ("Map", g4)):
            lay.setContentsMargins(8, 2, 8, 6)
            cv.addWidget(group(title, lay))
        self.ctl_scroll = QtWidgets.QScrollArea()
        self.ctl_scroll.setWidgetResizable(True)
        self.ctl_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.ctl_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.ctl_scroll.setWidget(self.controls)
        self.ctl_scroll.setMinimumWidth(self.controls.minimumSizeHint().width() + self.style().pixelMetric(QtWidgets.QStyle.PM_ScrollBarExtent))
        self.ctl_scroll.setMinimumHeight(120)
        self.tabs.setMinimumHeight(150)
        self.vsplit = AutoSplit(QtCore.Qt.Vertical, self._heights, (self.tabs, self.ctl_scroll, self.log))
        sv.addWidget(self.vsplit, 1)
        self.hsplit = AutoSplit(QtCore.Qt.Horizontal, self._widths, (self.stage, side))
        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.addWidget(self.hsplit)

        # --- threads
        self.belly.ready.connect(self._on_video)
        self.ir.ready.connect(self._on_ir_video)
        self.belly.start()
        self.ir.start()
        self.irthread = self.ir  # IrPoller watches its last_mono
        self.ir_http_t = 0.0
        self.poller = Poller(self.link)
        self._status_in = Newest(self.on_status, self)
        self.poller.status.connect(self._status_in.put, QtCore.Qt.DirectConnection)
        self.poller.vio.connect(self.on_vio)
        self.poller.start()
        self.irpoller = IrPoller(self.link, self.ir)
        self._ir_in = Newest(self.on_ir, self)
        self.irpoller.ir.connect(lambda jpg: self._ir_in.put(QtGui.QImage.fromData(jpg)), QtCore.Qt.DirectConnection)  # decoded there
        self.irpoller.start()
        self.fpoll = FlightPoller(self.link)
        self._flight_in = Newest(self.on_flight, self)
        self.fpoll.flight.connect(self._flight_in.put, QtCore.Qt.DirectConnection)
        self.fpoll.start()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(250)
        self.msg("console log: %s" % self.slog.dir)
        self._ensure_default_link()
        self.update_buttons()
        self.stage.setFocus()

    # ---------- helpers
    def _ensure_default_link(self):
        """In a daemon thread, if neither wfb nor DroneJetson5G is up: wifi_ap.sh join (joins the
        Jetson's 5 GHz AP DroneJetson5G only; never starts a laptop hotspot)."""
        if os.environ.get("FLIGHT_NO_AUTO_AP") == "1" or wfb_sup_running():
            return
        ap_script = os.path.join(REPO, "real", "laptop", "wifi_ap.sh")

        def _worker():
            if wfb_sup_running() or wifi_ap_active("DroneJetson5G", None):
                return
            if not os.path.isfile(ap_script):
                self.say_sig.emit("5 GHz Wi-Fi auto-join skipped: real/laptop/wifi_ap.sh not found")
                return
            self.say_sig.emit("wfb radio off & not on DroneJetson5G: joining the Jetson's 5 GHz AP ...")
            try:
                p = subprocess.run(
                    ["bash", ap_script, "join"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=60,
                )
                last, full = _script_text(p.stdout)
                ok = p.returncode == 0
                summary = (last if ok else full) or ("rc=%d" % p.returncode)  # it failed: the reason is often not in the last line
                self.slog.write("auto_wifi_ap", {"ok": ok, "rc": p.returncode, "msg": summary})
                self.say_sig.emit("5 GHz Wi-Fi %s: %s" % (
                    "ready" if ok else "not joined (click 5 GHz Wi-Fi to retry)", summary))
            except Exception as e:  # noqa: BLE001
                self.slog.write("auto_wifi_ap", {"ok": False, "msg": str(e)})
                self.say_sig.emit("5 GHz Wi-Fi auto-join error: %s" % e)

        threading.Thread(target=_worker, daemon=True).start()

    # ---------- layout of the side panel
    def _widths(self, w):
        """Stage, panel: the panel is about 31 % wide, with "Full page" 60 %."""
        side = min(w - self.stage.minimumWidth() - 7, int(w * 0.6)) if self.view.big.isChecked() else min(620, int(w * 0.31))
        return [w - max(500, side), max(500, side)]

    def _heights(self, h):
        """Checks, buttons, messages. On a low screen not everything fits: on the ground the checks keep 300 px, armed the buttons go first."""
        log = 78
        ctl = min(self.controls.sizeHint().height() + 2, h - 14 - log - (150 if self._flying else 300))
        return [h - 14 - log - ctl, ctl, log]

    def do_big(self, on):
        self.view.big.setText("Back to buttons" if on else "Full page")
        self.ctl_scroll.setVisible(not on)
        self.vsplit.arrange(force=True)
        self.hsplit.arrange(force=True)

    def show_checks_tab(self):
        self.tabs.setCurrentIndex(0)

    def _say_autonomy(self, txt, css):
        """The line above the RTH buttons. Its box only ever grows: a text that needs one line more or less must not move the buttons
        away from under the mouse."""
        self.aut_lbl.setText(txt)
        _css(self.aut_lbl, css)
        h = self.aut_lbl.heightForWidth(self.aut_lbl.width())
        if h > self.aut_lbl.minimumHeight():
            self.aut_lbl.setMinimumHeight(h)

    # ---------- map choice, clock
    def _on_map_activated(self, _idx):
        self._map_user_picked = True

    def _sync_lidar_maps(self, st):
        maps = [str(m).strip() for m in (st.get("lidar_maps") or []) if str(m).strip()]
        active_map = str((st.get("vio_args") or {}).get("lidar_map") or "").strip()
        if active_map and active_map not in maps and active_map not in ("auto", "none"):
            maps.append(active_map)
        items = ["auto", "none"] + [m for m in maps if m not in ("auto", "none")]
        if items != self._maps_seen:
            cur = self.lidar_map.currentText()
            self._maps_seen = list(items)
            self.lidar_map.blockSignals(True)
            self.lidar_map.clear()
            self.lidar_map.addItems(items)
            if self._map_user_picked and cur in items:
                pick = cur
            elif st.get("vio_running"):
                # show what the running VIO uses ("auto", "none", or saved map)
                pick = active_map if active_map in items else ("auto" if active_map == "" else "none")
            elif DEFAULT_LIDAR_MAP in items:
                pick = DEFAULT_LIDAR_MAP
            else:
                pick = "auto"
            self.lidar_map.setCurrentIndex(items.index(pick))
            self.lidar_map.blockSignals(False)

    def _auto_clock(self, fl, now_m):
        """Set the Jetson's clock from the laptop whenever it is off, without a click (field_start.sh --clock). It has no RTC
        battery: on 2026-12-23 it was 14 days behind and flights had to be matched to their logs by hand. Only disarmed, not
        recording, seen off for 3 s; one try a minute. Needs real/jetson/install_clock.sh run once on the Jetson."""
        jclk = _num(fl.get("jetson_clock_s"))
        fc = (fl.get("vio_px4") or {}).get("fc") if isinstance(fl.get("vio_px4"), dict) else None
        st_fc = fc.get("status") if isinstance(fc, dict) else None
        armed = st_fc.get("arming_state") if isinstance(st_fc, dict) and _age(st_fc) < 5.0 else None
        if jclk is None or abs(time.time() - jclk) <= 2.0 or self.rec().get("active") or armed == 2 \
                or (self.st and self.st.get("vio_running") and armed != 1):
            self._clock_off_t = None
            return False
        if self._clock_off_t is None:
            self._clock_off_t = now_m
        if self.busy or self._clock_busy or now_m - self._clock_off_t < 3.0 or now_m < self._clock_next_t:
            return False
        self._clock_busy, self._clock_next_t = True, now_m + 60.0
        off = time.time() - jclk
        self.msg("Jetson clock is %.0f s off: setting it (VIO restarts, keep the drone still)" % off)

        def run():
            try:
                p = subprocess.run([os.path.join(REPO, "real", "laptop", "field_start.sh"), "--clock"], stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=180)
                rc, out = p.returncode, p.stdout or ""
            except Exception as e:  # noqa: BLE001
                rc, out = -1, str(e)
            last, full = _script_text(out)
            self.slog.write("auto_clock", {"off_s": round(off, 2), "rc": rc, "msg": last, "output": full})
            if rc == 3:  # not installed yet: say it once, not every minute
                self._clock_next_t = float("inf")
            self.say_sig.emit("Jetson clock set" if rc == 0 else "Jetson clock not set: %s" % (full or "no output"))
            self._clock_busy = False
        threading.Thread(target=run, daemon=True).start()
        return True

    def msg(self, text):
        """One message in the log pane (last 1000 lines) and in <session>/messages.log (all of them)."""
        line = time.strftime("%H:%M:%S ") + str(text)
        self.log.appendPlainText(line)
        try:
            with open(os.path.join(self.slog.dir, "messages.log"), "a", encoding="utf-8", errors="replace") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def run_bg(self, name, fn, done=None):
        """fn() -> (ok, msg) in a thread; done(ok, msg) back on the GUI thread."""
        self.busy = True
        self.update_buttons()
        self.msg("%s ..." % name)

        def run():
            try:
                ok, m = fn()
            except Exception as e:  # noqa: BLE001
                ok, m = False, "%s: %s" % (type(e).__name__, e)
                self.slog.write("traceback", {"name": name, "msg": pf.error_text(e)})
            self.slog.write("action", {"name": name, "ok": ok, "msg": m if isinstance(m, (str, dict, list)) else str(m)})
            self.done_sig.emit((name, ok, m, done))
        threading.Thread(target=run, daemon=True).start()

    def _done(self, arg):
        name, ok, m, done = arg
        self.busy = False
        if done:
            done(ok, m)
        else:
            self.msg("%s %s: %s" % (name, "OK" if ok else "FAILED", m))
        self.update_buttons()

    def confirm(self, title, text):
        return QtWidgets.QMessageBox.question(self, title, text) == QtWidgets.QMessageBox.Yes

    def rec(self):
        return (self.st or {}).get("rec") or {}

    def update_buttons(self):
        up = self.st is not None
        rec = self.rec()
        active = rec.get("active", False)
        running = up and self.st.get("vio_running")
        self.view.set_busy(self.busy)
        for k, b in self.b.items():
            b.setEnabled(not self.busy)
        if self.busy:
            return
        self.b["vio"].setEnabled(up and not active)
        self.b["viostop"].setEnabled(bool(running) and not active)
        self.b["rec"].setEnabled(bool(running) and not active)
        self.b["recstop"].setEnabled(active)
        self.b["copy"].setEnabled(self.copy_proc is None and bool(rec.get("last")))
        self.b["fclog"].setEnabled(os.path.exists(pf.FC_USB))
        self.b["motor"].setEnabled(os.path.exists(pf.FC_USB))
        self.b["shutdown"].setEnabled(up)
        ob = (self.fl or {}).get("offboard") if isinstance(self.fl, dict) else None
        ob_up = bool(up and isinstance(ob, dict) and _age(ob) < 3.5)
        ob_state = str((ob or {}).get("state") or "") if isinstance(ob, dict) else ""
        ob_active = ob_state in ("ENTERING", "ACTIVE_MISSION", "ACTIVE_RTH", "HOLDING", "LANDING")
        self.b["rth_go"].setEnabled(ob_up and ob_state != "ACTIVE_RTH")
        self.b["rth_stop"].setEnabled(ob_up and (ob_active or ob_state in ("PREFLIGHT_FAIL", "FAULT")))
        self.b["mis_load"].setEnabled(ob_up)
        self.b["mis_go"].setEnabled(ob_up and ob_state in ("IDLE", "CANCELLED", "HOLDING", "PREFLIGHT_FAIL", "FAULT"))
        self.b["mis_pause"].setEnabled(ob_up and ob_state == "ACTIVE_MISSION")
        self.b["mis_resume"].setEnabled(ob_up and ob_state == "HOLDING")
        live = bool(ob_up and not (ob or {}).get("dry_run", True))
        self.b["rth_live"].setText("RTH button: LIVE (this flight) - commands go to the FC" if live
                                   else "RTH button: DRY-RUN (SC switch up is always LIVE)")
        _css(self.b["rth_live"], "color:#ff453a;font-weight:bold" if live else "")
        self.b["rth_live"].setEnabled(ob_up and not ob_active)

    # ---------- checks + fixes
    def do_checks(self):
        fc_on = self.fc_chk.isChecked()  # no FC USB here = over the Jetson (pf.fc_dds_checks)

        def fn():
            try:
                return True, pf.run_all(fc_on=fc_on, log=self.slog)
            except Exception as e:  # noqa: BLE001 - run_all catches the errors of each group; this is the rest
                return False, pf.error_text(e)
        self._checking = True
        self.verdict.setText("CHECKING, about 15 s ...")
        self.verdict.setStyleSheet("color:#ffffff")
        self.show_checks_tab()
        self.run_bg("checks", fn, self.show_checks)

    def _update_verdict_banner(self, speak=False):
        if self._checking:
            return
        nf = sum(c["level"] == "fail" for c in self.checks)
        nw = sum(c["level"] == "warn" for c in self.checks)
        if nf:
            self.verdict.setText("NOT READY: %d FAIL, %d WARN" % (nf, nw))
            self.verdict.setStyleSheet("color:#ff6b60")
            if speak:
                say("Not ready. %d checks failed." % nf)
        else:
            self.verdict.setText("READY (%d WARN)" % nw if nw else "READY")
            self.verdict.setStyleSheet("color:#ffb300" if nw else "color:#7ddc84")
            if speak:
                say("Ready." if not nw else "Ready, with %d warnings." % nw)

    def show_checks(self, ok, res):
        self._checking = False
        if not ok:  # never leave the last run's READY on the screen
            res = [pf.check("link", "Laptop checks", pf.FAIL, str(res))]
        self.checks = res
        for c in res:
            m_cp = re.search(r"CP_DIST\s+([0-9.]+)\s*m", str(c.get("detail") or "")) if c.get("name") == "Collision prevention" else None
            if m_cp:
                try:
                    cp_v = float(m_cp.group(1))
                    if 0.2 <= cp_v <= 4.0:
                        self.obs.cp = cp_v
                except ValueError:
                    pass
        # Apply local source warnings before reading the verdict aloud.
        if self.fl:
            self._refresh_live_table(self.fl)
        path = pf.save_report(self.slog.dir, res)
        self.view.show_results(res, os.path.relpath(path, REPO) if path and path.startswith(REPO) else path)
        self._update_verdict_banner(speak=True)
        nf = sum(c["level"] == "fail" for c in res)
        nw = sum(c["level"] == "warn" for c in res)
        self.msg("checks: %d FAIL, %d WARN, %d total%s" % (nf, nw, len(res), ", full text in %s" % os.path.basename(path) if path else ""))

    def do_fix(self, key):
        if key == "motortest":
            return self.do_motor_test()
        if key in pf.FIXES:
            title, fn = pf.FIXES[key]
        elif key == "wifi_ap":
            ap_sh = os.path.join(REPO, "real/laptop/wifi_ap.sh")
            title = "Join the Jetson's 5 GHz AP (DroneJetson5G)"
            fn = lambda log=None: pf.in_terminal(
                "%s join" % ap_sh, "5 GHz Wi-Fi (DroneJetson5G)"
            )
        else:
            self.msg("unknown fix: %s" % key)
            return
        if key == "apply_profile":
            prof = pf.read_params_file(pf.PROFILE)
            if not self.confirm("Change FC parameters", "Dump all FC params to real/params/fc_backup, then set:\n\n%s\n\n"
                                "from %s. Drone disarmed, on the ground?" % (
                                    "\n".join("%s = %g" % kv for kv in prof.items()), os.path.basename(pf.PROFILE))):
                return

        def done(ok, m):
            self.msg("%s %s: %s" % (title, "OK" if ok else "FAILED", m))
            self.view.show_action(None if ok else title, str(m))
        self.run_bg(title, lambda: fn(log=self.slog), done)

    def do_motor_test(self):
        if not self.confirm("Motor test", "Each motor spins alone at 15 % for 2 s (motor 1, 2, 3, 4 = PX4 order).\n\n"
                            "PROPS OFF?  Battery connected, FC USB on this laptop, drone disarmed?"):
            return

        def fn():
            fc = pf.Fc()
            try:
                r = pf.motor_test(fc, self.slog.dir, say=lambda s: (say(s), self.say_sig.emit("spinning " + s)))
            finally:
                fc.close()
            return r["pass"], r["summary"]
        self.run_bg("motor test", fn, lambda ok, m: (self.msg("motor test %s: %s" % ("PASS" if ok else "FAIL", m)),
                                                     say("Motor test passed." if ok else "Motor test failed.")))

    def do_fclog(self):
        def fn():
            fc = pf.Fc()
            try:
                ok, m, _paths = fc_logs.fetch_new(fc, say=lambda s: self.say_sig.emit(s))
            finally:
                fc.close()
            return ok, m
        self.run_bg("FC log download", fn)

    # ---------- Jetson actions
    def do_start_vio(self):
        if self.st and self.st.get("vio_running") and not self.confirm(
                "Restart VIO", "VIO is running. Restart it in flight mode? (OpenVINS starts over: drone still on the ground)"):
            return
        sel_map = self.lidar_map.currentText().strip()
        if not self.lidar.isChecked():
            lmap = "none"
        elif sel_map in ("", "auto"):
            lmap = "auto"
        else:
            lmap = sel_map
        o = {
            "mode": "flight",
            "lidar": self.lidar.isChecked(),
            "exposure": 0,
            "gain": 160,
            "depth": True,
            "alternate": self.alt.isChecked(),
            "supervisor": self.sup.isChecked(),
            "lidar_map": lmap,
        }

        def fn():
            r = self.link.post("/apply", o) if self.link.base else pf.http_post("/apply", o)
            return r.get("ok"), r.get("msg")
        self.map.clear()
        self.poller.reset_since = True
        say("Starting V I O. Keep the drone still.")
        self.run_bg("start VIO (flight)", fn)

    def do_stop_vio(self):
        if not self.confirm("Stop VIO", "Stop VIO? The FC loses VIO and obstacle data (CP_DIST > 0: no sideways moves)."):
            return
        self.run_bg("stop VIO", lambda: (lambda r: (r.get("ok"), r.get("msg")))(
            self.link.post("/vio_stop", {}) if self.link.base else pf.http_post("/vio_stop", {})))

    def do_shutdown(self):
        v_fc = (self.fl or {}).get("vio_px4") if isinstance(self.fl, dict) else None
        fc_d = v_fc.get("fc") if isinstance(v_fc, dict) else None
        st_fc = fc_d.get("status") if isinstance(fc_d, dict) else None
        if isinstance(st_fc, dict) and _age(st_fc) < 5.0 and st_fc.get("arming_state") == 2:
            QtWidgets.QMessageBox.warning(self, "FC is ARMED",
                                          "Disarm the flight controller before shutting down the Jetson.")
            return
        rec_note = "\nAn active flight log will be stopped and saved first." if self.rec().get("active") else ""
        if not self.confirm(
                "Shutdown Jetson",
                "Shut down the Jetson now?%s\n\nStops VIO cleanly, flushes the SD card, and powers off the Jetson "
                "(Wi-Fi AP DroneJetson5G will disconnect). Wait ~10 s for the LED to turn off before unplugging the battery."
                % rec_note):
            return

        def fn():
            post = (lambda p, o, t=45.0: self.link.post(p, o, timeout=t)) if self.link.base else (
                lambda p, o, t=45.0: pf.http_post(p, o, timeout=t))
            r = post("/shutdown", {}, 45.0)
            if r.get("ok"):
                return True, r.get("msg") or "Jetson shutting down"
            if r.get("needs_sudo"):
                if self.rec().get("active"):
                    post("/rec_stop", {}, 40.0)
                if self.st and self.st.get("vio_running"):
                    post("/vio_stop", {}, 30.0)
                sargs = " ".join(shlex.quote(x) for x in pf.ssh_args())
                cmd = ("stty sane icrnl 2>/dev/null || true; ssh -t %s 'sync && sudo /sbin/poweroff'; "
                       "echo 'Jetson shutting down — wait ~10 s for the LED to turn off before unplugging the battery.'"
                       % sargs)
                return pf.in_terminal(cmd, "Shutdown Jetson")
            return False, r.get("msg") or "shutdown failed"

        say("Shutting down Jetson.")
        self.run_bg("shutdown Jetson", fn)

    def _on_auto_log_changed(self, *_args):
        self._auto_log_user_set = True
        req = {"enabled": self.rec_auto.isChecked(), "max_s": self.rec_max.value(), "images": self.rec_ir.isChecked()}

        def _push():
            try:
                if self.link.base:
                    self.link.post("/auto_log", req, timeout=3.0)
                else:
                    pf.http_post("/auto_log", req, timeout=3.0)
            except Exception:  # noqa: BLE001
                pass
        threading.Thread(target=_push, daemon=True).start()

    def do_rec_start(self):
        req = {"max_s": self.rec_max.value(), "images": self.rec_ir.isChecked()}
        self.run_bg("start flight log", lambda: (lambda r: (r.get("ok"), r.get("msg")))(
            self.link.post("/rec_start", req) if self.link.base else pf.http_post("/rec_start", req)))

    def do_rec_stop(self):
        self.run_bg("stop flight log", lambda: (lambda r: (r.get("ok"), r.get("msg")))(
            self.link.post("/rec_stop", {}) if self.link.base else pf.http_post("/rec_stop", {})))

    # ---------- Autonomy (RTH / Mission) actions -> bench_ctl.py -> offboard_node.py (:14680)
    def _post_jetson(self, path, payload, timeout=5.0):
        return self.link.post(path, payload, timeout=timeout) if self.link.base else pf.http_post(path, payload, timeout=timeout)

    def do_rth_start(self):
        ob = (self.fl or {}).get("offboard") or {}
        dry = " (DRY-RUN)" if ob.get("dry_run") else ""
        if not self.confirm("Start RTH%s" % dry,
                            "Command Return-to-Home%s?\n\nIt climbs to %.1f m (or stays higher), flies home and "
                            "lands. Requires airborne Position mode, sticks centred, and SB middle. Moving sticks "
                            "or flipping SB cancels immediately." % (dry, RTH_HEIGHT_M)):
            return
        def _done_rth(ok, msg):
            self.msg("start RTH %s: %s" % ("OK" if ok else "FAILED", msg))
            if not ok:
                why = concise_rth_reason(msg)
                spoken = ("Return to home refused: %s." % why) if why else "Return to home refused."
                self.announcer.speak("rth_refused", spoken, priority=True, cooldown_s=1.0)
        self.run_bg("start RTH", lambda: (lambda r: (bool(r.get("ok")), r.get("msg") or r.get("state") or str(r)))(
            self._post_jetson("/rth/start", {"height_m": RTH_HEIGHT_M, "use_breadcrumbs": True})), _done_rth)

    def do_live_toggle(self):
        ob = (self.fl or {}).get("offboard") or {}
        to_live = bool(ob.get("dry_run", True))
        if to_live:
            if not self.confirm("RTH LIVE",
                                "Make the NEXT FLIGHT LIVE?\n\nStart RTH will then fly the drone (Offboard). Only on "
                                "the ground, disarmed. Sticks or SB take over at once. Back to dry-run at disarm."):
                return
            say("R T H live for the next flight.")
        else:
            say("R T H dry run.")
        self.run_bg("RTH live" if to_live else "RTH dry-run",
                    lambda: (lambda r: (bool(r.get("ok")), r.get("msg") or r.get("state") or str(r)))(
                        self._post_jetson("/live/set", {"live": to_live})))

    def do_pad_toggle(self):
        ob = (self.fl or {}).get("offboard") or {}
        rth_d = ob.get("rth") if isinstance(ob.get("rth"), dict) else {}
        to_en = not bool(rth_d.get("pad_guidance_enabled", False))
        self.run_bg("pad guidance ON" if to_en else "pad guidance OFF",
                    lambda: (lambda r: (bool(r.get("ok")), r.get("msg") or r.get("state") or str(r)))(
                        self._post_jetson("/pad/set", {"enabled": to_en})))

    def do_autonomy_cancel(self):
        ob = (self.fl or {}).get("offboard") or {}
        path = "/rth/cancel" if ob.get("active_mode") == "rth" or ob.get("state") == "ACTIVE_RTH" else "/mission/cancel"
        say("Cancelling autonomy.")
        self.run_bg("cancel autonomy", lambda: (lambda r: (bool(r.get("ok")), r.get("msg") or r.get("state") or str(r)))(
            self._post_jetson(path, {})))

    def do_mission_load(self):
        start_dir = os.path.join(REPO, "sim", "missions")
        if not os.path.isdir(start_dir):
            start_dir = REPO
        fname, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Mission JSON", start_dir, "Mission JSON (*.json);;All files (*)")
        if not fname:
            return
        try:
            with open(fname) as f:
                mission = json.load(f)
        except (OSError, ValueError) as e:
            self.msg("load mission failed: %s" % e)
            return
        self._staged_mission = mission
        self.run_bg("upload mission", lambda: (lambda r: (bool(r.get("ok")), r.get("msg") or r.get("state") or str(r)))(
            self._post_jetson("/mission/upload", {"mission": mission})))

    def do_mission_start(self):
        ob = (self.fl or {}).get("offboard") or {}
        dry = " (DRY-RUN)" if ob.get("dry_run") else ""
        if not self.confirm("Start Mission%s" % dry,
                            "Start staged autonomous mission%s?\n\nNever arms FC. Pilot sticks or SB switch "
                            "cancel immediately." % dry):
            return
        payload = {"mission": self._staged_mission} if self._staged_mission is not None else {}
        say("Starting mission.")
        self.run_bg("start mission", lambda: (lambda r: (bool(r.get("ok")), r.get("msg") or r.get("state") or str(r)))(
            self._post_jetson("/mission/start", payload)))

    def do_mission_pause(self):
        self.run_bg("pause mission", lambda: (lambda r: (bool(r.get("ok")), r.get("msg") or r.get("state") or str(r)))(
            self._post_jetson("/mission/pause", {})))

    def do_mission_resume(self):
        self.run_bg("resume mission", lambda: (lambda r: (bool(r.get("ok")), r.get("msg") or r.get("state") or str(r)))(
            self._post_jetson("/mission/resume", {})))

    def do_copy(self):
        name = (self.rec().get("last") or {}).get("name")
        if not name:
            return
        os.makedirs(os.path.join(REPO, "data_bench"), exist_ok=True)
        self.msg("copying %s over the USB cable ..." % name)
        self.copy_proc = QtCore.QProcess(self)
        self.copy_proc.finished.connect(lambda code, _s: self._copied(name, code))
        self.copy_proc.start("rsync", ["-a", "-e", "ssh -o ConnectTimeout=5", "jetson:drone_ws/data/%s" % name,
                                       os.path.join(REPO, "data_bench") + "/"])
        self.update_buttons()

    def _copied(self, name, code):
        self.msg("copy %s: %s" % (name, "done -> data_bench/%s" % name if code == 0 else "FAILED (cable in?)"))
        self.slog.write("copy", {"name": name, "rc": code})
        self.copy_proc = None
        self.update_buttons()

    # ---------- live HUD + in-place check-table updates
    @staticmethod
    def _bat_current_str(bat, armed=False):
        """Format battery current cleanly: prefer pos_supervisor's 1 s EMA (current_filt_a) to avoid
        raw ADC ripple (log17: -2.7..+58 A when BAT1_I_FILT=0). While armed, also show PX4's 50 s
        current_average_a (ignored while disarmed because PX4 resets it to BAT_AVRG_CURRENT=22.5 A)."""
        if not isinstance(bat, dict):
            return "- A"
        cf = _num(bat.get("current_filt_a"))
        ca = _num(bat.get("current_average_a"))
        cr = _num(bat.get("current_a"))
        cur_from_ca = False
        if cf is not None and cf >= 0:
            cur = cf
        elif armed and ca is not None and ca >= 0:
            cur = ca
            cur_from_ca = True
        elif cr is not None and cr >= 0:
            cur = cr
        else:
            return "- A"
        s = "%.2f A" % cur
        if armed and ca is not None and ca > 0 and not cur_from_ca:
            s += " (avg %.1f A)" % ca
        return s

    def _update_fc_hud(self, v, running):
        L = self.lbl
        v = v if isinstance(v, dict) else None
        fc = (v.get("fc") if isinstance(v.get("fc"), dict) else {}) if v else {}
        v_fresh = status_age(v) < 3.5
        st_tmp = fc.get("status") if (v_fresh and isinstance(fc.get("status"), dict)) else None
        armed_now = bool(st_tmp and _age(st_tmp) <= 3.5 and st_tmp.get("arming_state") == 2)

        # 1. Battery row (with resting OCV / sag-compensation readout when offboard telemetry is fresh)
        ob_bat = (self.fl or {}).get("offboard") if isinstance(self.fl, dict) else None
        saf_bat = (ob_bat.get("safety") if (isinstance(ob_bat, dict) and _age(ob_bat) < 3.5
                                            and isinstance(ob_bat.get("safety"), dict)) else {})
        v_rest = _num(saf_bat.get("battery_v_cell_rest"))
        sag_on = bool(saf_bat.get("bat_sag_comp_enabled", False))
        bat = fc.get("battery") if (v_fresh and isinstance(fc.get("battery"), dict)) else None
        bat_vv = _num(bat.get("voltage_v")) if bat else None
        if bat and _age(bat) < 5.0 and bat.get("connected") and bat_vv is not None and bat_vv > 1.0:
            cells = max(1, int(_num(bat.get("cell_count"), 4)))
            per = bat_vv / cells
            cur_s = self._bat_current_str(bat, armed=armed_now)
            rem = _num(bat.get("remaining"))
            if rem is not None and rem >= 0:
                pct = rem if rem > 1.05 else rem * 100.0
                rem_s = ", %.0f %%" % pct
            else:
                rem_s = ""
            ocv_s = ""
            if v_rest is not None and v_rest > 1.0:
                ocv_s = " | OCV %.2f V/c%s" % (v_rest, " [sag-comp]" if sag_on else "")
            L["bat"].setText("%.2f V = %.2f V/cell (%dS), %s%s%s" % (bat_vv, per, cells, cur_s, rem_s, ocv_s))
            v_col = v_rest if (sag_on and v_rest is not None and per >= 3.35) else per
            _css(L["bat"], "color:#43a047" if v_col >= 3.85 else ("color:#fb8c00" if v_col >= 3.70 else "color:#e53935"))
        elif v_fresh and fc:
            L["bat"].setText("no battery voltage (flight battery disconnected?)")
            _css(L["bat"], "color:#e53935")
        else:
            L["bat"].setText("waiting for FC DDS telemetry" if running else "-")
            _css(L["bat"], "color:#fb8c00" if running else "")

        # 2. FC state / RC row (rich HTML badges)
        st_fc = fc.get("status") if (v_fresh and isinstance(fc.get("status"), dict)) else None
        ekf = (fc.get("ekf") if isinstance(fc.get("ekf"), dict) else {}) if v_fresh else {}
        rng = (fc.get("rng") if isinstance(fc.get("rng"), dict) else {}) if v_fresh else {}
        rc = fc.get("rc") if (v_fresh and isinstance(fc.get("rc"), dict)) else None
        if st_fc and _age(st_fc) <= 3.5:
            armed = st_fc.get("arming_state") == 2
            arm_b = _pill("ARMED", "#d32f2f") if armed else _pill("DISARMED", "#2e7d32")
            nav = st_fc.get("nav_state")
            mode_nm = pf.NAV_STATES.get(nav, "mode %s" % nav)
            mode_b = _pill(mode_nm, "#1565c0" if nav == 2 else "#ef6c00")

            db = _num(rng.get("dist_bottom"))
            rng_ok = (db is not None and rng.get("dist_bottom_valid")
                      and not ekf.get("cs_rng_fault") and not ekf.get("cs_rng_stuck"))
            if db is not None:
                cm = int(round(db * 100.0))
                rng_b = ('<b style="color:%s">PB04&nbsp;%d&nbsp;cm%s</b>'
                         % ("#2e7d32" if rng_ok else "#ef6c00", cm, "" if rng_ok else "!"))
            else:
                rng_b = '<b style="color:#d32f2f">PB04&nbsp;--</b>'

            pos = self.position or position_status(v)
            f_badges = [
                _pill("flow", "#2e7d32") if ekf.get("cs_opt_flow") else _pill("flow:off", "#546e7a", "#eceff1", False),
                _pill("EV pos", "#2e7d32" if pos.state == "tracking" else "#ef6c00")
                if ekf.get("cs_ev_pos") else _pill("EV pos:off", "#ef6c00"),
                _pill("EV yaw", "#2e7d32") if ekf.get("cs_ev_yaw") else _pill("EV yaw:off", "#ef6c00"),
            ]
            if ekf.get("cs_ev_vel"):
                vel_src = v.get("vel_src")
                belly_d = v.get("belly") if isinstance(v.get("belly"), dict) else {}
                belly_on = bool(belly_d.get("on"))
                if vel_src == "belly" or (vel_src is None and belly_on):
                    f_badges.append(_pill("belly vel", "#2e7d32"))
                elif vel_src == "vio":
                    f_badges.append(_pill("VIO vel", "#0277bd"))
                elif vel_src == "zero":
                    f_badges.append(_pill("zero vel", "#00838f"))
                elif v.get("source") is not None:
                    f_badges.append(_pill("EV vel", "#0277bd"))
                else:
                    f_badges.append(_pill("EV vel!", "#d32f2f"))
            if v.get("ekf_vel_suspect"):
                f_badges.append(_pill("EKF vel!", "#ef6c00"))
            src = v.get("source")
            if src is not None:
                src_col = {"lidar": "#00695c", "lidar_r2": "#0277bd", "lidar_odom": "#00897b", "vio": "#2e7d32",
                           "holdover": "#ef6c00", "land": "#6a1b9a"}.get(src, "#c62828")
                f_badges.append(_pill(pos.label, src_col if pos.state == "tracking" else "#ef6c00"))
                if v.get("hover_hold"):
                    f_badges.append(_pill("hover_hold", "#00838f"))

            rc_ok = bool(rc and _age(rc) <= 1.5 and rc.get("valid"))
            if rc_ok:
                rc_b = '<b style="color:#2e7d32">RC&nbsp;OK</b>&nbsp;(thr&nbsp;%+.2f)' % _num(rc.get("throttle"), 0.0)
            else:
                rc_b = _pill("RC LOST", "#d32f2f")

            L["fc_state"].setText("%s %s %s %s %s" % (
                arm_b, mode_b, rng_b, " ".join(f_badges), rc_b))
            _css(L["fc_state"], "")
        elif v_fresh:
            L["fc_state"].setText(_pill("NO FC DDS", "#d32f2f") + " waiting for vehicle_status on TEL1")
        else:
            L["fc_state"].setText(html.escape("waiting for VIO / DDS" if running else "-"))

        # 3. ESC thermal / RPM row (cross-checked for AM32 EDT ADC/VREF drift)
        if "esc" in L:
            esc = fc.get("esc") if (v_fresh and isinstance(fc.get("esc"), dict)) else None
            if esc and _age(esc) < 5.0:
                temps = esc.get("temps_c") if isinstance(esc.get("temps_c"), (list, tuple)) else []
                rpms = esc.get("rpms") if isinstance(esc.get("rpms"), (list, tuple)) else []
                parts = []
                for idx in range(min(4, max(len(temps), len(rpms)))):
                    tv = _num(temps[idx]) if idx < len(temps) else None
                    rv = _num(rpms[idx]) if idx < len(rpms) else None
                    tc = ("%.0fC" % tv) if tv is not None else "-"
                    rm = ("%d" % int(round(rv))) if (rv is not None and rv != 0) else "0"
                    parts.append("M%d %s/%s" % (idx + 1, tc, rm))
                if esc.get("edt_suspect"):
                    ratio = _num(esc.get("edt_v_ratio"))
                    r_s = (" V=%.2fx" % ratio) if ratio is not None else ""
                    L["esc"].setText("%s  [AM32 EDT drift suspect%s: temp unreliable]" % ("  ".join(parts), r_s))
                    _css(L["esc"], "color:#0288d1")
                else:
                    mc = _num(esc.get("max_c"))
                    L["esc"].setText("  ".join(parts) + ("  (max %.0f C)" % mc if mc is not None else ""))
                    _css(L["esc"], "color:#e53935" if (mc is not None and mc >= 100) else (
                        "color:#fb8c00" if (mc is not None and mc >= 90) else (
                            "color:#43a047" if mc is not None else "")))
            else:
                L["esc"].setText("no /fmu/out/esc_status over DDS" if v_fresh else "-")
                _css(L["esc"], "")

        # 4. Autonomy / Offboard row + side panel label
        ob = (self.fl or {}).get("offboard") if isinstance(self.fl, dict) else None
        if isinstance(ob, dict) and _age(ob) < 3.5:
            ost = str(ob.get("state") or "IDLE")
            dry_s = " [DRY-RUN]" if ob.get("dry_run") else ""
            rdy = ob.get("ready") if isinstance(ob.get("ready"), dict) else {}
            fails = rdy.get("failures") if isinstance(rdy.get("failures"), (list, tuple)) else []
            mis = ob.get("mission") if isinstance(ob.get("mission"), dict) else {}
            rth_d = ob.get("rth") if isinstance(ob.get("rth"), dict) else {}
            detail = ""
            if ost == "ACTIVE_RTH":
                ym = rth_d.get("yaw_mode")
                ym_s = (", yaw:%s" % ym) if (ym and ym != "normal") else ""
                detail = " | RTH %s (%.1f m%s%s%s)" % (
                    rth_d.get("phase") or "?", _num(rth_d.get("home_dist_m"), 0.0),
                    ", pad" if rth_d.get("pad_locked") else "", ym_s, rth_note(rth_d))
            elif ost == "ACTIVE_MISSION":
                tc = int(_num(mis.get("task_count"), 0))
                ti = int(_num(mis.get("task_idx"), 0))
                if tc > 0:
                    shown_i = max(1, min(ti + 1, tc))
                    detail = " | %s %d/%d (%s)" % (
                        mis.get("name") or "mission", shown_i, tc, mis.get("phase") or "-")
                else:
                    why_h = ob.get("last_reason") or mis.get("reason") or "active"
                    detail = " | %s" % why_h
            elif ost == "HOLDING":
                amode = str(ob.get("active_mode") or "").lower()
                why_h = ob.get("last_reason") or mis.get("reason") or "holding"
                tc = int(_num(mis.get("task_count"), 0))
                ti = int(_num(mis.get("task_idx"), 0))
                if amode == "rth":
                    detail = " | RTH: %s" % why_h
                elif tc > 0 and ob.get("last_reason"):
                    shown_i = max(1, min(ti + 1, tc))
                    detail = " | %s %d/%d (%s)" % (
                        mis.get("name") or "mission", shown_i, tc, why_h)
                elif tc > 0:
                    shown_i = max(1, min(ti + 1, tc))
                    detail = " | %s %d/%d (%s)" % (
                        mis.get("name") or "mission", shown_i, tc, mis.get("phase") or "-")
                else:
                    detail = " | %s" % why_h
            elif not rdy.get("ok") and fails:
                detail = " | wait: " + ", ".join(str(x) for x in fails)
            txt = "%s%s%s" % (ost, dry_s, detail)
            sc = ob.get("rc_rth") if isinstance(ob.get("rc_rth"), dict) else None
            if sc and sc.get("aux_index"):
                a = sc.get("aux")
                pos = ("?" if a is None else ("UP" if a >= 0.5 else ("down" if a <= -0.5 else "middle")))
                txt += " | SC %s%s" % (pos, "" if a is None else " (aux%s %+.2f)" % (sc.get("aux_index"), a))
                if sc.get("active"):
                    txt += " RTH"
            col = "#e53935" if ost == "FAULT" else (
                "#0a84ff" if ost in ("ACTIVE_MISSION", "ACTIVE_RTH", "ENTERING", "LANDING") else (
                    "#fb8c00" if ost == "HOLDING" else ("#43a047" if rdy.get("ok") else C_DIM)))
            if "autonomy" in L:
                L["autonomy"].setText(txt)
                _css(L["autonomy"], "color:%s" % col)
            if "pad_toggle" in self.b:
                pad_en = bool(rth_d.get("pad_guidance_enabled", False))
                self.b["pad_toggle"].setText("Pad guide: ON" if pad_en else "Pad guide: OFF")
                _css(self.b["pad_toggle"], "color:#43a047;font-weight:bold" if pad_en else "")
            self._say_autonomy(txt, "color:%s;font-weight:bold" % col)
        else:
            if "autonomy" in L:
                L["autonomy"].setText("offboard_node offline")
                _css(L["autonomy"], "")
            if "pad_toggle" in self.b:
                self.b["pad_toggle"].setText("Pad guide: -")
                _css(self.b["pad_toggle"], "")
            self._say_autonomy("offboard_node offline (manual flight)", "color:%s" % C_DIM)

        # 4b. R&D Tech Stack status pills
        if "tech" in L:
            fl_d = self.fl if isinstance(self.fl, dict) else {}
            tech_d = (v.get("tech") if (v_fresh and isinstance(v.get("tech"), dict)) else {}) if v else {}
            ir_tex = fl_d.get("ir_texture") if isinstance(fl_d.get("ir_texture"), dict) else None
            pad_fix = fl_d.get("pad_fix") if isinstance(fl_d.get("pad_fix"), dict) else None
            ob_ok = isinstance(ob, dict) and _age(ob) < 3.5
            rth_t = (ob.get("rth") if (ob_ok and isinstance(ob.get("rth"), dict)) else {})
            saf_t = (ob.get("safety") if (ob_ok and isinstance(ob.get("safety"), dict)) else {})
            t_badges = []
            if ir_tex and _age(ir_tex) < 5.0:
                bk = str(ir_tex.get("backend") or "")
                ts = _num(ir_tex.get("texture_score"))
                ir_lbl = "CUDA" if "cuda" in bk.lower() else ("IR:%s" % bk if bk else "IR")
                if ts is not None:
                    ir_lbl += " tex %.0f" % ts
                t_badges.append(_pill(ir_lbl, "#00695c" if "cuda" in bk.lower() else "#0277bd"))
            if tech_d.get("fusion_ekf"):
                t_badges.append(_pill("FusionEKF", "#2e7d32"))
            if tech_d.get("online_cal"):
                sb = _num(v.get("fusion_s_belly")) if v else None
                tb = _num(v.get("fusion_theta_belly_deg")) if v else None
                bc_lbl = ("BellyCal %.2f/%.1f°" % (sb, tb)) if (sb is not None and tb is not None) else "BellyCal"
                t_badges.append(_pill(bc_lbl, "#2e7d32"))
            if tech_d.get("depth_vlidar"):
                t_badges.append(_pill("DepthVLidar", "#0277bd"))
            if v_fresh and v and (_num(v.get("lidar_odom_age_s"), 0.0) > 0 or v.get("source") == "lidar_odom"):
                t_badges.append(_pill("LidarOdom", "#00897b"))
            ha_d = v.get("home_anchor") if (v_fresh and v and isinstance(v.get("home_anchor"), dict)) else None
            if ha_d and ha_d.get("ready"):
                t_badges.append(_pill("HomeAnchor", "#2e7d32" if ha_d.get("ok") else "#ef6c00"))
            elif tech_d.get("home_anchor"):
                t_badges.append(_pill("HomeAnchor", "#546e7a", "#eceff1", False))
            if saf_t.get("bat_sag_comp_enabled"):
                t_badges.append(_pill("SagComp", "#2e7d32"))
            if rth_t.get("pad_guidance_enabled"):
                pf_locked = bool(pad_fix and _age(pad_fix) < 1.5 and pad_fix.get("locked"))
                t_badges.append(_pill("Pad:LOCK" if pf_locked else "Pad:ON", "#2e7d32" if pf_locked else "#0277bd"))
            L["tech"].setText(" ".join(t_badges) if t_badges else "-")

        # 5. Auto-Map / Lidar map status row
        if "auto_map" in L:
            am = v.get("auto_map") if (v_fresh and isinstance(v.get("auto_map"), dict)) else None
            if am:
                am_mode = str(am.get("mode") or "auto")
                am_st = str(am.get("status") or "?")
                am_name = str(am.get("active_map") or "")
                sc = _num(am.get("match_score"))
                upd = int(_num(am.get("updates"), 0))
                chk = int(_num(am.get("candidates_checked"), 0))
                bits = ["%s: %s" % (am_mode, am_st)]
                if am_name:
                    bits.append(am_name)
                if sc is not None:
                    bits.append("inl %.0f%%" % (100.0 * sc))
                if upd > 0:
                    bits.append("+%d upd" % upd)
                elif am_st == "searching" and chk > 0:
                    bits.append("checked %d" % chk)
                note, _sure = map_note(am)
                if not note and am.get("away"):
                    note = "no lock: take-off spot not in the map?"
                if note:
                    bits.append(note)
                mp = v.get("map_place") if isinstance(v.get("map_place"), dict) else {}
                if isinstance(mp.get("xy"), (list, tuple)) and len(mp["xy"]) == 2:      # to note down a point for a mission
                    bits.append("here x %.2f y %.2f%s" % (mp["xy"][0], mp["xy"][1], "" if mp.get("sure") else " (not sure)"))
                L["auto_map"].setText(" | ".join(bits))
                _css(L["auto_map"], 
                    "color:#fb8c00" if note else "color:#43a047" if am_st in ("matched", "ready") else (
                        "color:#0a84ff" if am_st == "updating" else (
                            "color:#fb8c00" if am_st in ("searching", "building") else "")))
            elif v_fresh and isinstance(v.get("self_map"), dict):
                sm = v["self_map"]
                L["auto_map"].setText("self-map: %s (%d scans, %d builds)" % (
                    sm.get("state", "?"), int(_num(sm.get("scans"), 0)), int(_num(sm.get("builds"), 0))))
                _css(L["auto_map"], "color:#43a047" if sm.get("state") == "ready" else "color:#fb8c00")
            else:
                L["auto_map"].setText("-" if not running else "waiting for lidar map state")
                _css(L["auto_map"], "")

    def _refresh_live_table(self, fl):
        """Update live telemetry check rows in-place without resetting static USB parameter check rows."""
        if not self.checks or not isinstance(fl, dict) or not fl:
            return
        updates = {}
        v = fl.get("vio_px4") if isinstance(fl.get("vio_px4"), dict) else None
        cam = fl.get("cam") if isinstance(fl.get("cam"), dict) else {}
        pos = position_status(v, cam)
        if pos.state != "stale":
            is_sup = "source" in v
            rate = _num(v.get("rate_hz"), 0.0)
            q_num = _num(v.get("q"))
            q = int(q_num) if q_num is not None else None
            src = v.get("source")
            pub_hz = _num(cam.get("pub_hz"))
            cam_bad = pub_hz is not None and pub_hz < 5.0
            if v.get("waiting_fc"):
                lvl, det = "fail", "%.1f Hz, lag %s ms, q %s, session %s; waiting for PX4 vehicle_attitude" % (
                    rate, v.get("lag_ms"), q, v.get("session"))
            elif waiting_on_ground(v, cam):
                if pos.state == "standby":
                    lvl, det = "ok", "0.0 Hz (still on ground: OpenVINS ZUPT active, poses start on motion; lidar >= 35 cm)"
                else:
                    lvl, det = "warn", "0.0 Hz, q %s %s [none], session %s (standby on ground: waits for q >= 50 or lidar >= 35 cm)" % (
                        q, v.get("why", ""), v.get("session"))
            else:
                lvl, why = "ok", []
                min_rate = 5.0 if is_sup else 8.0
                if rate < min_rate:
                    lvl = "fail" if lvl == "fail" or rate < 4 else "warn"
                    why.append("rate %.1f Hz (< %.0f)" % (rate, min_rate))
                    if cam_bad:
                        why.append("D430 camera %.1f Hz" % pub_hz)
                raw_lag = v.get("lag_ms")
                if raw_lag is not None:
                    lag_v = _num(raw_lag)
                    if lag_v is None:
                        lvl = "fail"
                        why.append("lag invalid (%r)" % (raw_lag,))
                    elif lag_v > 150:
                        lvl = "fail" if lag_v > 200 else ("warn" if lvl == "ok" else lvl)
                        why.append("lag %d ms (EKF2_DELAY_MAX 200)" % int(round(lag_v)))
                if q is None or q < 50:
                    lvl = "warn" if lvl == "ok" else lvl
                    why.append("quality %s %s (EKF ignores < 50)" % (q, v.get("why", "")))
                src_s = (" [%s%s]" % (src, " hover_hold" if v.get("hover_hold") else "")) if src else ""
                det = "%.1f Hz, lag %s ms, q %s%s, session %s%s" % (
                    rate, raw_lag, q, src_s, v.get("session"), ("; " + "; ".join(why)) if why else "")
            if pos.state in ("holdover", "unknown"):
                lvl = "fail"  # no independent position for a READY preflight verdict
            elif pos.state not in ("tracking", "standby") and lvl == "ok":
                lvl = "warn"
            if is_sup:
                det = "%s: %s; %s" % (pos.label, pos.detail, det)
            updates["VIO -> FC"] = (lvl, det)
            updates["VIO -> FC (vio_px4)"] = (lvl, det)
            ep_xy = _xy(v.get("ekf_pos"))
            vp_xy = _xy(v.get("vio_pos"))
            if pos.state != "tracking":
                # Comparing EKF to its own propagated position is not a cross-check.
                updates["EKF vs VIO position"] = ("info" if pos.state == "standby" else "warn",
                                                   "No independent comparison: %s" % pos.label)
            elif ep_xy is not None and vp_xy is not None:
                d = math.hypot(ep_xy[0] - vp_xy[0], ep_xy[1] - vp_xy[1])
                updates["EKF vs VIO position"] = ("ok" if d < 0.3 else ("warn" if d < 1.0 else "fail"),
                                                  "%.2f m apart" % d)
            else:
                updates["EKF vs VIO position"] = ("info", "Position comparison unavailable")
            att_xy = _xy(v.get("att_deg"))
            if att_xy is not None:
                updates["Level on the ground"] = ("ok" if max(abs(att_xy[0]), abs(att_xy[1])) < 5 else "warn",
                                                  "roll %+.1f, pitch %+.1f deg" % (att_xy[0], att_xy[1]))
        elif fl.get("running"):
            det = pos.detail
            updates["EKF vs VIO position"] = ("warn", det)
            updates["VIO -> FC"] = ("fail", det)
            updates["VIO -> FC (vio_px4)"] = ("fail", det)

        o = fl.get("obstacles") if isinstance(fl.get("obstacles"), dict) else None
        if o and _age(o) < 2.0:
            r = _num(o.get("rate_hz"), 0.0)
            lvl = "ok" if r >= 6 else ("warn" if r >= 3 else "fail")
            args_v = fl.get("vio_args") if isinstance(fl.get("vio_args"), dict) else {}
            if (o.get("depth_on", True) and not o.get("depth")) or (args_v.get("lidar", True) and not o.get("lidar")):
                lvl = "fail"
            dhz = _num(o.get("depth_hz"))
            if dhz is not None and dhz < 3:
                lvl = "warn" if lvl == "ok" else lvl
            sbins = _sanitize_bins(o.get("bins")) or []
            known = [b for b in sbins if b < UNKNOWN]
            near = min(known) if known else None
            updates["Obstacles -> FC"] = (
                lvl,
                "%.1f Hz (lidar %s Hz, depth %s Hz), nearest %s" % (
                    r, o.get("lidar_hz", "on" if o.get("lidar") else "OFF"),
                    o.get("depth_hz", "on" if o.get("depth") else "OFF"),
                    "%d cm" % near if near is not None else "-"),
            )
        elif fl.get("running"):
            updates["Obstacles -> FC"] = ("fail", "no state: with CP_DIST > 0 PX4 will not move sideways without it")

        fc = (v.get("fc") if isinstance(v.get("fc"), dict) else {}) if v else {}
        if status_age(v) < 5.0 and fc:
            st_fc = fc.get("status") if isinstance(fc.get("status"), dict) else None
            if st_fc and _age(st_fc) <= 3.0:
                updates["FC link (DDS via the Jetson)"] = (
                    "ok",
                    "vehicle_status %.1f s old%s" % (
                        _age(st_fc, 0.0), ", FC USB connected (CBRK_USB_CHK)" if st_fc.get("usb_connected") else ""),
                )
                armed = st_fc.get("arming_state") == 2
                updates["FC disarmed"] = ("fail" if armed else "ok", "armed!" if armed else "disarmed")
                nav = st_fc.get("nav_state")
                updates["Flight mode"] = ("ok" if nav == 2 else "warn", "%s%s" % (
                    pf.NAV_STATES.get(nav, str(nav)), "" if nav == 2 else " (take off in Position)"))
            bat = fc.get("battery") if isinstance(fc.get("battery"), dict) else None
            if bat is not None:
                bat_vv = _num(bat.get("voltage_v"))
                if _age(bat) > 5.0 or not bat.get("connected") or bat_vv is None or bat_vv <= 0.0:
                    updates["Battery"] = ("fail", "no battery voltage (flight battery not connected?)")
                else:
                    cells = max(1, int(_num(bat.get("cell_count"), 4)))
                    per = bat_vv / cells
                    lvl = "fail" if per > 4.3 else "ok" if per >= 3.85 else ("warn" if per >= 3.7 else "fail")     # > 4.3: wrong cell count
                    rem = _num(bat.get("remaining"))
                    pct_s = (", %.0f %%" % (rem if rem > 1.05 else rem * 100.0)) if (rem is not None and rem >= 0) else ""
                    armed_tbl = bool(st_fc and _age(st_fc) <= 3.5 and st_fc.get("arming_state") == 2)
                    updates["Battery"] = (lvl, "%.2f V = %.2f V/cell (%dS), %s%s" % (
                        bat_vv, per, cells, self._bat_current_str(bat, armed=armed_tbl), pct_s))
            rng = fc.get("rng") if isinstance(fc.get("rng"), dict) else None
            ekf = fc.get("ekf") if isinstance(fc.get("ekf"), dict) else {}
            if rng:
                db = _num(rng.get("dist_bottom"))
                ok_r = (bool(rng.get("dist_bottom_valid")) and db is not None
                        and ekf.get("cs_rng_hgt", True) is not False
                        and not ekf.get("cs_rng_fault") and not ekf.get("cs_rng_stuck"))
                cm_s = "%d cm (%.2f m)" % (int(round(db * 100)), db) if db is not None else "nan"
                updates["Rangefinder (PB04)"] = (
                    "ok" if ok_r else "warn",
                    "EKF distance to ground %s, %s%s" % (
                        cm_s, "valid" if rng.get("dist_bottom_valid") else "NOT valid",
                        ", fault" if ekf.get("cs_rng_fault") or ekf.get("cs_rng_stuck") else ""),
                )
            if ekf:
                faults = [n for n in ("cs_baro_fault", "cs_rng_fault", "cs_rng_stuck",
                                      "fs_bad_acc_vertical", "fs_bad_acc_clipping") if ekf.get(n)]
                vel_src = v.get("vel_src")
                ev_vel_lbl = "VIO vel" if vel_src == "vio" else ("zero vel" if vel_src == "zero" else "belly vel")
                aid = [n for n, k in (("EV pos", "cs_ev_pos"), ("EV yaw", "cs_ev_yaw"), (ev_vel_lbl, "cs_ev_vel"),
                                      ("flow", "cs_opt_flow"), ("range hgt", "cs_rng_hgt"), ("baro hgt", "cs_baro_hgt"))
                       if ekf.get(k)]
                if v.get("source") and v["source"] != "none":
                    aid.append("sup:" + str(v["source"]) + ("+hover" if v.get("hover_hold") else ""))
                tilt, yaw = ekf.get("cs_tilt_align"), ekf.get("cs_yaw_align")
                lvl = "fail" if faults or not tilt else (
                    "ok" if ekf.get("cs_ev_pos") and yaw and pos.state == "tracking" else "warn")
                updates["EKF2 solution"] = (
                    lvl,
                    "%s; fusing %s%s" % (
                        "tilt + yaw aligned" if tilt and yaw else (
                            "tilt NOT aligned" if not tilt else "yaw not aligned (waits for VIO yaw)"),
                        ", ".join(aid) or "nothing",
                        ("; faults " + ", ".join(faults)) if faults else (
                            "" if ekf.get("cs_ev_pos") else " (no VIO position yet: OpenVINS initialised? quality >= 50?)")),
                )
            bc = pf.belly_check(v, self.fl)
            updates[bc["name"]] = (bc["level"], bc["detail"])
            ec = pf.esc_dds_check(fc)
            updates[ec["name"]] = (ec["level"], ec["detail"])
            oc = pf.offboard_dds_check(self.fl)
            updates[oc["name"]] = (oc["level"], oc["detail"])
            rc = fc.get("rc") if isinstance(fc.get("rc"), dict) else None
            if rc is not None:
                rc_age = _age(rc)
                if rc_age > 1.5 or not rc.get("valid"):
                    updates["RC link"] = ("fail", "no manual_control_setpoint for %.1f s: transmitter on?" % rc_age)
                else:
                    updates["RC link"] = ("ok", "sticks arriving (source %s), throttle %+.2f" % (
                        rc.get("data_source"), _num(rc.get("throttle"), 0.0)))

        if not updates:
            return
        lvl_changed = False
        for r, c in enumerate(self.checks):
            nm = c["name"]
            upd = updates.get(nm)
            if upd is None and nm.startswith("VIO -> FC"):
                upd = updates.get("VIO -> FC")
            if upd is None or (c["level"], c["detail"]) == upd:
                continue
            lvl_changed |= c["level"] != upd[0]
            c["level"], c["detail"] = upd
            self.view.changed(r)
        self.view.flush()
        if lvl_changed:
            self._update_verdict_banner(speak=False)

    # ---------- updates
    def on_status(self, st):
        self.st = st if isinstance(st, dict) else None
        L = self.lbl
        if self.st is None:
            L["link"].setText("Jetson not reachable (radio 10.5.0.2 / cable 192.168.55.1 / 5G AP / Wi-Fi)")
            _css(L["link"], "color:#e53935")
            self.update_buttons()
            return
        st = self.st
        self._sync_lidar_maps(st)
        scan_warn = self.fpoll.scan_warn
        L["link"].setText("%s, %.0f ms%s" % (
            self.link.name, _num(self.link.rtt, 0.0) * 1000,
            " — close GNOME Settings (Wi-Fi scanning!)" if scan_warn else (
                ". Jetson radio: %s" % st["radio"] if self.link.name == "radio" and st.get("radio") else "")))
        _css(L["link"], "color:#43a047" if (self.link.name in ("radio", "wifi_ap", "cable") and not scan_warn) else "color:#fb8c00")
        sy = st.get("sys") if isinstance(st.get("sys"), dict) else {}
        L["jet"].setText("load %.1f, %s MB free, %.0f C, %s GB disk" % (
            _num(sy.get("load"), 0.0), sy.get("mem_mb"), _num(sy.get("temp_c"), 0.0), sy.get("disk_free_gb")))
        rec = st.get("rec") if isinstance(st.get("rec"), dict) else {}
        if "auto_log" in rec and not self._auto_log_user_set:
            if self.rec_auto.isChecked() != bool(rec["auto_log"]):
                self.rec_auto.blockSignals(True)
                self.rec_auto.setChecked(bool(rec["auto_log"]))
                self.rec_auto.blockSignals(False)
        active_now = bool(rec.get("active"))
        auto_now = bool(rec.get("auto_started"))
        if self._last_rec_active is not None:
            if active_now and not self._last_rec_active and auto_now:
                self.msg("AUTO flight log started: %s (max %d s)" % (rec.get("name", "?"), int(_num(rec.get("max_s"), 600))))
                say("Auto flight log started.")
            elif not active_now and self._last_rec_active and self._last_rec_auto:
                last = rec.get("last") if isinstance(rec.get("last"), dict) else {}
                self.msg("AUTO flight log saved: %s (%.0f s, %s)" % (
                    last.get("name", "?"), _num(last.get("duration_s"), 0.0), last.get("stop", "auto")))
                say("Flight log saved.")
        self._last_rec_active = active_now
        self._last_rec_auto = auto_now if active_now else False
        if active_now:
            tag = "AUTO REC" if auto_now else "RECORDING"
            L["rec"].setText("%s %s  %.0f / %d s, %.2f GB" % (
                tag, rec.get("name", "?"), _num(rec.get("elapsed"), 0.0), int(_num(rec.get("max_s"), 0)),
                _num(rec.get("bytes"), 0.0) / 1e9))
            _css(L["rec"], "color:#e53935")
        else:
            last = rec.get("last") if isinstance(rec.get("last"), dict) else None
            idle_s = "auto-ready (on arm)" if rec.get("auto_log", self.rec_auto.isChecked()) else "off"
            L["rec"].setText(idle_s + ("  (last %s, %.0f s, %s)" % (
                last.get("name", "?"), _num(last.get("duration_s"), 0.0), last.get("stop", "?")) if last else ""))
            _css(L["rec"], "color:#43a047" if rec.get("auto_log", self.rec_auto.isChecked()) else "")
        args = st.get("vio_args") if isinstance(st.get("vio_args"), dict) else {}
        if not st.get("vio_running"):
            L["vio"].setText("not running: Start VIO (flight)")
            _css(L["vio"], "color:#e53935")
        else:
            inited = (st.get("cam") if isinstance(st.get("cam"), dict) else {}).get("initialised")
            m_tag = (", map %s" % args["lidar_map"]) if args.get("lidar_map") else ""
            sup_tag = ", sup" if args.get("supervisor") else ""
            L["vio"].setText("%s%s%s, %s" % (args.get("mode", "bench"), sup_tag, m_tag,
                                             "initialised" if inited else "initialising: keep still"))
            _css(L["vio"], "color:#43a047" if inited and args.get("mode") == "flight" else "color:#fb8c00")
        self.update_buttons()

    def on_vio(self, v):
        if not isinstance(v, dict):
            return
        if not self.map.ekf and v.get("ok"):  # bench mode (no /flight state): OpenVINS path, x/y as north/east
            for p in (v.get("path") if isinstance(v.get("path"), (list, tuple)) else ()):
                if isinstance(p, (list, tuple)) and len(p) >= 3:
                    MapModel._push(self.map.ov, (p[1], p[2]))
            pos_xy = _xy(v.get("pos"))
            if pos_xy is not None:
                self.map.pos = pos_xy
            self.stage.update()

    def _resolve_active_wp_idx(self, ob, mis, wps):
        if ob.get("state") != "ACTIVE_MISSION" or not wps:
            return None
        wp_raw = _num(mis.get("wp_idx"))
        if wp_raw is not None:
            wi = int(wp_raw)
            return wi if 0 <= wi < len(wps) else None
        tidx_f = _num(mis.get("task_idx"))
        if tidx_f is None:
            return None
        tidx = int(tidx_f)
        if tidx < 0:
            return None
        sm = self._staged_mission if isinstance(self._staged_mission, dict) else None
        if sm and isinstance(sm.get("tasks"), list) and (
            (mis.get("id") and sm.get("id") == mis.get("id"))
            or (mis.get("name") and sm.get("name") == mis.get("name"))
        ):
            goto_indices = [i for i, tk in enumerate(sm["tasks"]) if isinstance(tk, dict) and tk.get("type") == "goto"]
            if len(goto_indices) == len(wps):
                if tidx in goto_indices:
                    return goto_indices.index(tidx)
                prev = [wi for wi, gi in enumerate(goto_indices) if gi <= tidx]
                return prev[-1] if prev else 0
        tcnt = int(_num(mis.get("task_count"), len(wps)))
        if tcnt == len(wps):
            return tidx if tidx < len(wps) else None
        if tcnt > len(wps) > 0:
            if tidx >= tcnt:
                return None
            return min(len(wps) - 1, max(0, (tidx * len(wps)) // tcnt))
        return tidx if tidx < len(wps) else len(wps) - 1

    def on_flight(self, fl):
        fl = fl if isinstance(fl, dict) else None
        self.fl = fl
        L = self.lbl
        v = (fl or {}).get("vio_px4")
        running = bool(fl.get("running") if fl else (self.st or {}).get("vio_running"))
        previous = self.position.state if self.position else None
        pos = self.position = position_status(v, (fl or {}).get("cam"))
        announcement = position_announcement(previous, pos.state)
        if running and announcement:
            say(announcement)
        if not fl:
            self._update_fc_hud(None, running)
            L["fc"].setText(pos.detail)
            _css(L["fc"], "color:#e53935" if running else "")
            if running:
                self._refresh_live_table({"running": True})
            self.stage.update()
            return
        v = fl.get("vio_px4") if isinstance(fl.get("vio_px4"), dict) else None
        running = bool(fl.get("running"))
        now_m = time.monotonic()
        # the text rows re-lay out the side panel: 4 Hz is plenty (they ran at 10 Hz and stalled the video)
        labels_due = now_m - self._t_labels >= 0.25 or previous != pos.state
        if labels_due:
            self._t_labels = now_m
            self._update_fc_hud(v, running)

        if pos.state != "stale":
            ok = pos.state in ("tracking", "standby")
            self.last_q_ok = ok
            if labels_due:
                if pos.state == "standby":
                    L["fc"].setText("0.0 Hz (still on ground: OpenVINS ZUPT active, lidar >= 35 cm)")
                else:
                    rate_v = _num(v.get("rate_hz"), 0.0)
                    ps_v = _num(v.get("pos_std"))
                    std_s = ", std %.2f m" % ps_v if ps_v is not None else ""
                    linl = _num(v.get("lidar_inl"))
                    lid_s = (", r%s inl %.2f" % (v["lidar_rank"], linl)) if (v.get("lidar_rank") is not None and linl is not None) else ""
                    lag = "%s ms" % v["lag_ms"] if v.get("lag_ms") is not None else "unknown"
                    why = " " + str(v["why"]) if v.get("why") and v["why"] != v.get("source") else ""
                    L["fc"].setText("%s: %s%s; %.1f Hz, publish lag %s, q %s%s%s%s, session %s" % (
                        pos.label, pos.detail, " hover_hold" if v.get("hover_hold") else "",
                        rate_v, lag, v.get("q"), why, std_s, lid_s, v.get("session")))
                _css(L["fc"], "color:#43a047" if ok else "color:#fb8c00")
            a_xyz = _xyz(v.get("att_deg")) or (0.0, 0.0, 0.0)
            e_xyz = _xyz(v.get("ekf_pos"))
            e_xy = _xy(v.get("ekf_pos"))
            vel_xyz = _xyz(v.get("ekf_vel")) or (0.0, 0.0, 0.0)
            if e_xyz is not None and labels_due:
                L["ekf"].setText("N %+.2f E %+.2f D %+.2f m, %.2f m/s | roll %+.1f pitch %+.1f yaw %.0f deg" % (
                    e_xyz[0], e_xyz[1], e_xyz[2], math.hypot(vel_xyz[0], vel_xyz[1]), a_xyz[0], a_xyz[1], a_xyz[2]))
            self._update_touchdown(v)
            self.map.add(e_xy, v.get("vio_pos"))
            if _xyz(v.get("att_deg")) is not None:
                self.map.yaw_deg = a_xyz[2]
            self._update_home(v)
        else:
            if labels_due:
                L["fc"].setText(pos.detail if running else "flight mode not running")
                _css(L["fc"], "color:#e53935" if running else "")

        o = fl.get("obstacles") if isinstance(fl.get("obstacles"), dict) else None
        sbins = _sanitize_bins(o.get("bins")) if (o and _age(o) < 2) else None
        if o and _age(o) < 2 and sbins is not None:
            self.obs.bins = sbins
            known = [b for b in sbins if b < UNKNOWN]
            near = min(known) if known else None
            k = sbins.index(near) if near is not None else 0
            inc_d = _num(o.get("inc_deg"), 5.0)
            o_rate = _num(o.get("rate_hz"), 0.0)
            self.obs.near = (near, k * inc_d) if near is not None else None
            self.obs.note = "%.1f Hz (lidar %s, depth %s Hz)" % (
                o_rate, o.get("lidar_hz", "on" if o.get("lidar") else "OFF"),
                o.get("depth_hz", "on" if o.get("depth") else "OFF"))
            if labels_due:
                L["obs"].setText("%.1f Hz, lidar %s, depth %s (%s Hz of %s Hz in), nearest %s" % (
                    o_rate, "on" if o.get("lidar") else "OFF", "on" if o.get("depth") else "OFF",
                    o.get("depth_hz", "-"), o.get("depth_in_hz", "-"),
                    "%d cm at %d deg" % (near, int(round(k * inc_d))) if near is not None else "-"))
                _css(L["obs"], "color:#43a047" if o_rate >= 8 else "color:#fb8c00")
            d_img = o.get("depth_img")
            if isinstance(d_img, str) and d_img and d_img != self._last_depth_b64:
                try:
                    dh = int(o["depth_h"])
                    dw = int(o["depth_w"])
                    if dh > 0 and dw > 0:
                        a = np.frombuffer(base64.b64decode(d_img), np.uint8).reshape(dh, dw)
                        col = cv2.applyColorMap(255 - a, cv2.COLORMAP_JET)
                        col[a == 0] = 0
                        col = np.ascontiguousarray(col)
                        self.obs.depth = QtGui.QImage(col.data, col.shape[1], col.shape[0], 3 * col.shape[1],
                                                      QtGui.QImage.Format_BGR888).copy()
                        self.obs.depth_mono = time.monotonic()
                        self._last_depth_b64 = d_img
                except (ValueError, KeyError, TypeError):
                    pass
        else:
            self.obs.bins = None
            self.obs.near = None
            self.obs.note = "no data"
            if labels_due:
                L["obs"].setText("no obstacle state")
                _css(L["obs"], "color:#e53935" if running else "")

        ob = fl.get("offboard") if isinstance(fl.get("offboard"), dict) else None
        for v_key, v_text, v_prio, v_cd in self.voice_monitor.update(ob, v, now_m, o):
            if self.announcer.speak(v_key, v_text, priority=v_prio, cooldown_s=v_cd, now=now_m):
                self.slog.write("voice", {"key": v_key, "text": v_text})
                self.msg("voice: %s" % v_text)
        if ob and _age(ob) < 3.5:
            mis = ob.get("mission") if isinstance(ob.get("mission"), dict) else {}
            wps_raw = mis.get("waypoints_ned") if isinstance(mis.get("waypoints_ned"), (list, tuple)) else []
            self.map.waypoints = [xy for xy in (_xy(p) for p in wps_raw) if xy is not None]
            self.map.active_wp_idx = self._resolve_active_wp_idx(ob, mis, self.map.waypoints)
        else:
            self.map.waypoints = []
            self.map.active_wp_idx = None

        if now_m - self._t_table >= 0.5 or previous != pos.state:  # 2 Hz plus changes of source health
            self._t_table = now_m
            self._refresh_live_table(fl)

        self._auto_clock(fl, now_m)
        now = time.time()
        if now - self.last_log_t >= 1.0:
            self.last_log_t = now
            slim = dict(fl)
            if isinstance(slim.get("obstacles"), dict):
                slim["obstacles"] = {k: v for k, v in slim["obstacles"].items() if k != "depth_img"}
            slim["link"] = {"name": self.link.name, "rtt_ms": round(_num(self.link.rtt, 0.0) * 1000.0, 1)}
            slim["video"] = {
                "belly_fps": round(self.belly.fps(), 1), "belly_stalls": self.belly.gaps(),
                "ir_fps": round(self.ir.fps(), 1), "ir_stalls": self.ir.gaps(),
            }
            if self._radio and self._radio["age"] is not None and self._radio["age"] <= 3:
                slim["radio"] = {k: self._radio[k] for k in ("level", "rssi", "snr", "raw_loss", "recovered", "lost", "tunnel_lost")}
                slim["radio"]["jetson"] = self.st.get("radio") if isinstance(self.st, dict) else None  # temperature, TX power, driver drops
            jclk = _num(fl.get("jetson_clock_s"))
            if jclk is not None:
                slim["jetson_clock_skew_s"] = round(now - jclk, 2)
            slim["warnings"] = [t for t, _lvl in self._warnings()]
            self.slog.write("flight", slim)
        self.stage.update()

    # ---------- home point (where the drone took off) + return line
    def _set_home(self, ned, why, speak=True):
        h_xyz = _xyz(ned)
        if h_xyz is None:
            return
        self.map.home = h_xyz
        self.map.home_locked = True
        self.home_why = why
        self.slog.write("home", {"ned": list(self.map.home), "why": why})
        self.msg("home point: N %+.2f E %+.2f m (%s)" % (h_xyz[0], h_xyz[1], why))
        self.lbl["home"].setText("N %+.2f E %+.2f D %+.2f m, %s" % (self.map.home + (why,)))
        if speak:
            say("Home point recorded.")

    def _update_home(self, v):
        """Home = EKF position when the FC arms (the take-off spot), like a DJI home point. Before that it
        follows the drone on the ground (hollow H). Console started while armed: the EKF origin."""
        e = _xyz(v.get("ekf_pos")) if isinstance(v, dict) else None
        fc = v.get("fc") if (isinstance(v, dict) and isinstance(v.get("fc"), dict)) else {}
        st_fc = fc.get("status") if isinstance(fc.get("status"), dict) else {}
        if e is None or _age(st_fc) > 3.5:
            return
        armed = st_fc.get("arming_state") == 2
        if armed and self._armed_prev is False:
            self._set_home(e, "recorded at arming %s" % time.strftime("%H:%M:%S"))
        elif armed and self._armed_prev is None and self.map.home is None:
            self._set_home((0.0, 0.0, 0.0), "EKF origin (console started while armed)")
        elif not armed and not self.map.home_locked:
            self.map.home = e
            t = "follows the drone until the FC arms (then it is the take-off spot)"
            if self.lbl["home"].text() != t:
                self.lbl["home"].setText(t)
        self._armed_prev = armed

    def _update_touchdown(self, v):
        """Freeze the drone's map position (and so D, the distance to home) at touchdown, until it is airborne
        again. log145 (2026-12-12): after touchdown the EKF slid 1.38 m while the drone sat still (belly video
        0.01 m), and the console read 1.78 m from home where 0.74 m was true. Touchdown = after being airborne
        since arming, Land mode with the rangefinder under 0.30 m, or the FC's ground contact / landed. Airborne
        again = rangefinder over 0.50 m while armed."""
        fc = v.get("fc") if (isinstance(v, dict) and isinstance(v.get("fc"), dict)) else {}
        st_fc = fc.get("status") if isinstance(fc.get("status"), dict) else {}
        lnd = fc.get("land") if isinstance(fc.get("land"), dict) else {}
        rng = fc.get("rng") if isinstance(fc.get("rng"), dict) else {}
        if _age(st_fc) > 3.5:
            return
        armed = st_fc.get("arming_state") == 2
        h = _num(rng.get("dist_bottom")) if (rng.get("dist_bottom_valid") and _age(rng) < 1.0) else None
        if armed and h is not None and h > 0.5:
            self._airborne = True
            if self.map.frozen:
                self.map.frozen = False
                self.msg("airborne again: map position live")
        if self.map.frozen or not self._airborne:
            return
        down = ((st_fc.get("nav_state") == 18 and h is not None and h < 0.30)
                or lnd.get("ground_contact") or lnd.get("landed") or not armed)
        pos_xy = _xy(self.map.pos)
        if down and pos_xy is not None:
            self.map.frozen = True
            self._airborne = False
            hm_xy = _xy(self.map.home)
            dist = math.hypot(pos_xy[0] - hm_xy[0], pos_xy[1] - hm_xy[1]) if hm_xy is not None else float("nan")
            self.slog.write("touchdown", {"ned": [pos_xy[0], pos_xy[1]], "home_dist": dist})
            self.msg("touchdown at N %+.2f E %+.2f, %.2f m from home (EKF); map position frozen" % (pos_xy[0], pos_xy[1], dist))

    def do_set_home(self):
        v = (self.fl or {}).get("vio_px4") if isinstance(self.fl, dict) else {}
        v = v if isinstance(v, dict) else {}
        pos_xyz = _xyz(v.get("ekf_pos"))
        if pos_xyz is None or _age(v) > 2:
            self.msg("set home: no EKF position (VIO / DDS not running)")
            return
        why = "set by hand %s" % time.strftime("%H:%M:%S")
        ob = (self.fl or {}).get("offboard") if isinstance(self.fl, dict) else None
        if not (isinstance(ob, dict) and _age(ob) < 3.5):
            self._set_home(pos_xyz, why)
            return
        att = _xyz(v.get("att_deg")) or (0.0, 0.0, 0.0)
        payload = {"n": pos_xyz[0], "e": pos_xyz[1], "d": pos_xyz[2], "yaw": math.radians(att[2])}

        def _done_home(ok, msg):
            # The drone refuses while a mission or RTH runs: the point on the map must not move then either
            if ok:
                self._set_home(pos_xyz, why)
            else:
                self.msg("set home refused: %s" % msg)

        def post():                 # not run_bg(): that greys out every button, RTH and cancel too, until the answer is there
            try:
                r = self._post_jetson("/home/set", payload, timeout=2.0)
                ok, msg = bool(r.get("ok")), r.get("msg") or r.get("state") or str(r)
            except Exception as e:  # noqa: BLE001
                ok, msg = False, "%s: %s" % (type(e).__name__, e)
            self.done_sig.emit(("set home", ok, msg, _done_home))
        threading.Thread(target=post, daemon=True).start()

    # ---------- painting (called by Stage.paintEvent)
    def _fresh(self):
        """(vio_px4 state, fc dict, vehicle_status) when fresh, else ({}, {}, {})."""
        v = (self.fl or {}).get("vio_px4") if isinstance(self.fl, dict) else None
        if not isinstance(v, dict) or status_age(v) > 3.5:
            return {}, {}, {}
        fc = v.get("fc") if isinstance(v.get("fc"), dict) else {}
        stf = fc.get("status") if isinstance(fc.get("status"), dict) else {}
        return v, fc, (stf if _age(stf) <= 3.5 else {})

    def _battery(self, fc, armed=False):
        """(text, level) for the battery, or None when there is no FC battery state.
        Always displays V/cell so an uncalibrated BAT1_A_PER_V (log13: remaining=50% at 3.54 V/cell)
        cannot mask real voltage sag."""
        bat = fc.get("battery") if isinstance(fc, dict) else None
        if not isinstance(bat, dict) or _age(bat) > 5.0:
            return None
        vv = _num(bat.get("voltage_v"))
        if not bat.get("connected") or vv is None or vv < 1.0:
            return "NO BATT", "fail"
        cells = max(1, int(_num(bat.get("cell_count"), 4)))
        per = vv / cells
        # Under hover load (0.6 V sag in Dec 14-15 logs), warn at 3.70 V/cell, fail at 3.60 V/cell armed (3.70 disarmed)
        fail_thr = 3.60 if armed else 3.70
        warn_thr = 3.70 if armed else 3.85
        lvl = "ok" if per >= warn_thr else ("warn" if per >= fail_thr else "fail")
        if per > 4.3:       # wrong cell count: an empty 4S read as 3S looks full
            lvl = "fail"
        return "%.1fV (%.2f/c)" % (vv, per), lvl

    def _esc_hud(self, fc):
        """(topbar_text, level, warn_banner_or_None) for ESC thermal telemetry.
        If AM32 EDT ADC/VREF drift is detected (edt_suspect), returns info/suspect with NO false alarm."""
        esc = (fc or {}).get("esc") if isinstance(fc, dict) else None
        if not isinstance(esc, dict) or _age(esc) > 5.0:
            return None
        mc = _num(esc.get("max_c"))
        if mc is None:
            return None
        if esc.get("edt_suspect"):
            return "ESC %.0fC?" % mc, "info", None
        if mc >= 100.0:
            if self._esc_warn_spoken != "crit":
                self._esc_warn_spoken = "crit"
                say("E S C temperature critical.")
            return "ESC %.0fC" % mc, "fail", ("ESC HOT %.0f C" % mc, "fail")
        if mc >= 90.0:
            if self._esc_warn_spoken is None:
                self._esc_warn_spoken = "warn"
                say("E S C temperature high.")
            return "ESC %.0fC" % mc, "warn", ("ESC %.0f C" % mc, "warn")
        if mc < 82.0:
            self._esc_warn_spoken = None
        return "ESC %.0fC" % mc, "ok", None

    def _warnings(self):
        if self.st is None:
            return [("JETSON NOT REACHABLE", "fail")]
        w = []
        fl = self.fl if isinstance(self.fl, dict) else {}
        running = bool(fl.get("running") or self.st.get("vio_running"))
        v, fc, stf = self._fresh()
        armed = stf.get("arming_state") == 2
        if running and v and not stf:
            w.append(("NO FC TELEMETRY", "fail"))
        if stf:
            b = self._battery(fc, armed=armed)
            if b and b[0] == "NO BATT":
                w.append(("NO BATTERY", "fail" if armed else "warn"))
            elif b and b[1] == "fail":
                w.append(("BATTERY LOW", "fail"))
            eh = self._esc_hud(fc)
            if eh and eh[2] is not None:
                w.append(eh[2])
            rc = fc.get("rc") if isinstance(fc.get("rc"), dict) else None
            if not rc or _age(rc) > 1.5 or not rc.get("valid"):
                w.append(("RC LOST", "fail"))
        if not running:
            w.append(("VIO OFF", "fail" if armed else "warn"))
        elif self.position and self.position.state == "holdover":
            w.append(("HOLDOVER: EKF ONLY", "warn"))
        elif self.position and self.position.state in ("lost", "unknown", "stale"):
            w.append((self.position.label, "fail" if armed else "warn"))
        o = fl.get("obstacles") if isinstance(fl.get("obstacles"), dict) else None
        if running and not (o and _age(o) < 2):
            w.append(("NO OBSTACLE DATA", "warn"))
        if not self.belly.active(2.0):
            w.append(("BELLY VIDEO LOST", "warn"))
        jclk = _num(fl.get("jetson_clock_s"))
        if jclk is not None and abs(time.time() - jclk) > 5.0:
            w.append(("JETSON CLOCK OFF", "warn"))
        sy = self.st.get("sys") if isinstance(self.st.get("sys"), dict) else {}
        t = _num(sy.get("temp_c"), 0.0)
        if t >= 75:
            w.append(("JETSON %.0f C" % t, "fail" if t >= 85 else "warn"))
        return w

    def paint_view(self, name, g, r, big):
        if name == "belly":
            paint_video(g, r, self.belly, big)
        elif name == "ir":
            paint_video(g, r, self.ir, big)
        elif name == "map":
            self.map.paint(g, r, big)
        else:
            self.obs.paint(g, r, big)

    def _video_note(self, src):
        if not src.active(2.5):
            return "HTTP jpg" if src.http_img is not None and time.monotonic() - src.http_mono < 4 else "no video"
        return "%.1f fps, %d stalls / 10 s" % (src.fps(), src.gaps())

    def paint_main_overlay(self, g, r, name):
        note = {"belly": lambda: self._video_note(self.belly), "ir": lambda: self._video_note(self.ir),
                "map": lambda: "north up", "radar": lambda: self.obs.note}[name]()
        note_r = _chip(g, r.left() + 10, r.top() + 10, "%s   %s" % (Stage.TITLE[name], note), QtGui.QColor(0, 0, 0, 150),
              "#ffffff", 13, False)
        warns = self._warnings()
        if warns:
            fm = _font(g, 15, True)
            rows, room = [[]], r.width() - 2 * (note_r.right() - r.left() + 10)  # beside the title; what does not fit goes into rows below it
            y = r.top() + 10
            if sum(fm.horizontalAdvance(t) + 26 for t, _l in warns) > room:
                y, room = note_r.bottom() + 8, r.width() - 20
            used = 0.0
            for t, lvl in warns:
                w = fm.horizontalAdvance(t) + 26
                if rows[-1] and used + w > room:
                    rows.append([])
                    used = 0.0
                rows[-1].append((t, lvl, w))
                used += w
            for row in rows:
                x = r.center().x() - sum(w for _t, _l, w in row) / 2.0
                for t, lvl, _w in row:
                    rr = _chip(g, x, y, t, LVL_HUD[lvl], "#ffffff" if lvl != "warn" else "#1a1200", 15, True)
                    x = rr.right() + 10
                y = rr.bottom() + 6

    def paint_topbar(self, g, r, stage):
        grad = QtGui.QLinearGradient(0, r.top(), 0, r.bottom())
        grad.setColorAt(0, QtGui.QColor("#1a1d22"))
        grad.setColorAt(1, QtGui.QColor("#0d0f12"))
        g.fillRect(r, grad)
        v, fc, stf = self._fresh()
        y = r.top() + 8
        h = r.height() - 16
        x = r.left() + 10
        if stf:
            armed = stf.get("arming_state") == 2
            land = fc.get("land") if isinstance(fc.get("land"), dict) else {}
            in_air = armed and _age(land) < 3 and not land.get("landed")
            rr = _chip(g, x, y, "IN FLIGHT" if in_air else ("ARMED" if armed else "DISARMED"),
                       C_RED if armed else "#1f7a3a", px=15, h=h)
            x = rr.right() + 8
            nav = stf.get("nav_state")
            rr = _chip(g, x, y, pf.NAV_STATES.get(nav, "mode %s" % nav), C_BLUE if nav == 2 else "#b35c00", px=15, h=h)
            x = rr.right() + 8
        else:
            rr = _chip(g, x, y, "NO FC", "#444b55", px=15, h=h)
            x = rr.right() + 8
        nf = sum(c["level"] == "fail" for c in self.checks)
        nw = sum(c["level"] == "warn" for c in self.checks)
        if not self.checks:
            vt, vc = "CHECKS NOT RUN", "#444b55"
        elif nf:
            vt, vc = "NOT READY  %d fail  %d warn" % (nf, nw), C_RED
        else:
            vt, vc = ("READY  %d warn" % nw) if nw else "READY", "#b35c00" if nw else "#1f7a3a"
        rr = _chip(g, x + 6, y, vt, vc, px=14, h=h)
        stage.top_hits.append((rr, self.show_checks_tab))
        x = rr.right() + 8
        ob = (self.fl or {}).get("offboard") if isinstance(self.fl, dict) else None
        if isinstance(ob, dict) and _age(ob) < 3.5:
            ost = str(ob.get("state") or "IDLE")
            if ost in ("ENTERING", "ACTIVE_MISSION", "ACTIVE_RTH", "HOLDING", "LANDING", "FAULT"):
                dry_t = " DRY" if ob.get("dry_run") else ""
                if ost == "ACTIVE_RTH":
                    rth_d = ob.get("rth") if isinstance(ob.get("rth"), dict) else {}
                    ot = "RTH: %s%s" % (rth_d.get("phase") or "active", dry_t)
                elif ost == "ACTIVE_MISSION":
                    mis = ob.get("mission") if isinstance(ob.get("mission"), dict) else {}
                    tc = int(_num(mis.get("task_count"), 0))
                    ti = int(_num(mis.get("task_idx"), 0))
                    ot = ("MIS %d/%d%s" % (max(1, min(ti + 1, tc)), tc, dry_t)) if tc > 0 else ("MIS%s" % dry_t)
                else:
                    ot = "%s%s" % (ost, dry_t)
                oc = C_RED if ost == "FAULT" else (C_ORANGE if ost == "HOLDING" else C_BLUE)
                rr = _chip(g, x, y, ot, oc, px=14, h=h)
                x = rr.right() + 8

        if v:
            am = v.get("auto_map") if isinstance(v.get("auto_map"), dict) else None
            if am and am.get("status") not in (None, "disabled"):
                am_st = str(am.get("status"))
                am_name = str(am.get("active_map") or "")
                upd = int(_num(am.get("updates"), 0))
                if am_st in ("matched", "ready"):
                    short = (am_name[:-4] if am_name.endswith(".npz") else (am_name or am_st))
                    if len(short) > 16:
                        short = short[:15] + ".."
                    mt = "MAP %s%s" % (short, (" +%d" % upd) if upd else "")
                    mc = "#1f7a3a"
                    if map_note(am)[0]:
                        mt, mc = mt + (" ?" if am.get("lock") == "checking" else " SMALL"), "#b35c00"
                elif am_st == "updating":
                    mt, mc = "MAP UPDATING", C_BLUE
                else:
                    mt, mc = ("NO MAP: OTHER TAKE-OFF SPOT?" if am.get("away") else "MAP %s" % am_st.upper()), "#b35c00"
                rr = _chip(g, x, y, mt, mc, px=13, h=h)
                x = rr.right() + 8

        # right side, right to left
        items = []
        armed = bool(stf and stf.get("arming_state") == 2)
        b = self._battery(fc, armed=armed) if fc else None
        items.append(("BATT " + b[0], b[1]) if b else ("BATT -", "dim"))
        eh = self._esc_hud(fc) if fc else None
        if eh:
            items.append((eh[0], eh[1]))
        if self.st is None:
            items.append(("LINK down", "fail"))
        else:
            good = self.link.name in ("radio", "wifi_ap", "cable")
            items.append(("%s %.0f ms" % (self.link.name, _num(self.link.rtt, 0.0) * 1000), "ok" if good else "warn"))
        bf, irf = self.belly.fps(), self.ir.fps()
        items.append(("VIDEO %.0f / %.0f fps" % (bf, irf), "ok" if bf > 20 and irf > 10 else ("warn" if bf or irf else "fail")))
        if v:
            pos = self.position or position_status(v)
            items.append(("%s q%s %.0f Hz" % (pos.label, v.get("q"), _num(v.get("rate_hz"), 0.0)),
                          "ok" if pos.state == "tracking" else ("dim" if pos.state == "standby" else "warn")))
            rc = fc.get("rc") if isinstance(fc.get("rc"), dict) else None
            if stf:
                items.append(("RC", "ok") if rc and _age(rc) <= 1.5 and rc.get("valid") else ("RC LOST", "fail"))
        rec = self.rec()
        if isinstance(rec, dict) and rec.get("active"):
            items.append(("REC %.0f s" % _num(rec.get("elapsed"), 0.0), "fail"))
        sy = (self.st.get("sys") if isinstance(self.st, dict) and isinstance(self.st.get("sys"), dict) else {})
        if sy:
            tc_j = _num(sy.get("temp_c"), 0.0)
            items.append(("JETSON %.0f C" % tc_j, "ok" if tc_j < 75 else "warn"))
        xr = r.right() - 10
        for t, lvl in items:
            col = LVL_HUD[lvl]
            fm = _font(g, 14, True)
            w = fm.horizontalAdvance(t)
            if xr - w - 22 < x + 12:
                break
            g.setPen(QtCore.Qt.NoPen)
            g.setBrush(QtGui.QColor(col))
            g.drawEllipse(QtCore.QPointF(xr - w - 12, r.center().y()), 4, 4)
            _text(g, xr, r.center().y() + 5, t, "#ffffff" if lvl in ("ok", "dim") else col, 14, True, "r", False)
            xr -= w + 30

    def paint_compass(self, g, r):
        """Heading-up attitude ball: horizon (roll / pitch), compass ring, obstacles closer than 4 m as arcs
        (forward up), home direction H, nose up."""
        v, fc, stf = self._fresh()
        roll, pitch, yaw = (_xyz(v.get("att_deg")) if v else None) or (0.0, 0.0, 0.0)
        c = r.center()
        R = r.width() / 2.0 - 2
        Ri = R - 18
        g.save()
        g.setPen(QtCore.Qt.NoPen)
        g.setBrush(QtGui.QColor("#11161c"))
        g.drawEllipse(c, R, R)
        clip = QtGui.QPainterPath()
        clip.addEllipse(c, Ri, Ri)
        g.setClipPath(clip)
        g.translate(c)
        g.rotate(-roll)
        off = max(-Ri, min(Ri, pitch * Ri / 45.0))
        g.fillRect(QtCore.QRectF(-2 * R, -2 * R + off, 4 * R, 2 * R), QtGui.QColor(30, 90, 160, 90))
        g.fillRect(QtCore.QRectF(-2 * R, off, 4 * R, 2 * R), QtGui.QColor(120, 80, 40, 90))
        g.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 120), 1))
        g.drawLine(QtCore.QPointF(-2 * R, off), QtCore.QPointF(2 * R, off))
        g.restore()
        g.save()
        g.translate(c)
        bins = self.obs.bins
        if bins:
            inc = 360.0 / len(bins)
            for i, d_raw in enumerate(bins):
                d = _num(d_raw)
                if d is None or d < 0 or d >= UNKNOWN or d >= 400:
                    continue
                rr = Ri * (0.28 + 0.72 * d / 400.0)
                warn_cm = max(150.0, (self.obs.cp + 0.6) * 100.0)
                col = C_RED if d < (self.obs.cp + 0.2) * 100 else (C_ORANGE if d < warn_cm else C_HOME)
                g.setPen(QtGui.QPen(QtGui.QColor(col), 4, QtCore.Qt.SolidLine, QtCore.Qt.FlatCap))
                g.drawArc(QtCore.QRectF(-rr, -rr, 2 * rr, 2 * rr), int((90 - i * inc - inc / 2) * 16), int(inc * 16))
        # compass ring: ticks rotate with heading
        _font(g, 11, True)
        for deg in range(0, 360, 10):
            a = math.radians(deg - yaw)
            sx, sy = math.sin(a), -math.cos(a)
            major = deg % 30 == 0
            g.setPen(QtGui.QPen(QtGui.QColor("#8b95a1" if major else "#4a535e"), 1.5 if major else 1))
            g.drawLine(QtCore.QPointF(sx * (R - (9 if major else 5)), sy * (R - (9 if major else 5))),
                       QtCore.QPointF(sx * R, sy * R))
            if deg % 90 == 0:
                lab_s = "NESW"[deg // 90]
                p = QtCore.QPointF(sx * (R - 16), sy * (R - 16))
                g.setPen(QtGui.QColor(C_RED if deg == 0 else "#e8eaed"))
                g.drawText(QtCore.QRectF(p.x() - 8, p.y() - 8, 16, 16), QtCore.Qt.AlignCenter, lab_s)
        # home direction
        hm, pos = _xy(self.map.home), _xy(self.map.pos)
        if hm is not None and pos is not None:
            dn, de = hm[0] - pos[0], hm[1] - pos[1]
            dist = math.hypot(dn, de)
            if dist > 0.2:
                a = math.atan2(de, dn) - math.radians(yaw)
                p = QtCore.QPointF(math.sin(a) * (Ri - 4), -math.cos(a) * (Ri - 4))
                g.setPen(QtGui.QPen(QtGui.QColor(C_HOME), 1.5, QtCore.Qt.DashLine))
                g.drawLine(QtCore.QPointF(0, 0), p)
                g.setPen(QtCore.Qt.NoPen)
                g.setBrush(QtGui.QColor(C_HOME) if self.map.home_locked else QtGui.QColor("#000000"))
                g.drawEllipse(p, 9, 9)
                g.setPen(QtGui.QColor("#000000" if self.map.home_locked else C_HOME))
                _font(g, 11, True)
                g.drawText(QtCore.QRectF(p.x() - 9, p.y() - 9, 18, 18), QtCore.Qt.AlignCenter, "H")
        # aircraft symbol, nose up
        g.setPen(QtGui.QPen(QtGui.QColor("#000000"), 1))
        g.setBrush(QtGui.QColor("#ffffff"))
        g.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(0, -12), QtCore.QPointF(-8, 8), QtCore.QPointF(0, 4),
                                       QtCore.QPointF(8, 8)]))
        g.restore()
        g.setPen(QtGui.QPen(QtGui.QColor("#3a424d"), 1.5))
        g.setBrush(QtCore.Qt.NoBrush)
        g.drawEllipse(c, R, R)
        _chip(g, c.x(), r.top() - 2, "%03.0f°" % (yaw % 360), QtGui.QColor(0, 0, 0, 200), "#ffffff", 12, True, "c")

    def paint_telemetry(self, g, r):
        v, fc, stf = self._fresh()
        e = _xyz(v.get("ekf_pos")) if v else None
        vel = (_xyz(v.get("ekf_vel")) if v else None) or (0.0, 0.0, 0.0)
        hm = _xyz(self.map.home)

        def f(x, fmt, unit):
            xv = _num(x)
            return ("-", "") if xv is None else (fmt % (round(xv, 2) + 0.0), unit)  # + 0.0: no "-0.00"
        dist = math.hypot(e[0] - hm[0], e[1] - hm[1]) if (e is not None and hm is not None) else None
        hgt = -(e[2] - (hm[2] if hm is not None else 0.0)) if e is not None else None
        rng = fc.get("rng") if isinstance(fc.get("rng"), dict) else {}
        agl = _num(rng.get("dist_bottom")) if _age(rng) < 3 else None
        near = self.obs.near
        cells = [
            ("D  (to home)", f(dist, "%.1f", "m"), C_HOME if hm else "#ffffff"),
            ("H  (over home)", f(hgt, "%.2f", "m"), "#ffffff"),
            ("H.S", f(math.hypot(vel[0], vel[1]) if e is not None else None, "%.2f", "m/s"), "#ffffff"),
            ("V.S", f(-vel[2] if e is not None else None, "%+.2f", "m/s"), "#ffffff"),
            ("AGL  PB04", f(agl * 100 if agl is not None else None, "%.0f", "cm"),
             "#ffffff" if rng.get("dist_bottom_valid", True) else C_ORANGE),
            ("NEAREST", ("%d" % near[0], "cm @%d°" % int(round(near[1]))) if near else ("-", ""),
             (C_RED if near[0] < (self.obs.cp + 0.2) * 100 else (C_ORANGE if near[0] < max(150.0, (self.obs.cp + 0.6) * 100.0) else "#ffffff")) if near else "#ffffff"),
        ]
        cols, rows = 2, 3
        cw, rh = r.width() / cols, (r.height() - 22) / rows
        vpx = max(18, min(30, rh * 0.5))
        for i, (label, (val, unit), col) in enumerate(cells):
            x = r.left() + (i % cols) * cw
            y = r.top() + (i // cols) * rh
            _text(g, x, y + 13, label, C_DIM, 11, True, shadow=False)
            w = _text(g, x, y + 13 + vpx, val, col, vpx, True, shadow=False)
            _text(g, x + w + 4, y + 13 + vpx, unit, C_DIM, 12, False, shadow=False)
        ekf = fc.get("ekf") if isinstance(fc.get("ekf"), dict) else {}
        vel_src = v.get("vel_src") if v else None
        ev_vel_lbl = "VIO vel" if vel_src == "vio" else ("zero vel" if vel_src == "zero" else "belly vel")
        fus = [n for n, k in (("flow", "cs_opt_flow"), ("EV pos", "cs_ev_pos"), ("EV yaw", "cs_ev_yaw"),
                              (ev_vel_lbl, "cs_ev_vel"), ("rng hgt", "cs_rng_hgt")) if ekf.get(k)]
        _text(g, r.left(), r.bottom() - 4, "EKF fuses: " + (", ".join(fus) if fus else "-"), C_DIM, 12, shadow=False)

    def on_ir(self, img):
        if self.irpoller.udp_recent(2.5) or img.isNull():
            return
        self.ir.http_img = img
        self.ir.http_mono = time.monotonic()
        self.stage.update_view("ir")

    def _on_video(self):
        self.belly.take()
        self.stage.update_view("belly")

    def _on_ir_video(self):
        self.ir.take()
        self.irpoller.mark_udp()
        self.stage.update_view("ir")

    _radio_t, _radio = -1e9, None

    def tick(self):
        flying = self._fresh()[2].get("arming_state") == 2
        if flying != self._flying:
            self._flying = flying
            if flying and self.view.big.isChecked():
                self.view.big.setChecked(False)  # the buttons and the picture back
            self.vsplit.arrange()
        belly_on = self.belly.active(2.0)
        ir_on = self.ir.active(2.5)
        ir_http = not ir_on and self.ir.http_img is not None and (time.monotonic() - self.ir.http_mono) < 4.0
        now = time.monotonic()
        if now - self._radio_t >= 1.0:      # the receiver writes one line per second
            self._radio_t, self._radio = now, link_quality()
        q = self._radio
        radio_on = q["age"] is not None and q["age"] <= 3
        belly_s = "belly %s" % self._video_note(self.belly) if belly_on else "belly waiting (:5600)"
        ir_s = "IR %s" % self._video_note(self.ir) if ir_on else ("IR HTTP jpg" if ir_http else "IR waiting (:5601)")
        if radio_on:
            txt = "%s, %s | %s%s" % (belly_s, ir_s, q["text"], (". " + q["advice"]) if q["advice"] else "")
        elif belly_on or ir_on or self.link.name != "none":
            via = self.link.name if self.link.name != "none" else "UDP"
            txt = "%s, %s via %s" % (belly_s, ir_s, via)
        else:
            txt = "no link / video (:5600/:5601) — 5 GHz Hotspot or Start radio link"
        self.lbl["video"].setText(txt)
        poor = radio_on and q["level"] in ("weak", "bad")
        _css(self.lbl["video"], "color:#43a047" if belly_on and ir_on and not poor else (
            "color:#fb8c00" if (belly_on or ir_on or self.link.name != "none") else ""))
        self.update_buttons()
        self.stage.update()

    def closeEvent(self, e):
        if self.rec().get("active") and not self.confirm(
                "Flight log", "A flight log is recording on the Jetson. Close anyway? (it stops at its max time)"):
            e.ignore()
            return
        self.slog.write("close", {})
        e.accept()
        if self.exit_on_close:  # only main() sets it: from a test this ended pytest with exit code 0 mid-run
            os._exit(0)


def dark_theme(app):
    """Dark Fusion palette: the video and HUD read better on black, and the colours match the stage."""
    app.setStyle("Fusion")
    P = QtGui.QPalette
    p = P()
    for role, col in ((P.Window, "#15181d"), (P.WindowText, "#e8eaed"), (P.Base, "#0f1216"),
                      (P.AlternateBase, "#1b1f26"), (P.Text, "#e8eaed"), (P.Button, "#252a32"),
                      (P.ButtonText, "#e8eaed"), (P.Highlight, "#0a84ff"), (P.HighlightedText, "#ffffff"),
                      (P.ToolTipBase, "#252a32"), (P.ToolTipText, "#e8eaed"), (P.Link, "#4fc3f7")):
        p.setColor(role, QtGui.QColor(col))
    for role in (P.ButtonText, P.Text, P.WindowText):
        p.setColor(P.Disabled, role, QtGui.QColor("#5f6670"))
    app.setPalette(p)
    app.setStyleSheet("QGroupBox{border:1px solid #2c323b;border-radius:5px;margin-top:8px;padding-top:6px}"
                      "QGroupBox::title{subcontrol-origin:margin;left:8px;color:#9aa4b2}")


def main():
    app = QtWidgets.QApplication(sys.argv)
    dark_theme(app)
    w = Main()
    w.exit_on_close = True
    w.resize(1900, 1120)
    w.showMaximized()
    os._exit(app.exec_())


if __name__ == "__main__":
    main()
