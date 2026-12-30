#!/usr/bin/env python3
"""Pre-flight checks for the Kakute H7 drone (PX4 v1.18 + Jetson VIO over uXRCE-DDS; v1.17 also handled), with fixes.
Engine of real/laptop/flight_console.py; also a terminal tool:

  python3 real/laptop/preflight.py                 all checks, one line each (exit 1 if any FAIL)
  python3 real/laptop/preflight.py --no-fc         skip the FC checks
FC checks: over the Kakute's USB-C when it is on this laptop (bench: everything, incl. parameters, motor test,
log download); otherwise (field, drone on the ground) over the Jetson's uXRCE-DDS link while VIO runs:
arming, mode, pre-arm, failsafe flags, battery, level, rangefinder, EKF2, RC; parameter lines then repeat the
last USB check (last_fc_usb.json), since DDS cannot read parameters.
  python3 real/laptop/preflight.py --fix NAME      run one fix (names in the FIX column / FIXES below)
  python3 real/laptop/preflight.py motortest       props OFF: spin each motor, check it draws current
  python3 real/laptop/preflight.py fclog [--id N]  download the newest (or log N) FC log over MAVLink

Levels: OK, WARN (fly only if you know why), FAIL (do not fly), INFO. Nothing here arms the FC or
changes a parameter by itself: FC fixes run only on --fix / the console's Fix button, after a dump.

Why each FC check exists (numbers from the logs that taught it):
  EKF2_EV_CTRL     log67_flight.ulg (2026-12-02 night crash): with 13 (EV pos + vel + yaw) a VIO quality
                   flicker back over EKF2_EV_QMIN during a full-stick yaw turn reset the EKF velocity by
                   0.24 m/s at 1435.61 s -> 4 deg roll setpoint step -> motor 1 +0.27 / -0.20 within 20 ms,
                   the largest motor step of the flight (the 2nd and 3rd largest were also EV velocity
                   resets). Motor 1 then stopped (0.67 A total at full command: a BLHeli_S desync, not a
                   lost prop). 9 (pos + yaw, no EV velocity) removes that reset; SITL: turn vxy resets 2 -> 0.
                   2026-12-12: 13 again, but the velocity is now the belly camera's (belly_vel.py), never VIO's:
                   gated at 2.5 sigma inside PX4's 3 sigma (no reject-then-reset) and withheld for 0.3 s whenever
                   EV yaw restarts (no yaw_alignment_changed reset). Off: echo 0 > ~/drone_ws/data/.belly_vel.
  SENS_FLOW_ROT 0  PB04 in BAMU mode; 4 (right for its MAVLink mode) doubled rotation (2026-12-02).
  EKF2_BARO_CTRL 1 rangefinder-only height + EV velocity never lands in SITL (docs/vio-px4.md).
  UXRCE_DDS_*      the Jetson link (TEL1 921600, PTCFG 1 for the localhost-only ROS nodes).
  CBRK_USB_CHK     a MAVLink session on the FC's USB (this tool) blocks arming until reboot otherwise.
  motor test       after log67's motor-1 loss: a dead ESC channel or motor draws no current; run it
                   (props off) before the first flight of the day. Results go to data_bench/flight_sessions.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import shlex
import socket
import struct
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SESS_DIR = os.path.join(REPO, "data_bench", "flight_sessions")
FC_USB = "/dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00"
import jetson_link  # noqa: E402  radio / cable / Wi-Fi: which links exist here, the Jetson's Wi-Fi address
from wfb_stats import link_quality  # noqa: E402
CTL_PORT = 8093
PROFILE = os.path.join(REPO, "real", "params", "kakuteh7_px4_smooth_move.params")  # prepared log67 fixes
# key Jetson-side files: laptop path -> path under ~/drone_ws (what real/jetson/sync.sh copies)
SYNCED = [("real/jetson/%s" % f, "scripts/%s" % f) for f in (
    "px4_cdr.py", "vio_px4.py", "pos_supervisor.py", "obstacle_px4.py", "vio_mavlink.py", "depth_obstacle.py",
    "vio_view.py", "vio_watchdog.py", "rs_ir_pub.py", "ydlidar_s2.py", "lidar_loc.py", "bench_ctl.py", "ir_tap.py",
    "belly_flow.py", "belly_vel.py", "belly_calib.json", "imu_health.py", "vio_autostart.py",
    "xy_fusion.py", "vio_cpu.py", "vio_depth_check.py", "flight_physics.py", "fc_mavlink_imu.py", "visual_reloc.py",
    "landing_vision.py", "pad_check.py", "ir_ram_rec.py", "gpu/__init__.py", "gpu/accel.py", "gpu/vpi_backend.py",
    "rth.py", "pad.py", "offboard_exec.py", "mission_nav.py", "offboard_node.py",
    "belly_cam.sh", "wfb_drone.sh", "wifi_mode.sh", "wifi_cap.sh", "wifi_watchdog.sh")] + [
    ("scripts/px4_imu_to_ros.py", "scripts/px4_imu_to_ros.py"), ("real/loopclose/scan_loc.py", "scripts/scan_loc.py"),
    ("real/loopclose/gauss_odom.py", "scripts/gauss_odom.py"),
    ("real/jetson/nav_primitives.py", "scripts/nav_primitives.py"),
    ("real/jetson/home_anchor.py", "scripts/home_anchor.py"),
    ("real/jetson/trail_anchor.py", "scripts/trail_anchor.py"),
    ("real/jetson/gps_place.py", "scripts/gps_place.py"),
    ("real/jetson/people_track.py", "scripts/people_track.py"),
    ("real/jetson/vio_bench.sh", "vio_bench.sh"),
    ("real/openvins_bench/estimator_config.yaml", "openvins_bench/estimator_config.yaml"),
    ("real/openvins_bench/imu_kakute_20261204.yaml", "openvins_bench/imu_kakute_20261204.yaml"),
    ("real/openvins_bench/imucam_kalibr_drone_20261202.yaml", "openvins_bench/imucam_kalibr_drone_20261202.yaml")]
# Who runs the synced files on the Jetson: a file synced after its process started is not in use yet. (name, regular expression on the
# command line, files under ~/drone_ws, what to restart, the Fix that does it). Everything not named here runs in the VIO container; the files in BY_HAND are
# started by a person or at boot only.
BY_HAND = {"scripts/" + f for f in ("vio_autostart.py", "vio_cpu.py", "vio_depth_check.py", "pad_check.py", "wifi_mode.sh", "wifi_cap.sh",
                                    "wifi_watchdog.sh")}
HOST_RUNS = [
    ("belly tracker", r"^\S*python3 \S*belly_flow\.py", ["scripts/belly_flow.py", "scripts/pad.py", "scripts/belly_calib.json",
                                                       "scripts/gpu/__init__.py", "scripts/gpu/accel.py", "scripts/gpu/vpi_backend.py"],
     "Fix, or: sudo systemctl restart belly-cam", "sync"),
    ("belly camera", r"^\S*bash \S*belly_cam\.sh", ["scripts/belly_cam.sh"], "sudo systemctl restart belly-cam", None),
    ("radio link", r"^\S*bash \S*wfb_drone\.sh", ["scripts/wfb_drone.sh"], "sudo systemctl restart wfb-link", None),
    ("bench_ctl", r"^\S*python3 (-u )?\S*bench_ctl\.py", ["scripts/bench_ctl.py"], "Fix, or: sudo systemctl restart bench-ctl", "sync")]
_HOST_ONLY = {f for _n, _r, fs, _w, _f in HOST_RUNS for f in fs if not f.startswith("scripts/gpu/")}
RUNS = [("VIO", r"^\S*docker run .*--name drone-ros-vio", [r for _l, r in SYNCED if r not in _HOST_ONLY and r not in BY_HAND], "Start VIO again", "start_vio")] + HOST_RUNS
# name: (expected, level if different, why)
CRITICAL = {
    "SENS_FLOW_ROT": (0, "fail", "PB04 in BAMU mode: 4 doubles rotation into fake velocity"),
    "EKF2_BARO_CTRL": (1, "fail", "rangefinder-only height with EV never lands (SITL)"),
    "EKF2_EV_QMIN": (50, "warn", "vio_px4.py quality scale: < 50 = not usable"),
    "EKF2_OF_N_MIN": (0.30, "warn", "log25: de-weight MTF-01 optical flow over smooth/shiny floors"),
    "EKF2_OF_N_MAX": (0.50, "warn", "log25: de-weight MTF-01 optical flow max noise"),
    "EKF2_OF_GATE": (1.5, "warn", "log25: tighten optical flow outlier gate"),
    "COM_FLTMODE2": (1, "warn", "Altitude on CH6 Slot 2 for SA emergency override"),
    "UXRCE_DDS_CFG": (101, "fail", "DDS client on TEL1 (Jetson link)"),
    "SER_TEL1_BAUD": (921600, "fail", "TEL1 baud for the DDS link"),
    "UXRCE_DDS_PTCFG": (1, "fail", "localhost-only ROS nodes on the Jetson need it"),
    "CBRK_USB_CHK": (197848, "warn", "else this USB session blocks arming until reboot"),
    "COM_MOT_TEST_EN": (1, "warn", "needed for the motor test"),
}
OK, WARN, FAIL, INFO = "ok", "warn", "fail", "info"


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


def check(group, name, level, detail, fix=None):
    return {"group": group, "name": name, "level": level, "detail": detail, "fix": fix}


# ---------------------------------------------------------------- check results in plain words
# explain() turns one result into (what is wrong, what to do), both short and in plain English, for the console's cards, the saved
# report and the terminal. It reads name + detail only, so it also covers the lines that bench_ctl.py sends and the console's live values.
# Names, levels and details stay as they are: other code and the tests match them. First rule that matches wins:
# (name, detail) as regular expressions, headline, what to do. {1} {2} = groups of the detail's match, {name1} = of the name's,
# {fix} = where "Press Fix: ..." stands (else in front). A headline or a "what to do" can also be a function of the detail's match.
FIX_DOES = {
    "close_settings": "closes the Wi-Fi settings window",
    "wfb_gs": "starts the radio on this laptop (asks for the password)",
    "wifi_ap": "joins the drone's Wi-Fi, DroneJetson5G",
    "jetson_services": "starts the services on the Jetson (asks for its password)",
    "jetson_clock": "sets the Jetson's clock",
    "sync": "copies this laptop's scripts to the Jetson and restarts bench_ctl",
    "start_vio": "starts VIO in flight mode. Keep the drone still",
    "apply_profile": "saves all FC parameters, then sets the ones that differ",
    "motortest": "starts the motor test. PROPS OFF",
}
_START_VIO = "Keep the drone still and press Start VIO."


def _say_clock(m):
    s = abs(float(m.group(1)))
    return "The Jetson's clock is %s off: logs get the wrong time" % (
        "%.0f s" % s if s < 120 else "%.0f min" % (s / 60) if s < 7200 else "%.0f h" % (s / 3600) if s < 172800 else "%.0f days" % (s / 86400))


def _say_differ(m):
    n = m.group(1).count(",") + 1
    return "1 file on the Jetson is not the one on this laptop" if n == 1 else "%d files on the Jetson are not the ones on this laptop" % n


def _say_params(m):
    return "%s FC parameter%s from our flight profile" % (m.group(1), " differs" if m.group(1) == "1" else "s differ")


def _say_vio(m):
    """rate, lag and quality out of the reasons after "session n;" (bench_ctl.eval_vio_check, the console's live line)."""
    why, out = m.group(1), []
    for rx, txt in ((r"rate ([\d.]+) Hz", "only %s updates/s"), (r"lag (\d+) ms", "%s ms late"), (r"quality (-?\d+)", "quality %s, 50 is needed"),
                    (r"camera ([\d.]+) Hz", "camera at %s pictures/s")):
        k = re.search(rx, why)
        if k:
            out.append(txt % k.group(1))
    return "Position data for the FC is bad: " + (", ".join(out) or why)


def _do_restart(m):
    """What old_processes() asks for, without repeating the Fix."""
    todo = list(dict.fromkeys(x.strip() for x in re.findall(r"was synced: (.*?)(?:;|$)", m.string)))
    out = ["On the Jetson: %s." % x for x in todo if x.startswith("sudo")]
    return "{fix} " + " ".join(out + (["Then press Start VIO."] if "Start VIO again" in todo else []))


def _prearm(m):
    return "The FC will not arm: " + m.group(1).replace("Preflight Fail: ", "")
EXPLAIN = [(re.compile(n), re.compile(d, re.S), h, t) for n, d, h, t in (
    # laptop and link
    ("^GNOME Settings", "", "The Wi-Fi settings window is open: video will stutter", ""),
    ("^Laptop wireless link", "power_save on", "Wi-Fi power saving is on: video and control will lag", ""),
    ("^Laptop wireless link", "bench_ctl does not answer", "On the drone's Wi-Fi, but the Jetson does not answer",
     "Wait 30 s after the Jetson's power-on and run the checks again. Still the same: switch the Jetson off and on."),
    ("^Laptop wireless link", "waiting for Jetson", "The laptop's own Wi-Fi is up, but the Jetson has not joined it",
     "Press 5 GHz Wi-Fi: it joins the drone's own Wi-Fi instead."),
    ("^Laptop wireless link", "2-hop", "Connected through a shared Wi-Fi: 100 to 500 ms delay", ""),
    ("^Laptop (wireless link|wfb-ng end)", "not running", "No link to the drone: radio and Wi-Fi are both off", ""),
    ("^Laptop RTL8812 radio", "could not start", "The USB radio is plugged in, but it does not start",
     "Unplug it for 10 s and use another USB port. Or {fix}"),
    ("^Laptop RTL8812 radio", "", "The USB radio is not plugged in", "Plug it in again. Or {fix}"),
    ("^Belly video over wfb", "no receiver stats", "No numbers from the radio's video receiver",
     "Is there a belly picture? Then ignore this. If not: Start radio link."),
    ("^Belly video over wfb", "no packets for (.+)", "No belly video over the radio for {1}",
     "Is the drone switched on and near? Then Start radio link and run the checks again."),
    ("^Belly video over wfb", "radio (?:weak|bad)", "The radio link is poor, the picture may stutter",
     "Come closer or turn the antennas, then run the checks again."),
    # Jetson
    ("^Jetson control", "no answer", "The Jetson does not answer",
     "Is it switched on? It needs about 30 s to start, then run the checks again. {fix}"),
    ("^Jetson control", "over the cable .*not up", "Only the USB cable works: no wireless link yet", "{fix} Do this before you unplug the cable."),
    ("^Jetson control", "2-hop|over the wifi", "The wireless link is a shared Wi-Fi: too slow for flying", ""),
    ("^Jetson clock / scripts", "Host key|IDENTIFICATION", "Cannot log in to the Jetson: its ssh key has changed",
     "Only if you reinstalled the Jetson: ssh-keygen -R 192.168.55.1, then ssh jetson once."),
    ("^Jetson clock / scripts", "Permission denied", "Cannot log in to the Jetson: it refuses this laptop's ssh key",
     "Plug in the cable and run: ssh-copy-id jetson"),
    ("^Jetson clock / scripts", "time(d )?out", "Cannot log in to the Jetson: no answer in time",
     "Come closer or plug in the cable, then run the checks again."),
    ("^Jetson clock / scripts", "", "Cannot log in to the Jetson (ssh)", "Try in a terminal: ssh jetson"),
    ("^Jetson clock", "([+-][\\d.]+) s", _say_clock, ""),
    ("^Jetson scripts = this repo", "differ: (.*)", _say_differ, "{fix} Then press Start VIO."),
    ("^Jetson runs the synced scripts", "", "New scripts are on the Jetson, but the old ones are still running", _do_restart),
    ("^Hall map", "not on the Jetson", "The hall map is missing on the Jetson",
     "Copy {map} into ~/drone_ws/data on the Jetson."),
    ("^Hall map", "still in the map folder", "The old hall map is still on the Jetson and can be picked", "Move it to ~/drone_ws/data/old_maps."),
    ("^Hall map", "newest map", "Auto-Map will not try the hall map: too many newer maps", "On the Jetson: touch ~/drone_ws/data/{map}"),
    ("^Hall map", "", "Could not look at the maps on the Jetson", "Does ssh jetson work? Then run the checks again."),
    ("^Jetson /checks", "", "The Jetson's own checks did not come", ""),
    ("^D430 on USB", "USB 2", "The D430 camera runs at USB 2 speed", "Unplug its USB 3 cable and plug it in again, firmly."),
    ("^D430 on USB", "", "The D430 camera is not found", "Unplug its USB cable and plug it in again."),
    ("^D430 camera stream", "([\\d.]+) Hz.*USB 2", "The D430 camera runs at USB 2 speed ({1} pictures/s)",
     "Unplug its USB 3 cable and plug it in again, firmly."),
    ("^D430 camera stream", "([\\d.]+) Hz", "The D430 camera is slow: {1} pictures/s, 15 is normal", _START_VIO),
    ("^USB-TTL", "found (\\d+)", "Found {1} USB-TTL adapters for the FC, need exactly 1", "Check the USB-TTL cable between FC and Jetson."),
    ("^Lidar UART", "", "The lidar's serial port is missing on the Jetson", "On the Jetson: run setup_lidar_pins.sh"),
    ("^Docker image", "", "The VIO program (Docker image) is not on the Jetson", "On the laptop: real/jetson/sync.sh --vio"),
    ("^Jetson memory", "(\\d+) MB", "Only {1} MB of memory left on the Jetson: it gets slow and VIO restarts",
     "Restart the Jetson (switch the drone off and on). It comes back: tell Claude, a program is losing memory."),
    ("^Jetson disk free", "([\\d.]+) GB", "Only {1} GB free on the Jetson: flight logs may stop", "Copy old recordings off, then delete them there."),
    ("^SD card", "(\\d+) ext4", "The Jetson's SD card has {1} file system errors", "Copy ~/drone_ws/data off, then check the card on the laptop with fsck."),
    ("^Jetson temperature", "(\\d+) C", "The Jetson is hot: {1} C", "Stop VIO, let it cool, check its fan."),
    ("^Jetson services", "down: (.*)", "Not running on the Jetson: {1}", ""),
    ("^Jetson link", "power_save ON", "Wi-Fi power saving is on at the Jetson: video and control will lag", ""),
    ("^Jetson link", "", "The Jetson is on a shared Wi-Fi: too slow for flying", ""),
    ("^Belly camera encoder", "stalled", "The belly camera has stopped recording", "On the Jetson: sudo systemctl restart belly-cam"),
    ("^Belly camera encoder", "", "The belly camera is not running", ""),
    ("^VIO \\(flight mode\\)", "bench mode", "VIO runs in bench mode: the FC gets nothing", ""),
    ("^VIO \\(flight mode\\)", "", "VIO is not running", ""),
    ("^Lidar map", "", "No lidar map: position rests on VIO alone", "Pick Map auto. {fix}"),
    ("^uXRCE-DDS", "", "The FC does not talk to the Jetson", "Is the FC powered? Check the TEL1 cable (TX, RX), then press Start VIO."),
    ("^OpenVINS initialised", "", "VIO is not ready yet", "Hold the drone still on the ground, then run the checks again."),
    ("^VIO -> FC", "waiting for (PX4|FC)", "VIO waits for the FC's attitude", "Is the FC powered? Check the TEL1 cable, then press Start VIO."),
    ("^VIO -> FC", "^no (state|fresh)", "No position data goes to the FC", _START_VIO),
    ("^VIO -> FC", "^HOLDOVER|propagation only", "The FC only guesses its position: no lidar or VIO fix",
     "Do not take off. Show the drone some detail, or press Start VIO."),
    ("^VIO -> FC", "standby on ground", "VIO is not good enough yet (drone on the ground)", "Lift or move the drone a little, then put it down again."),
    ("^VIO -> FC", "session [^;]*; (.+)$", _say_vio,
     "Hold the drone still with some detail in view. Still bad after 10 s: press Start VIO."),
    ("^VIO -> FC", "", "No good position data for the FC", _START_VIO),
    ("^EKF vs VIO", "^([\\d.]+) m apart, VIO not fused", "VIO is {1} m off, and the FC does not use it yet", "Hold the drone still. Still there after 10 s: press Start VIO."),
    ("^EKF vs VIO", "^([\\d.]+) m apart", "FC and VIO disagree on the position by {1} m", "Do not take off. Hold the drone still and press Start VIO."),
    ("^EKF vs VIO", "", "The position cannot be checked: no lidar or VIO fix", "Get \"VIO -> FC\" good first."),
    ("^Obstacles -> FC", "^no state", "No obstacle data: the FC will refuse to move sideways", _START_VIO),
    ("^Obstacles -> FC", "lidar OFF", "The lidar gives no data: no obstacles seen around the drone", "Check the lidar's cable and that it spins, then press Start VIO."),
    ("^Obstacles -> FC", "depth (OFF|0\\.0)", "The depth camera gives no data: obstacles in front may be missed", _START_VIO),
    ("^Obstacles -> FC", "depth ([0-2](?:\\.\\d+)?) Hz", "The depth camera is slow: {1} pictures/s, 3 or more is needed", "Wait 10 s. Still slow: press Start VIO."),
    ("^Obstacles -> FC", "^([\\d.]+) Hz", "Obstacle data is slow: {1} times/s, 6 or more is normal", "Wait 10 s. Still slow: press Start VIO."),
    ("^Lidar scan points", "^(\\d+) pts", "The lidar sees almost nothing: {1} points per turn", "Is it covered? Check its cable, then press Start VIO."),
    ("^Lidar wire", "^([1-9]\\d*) %", "The lidar's data arrives damaged: {1} % of the packets",
     "Do not fly. Check the lidar's ground wire (Jetson pin 9) and data wire (pin 10)."),
    ("^Lidar wire", "worst (\\d+) %", "The lidar's data was damaged earlier: up to {1} % of the packets",
     "A wire is loose and fails when the drone shakes. Check the lidar's ground wire (Jetson pin 9) and data wire (pin 10), then press Start VIO."),
    ("^Jetson load", "^([\\d.]+)", "The Jetson is overloaded: load {1}, under 7 is normal", "Wait 30 s after a VIO start. Still high: press Start VIO."),
    ("^Offboard / Autonomy", "", "The autopilot for RTH and missions reports a fault", "Read the text below. Press Cancel RTH/Mis, or Start VIO again."),
    # FC
    ("^FC link \\(DDS", "for (\\d+) s", "No data from the FC for {1} s", "Is the FC powered? Check the TEL1 cable, then press Start VIO."),
    ("^FC link \\(DDS", "", "No data from the FC", "Is the FC powered? Check the TEL1 cable, then press Start VIO."),
    ("^FC link$", "FC not found", "The FC is not on this laptop's USB", "Plug the Kakute's USB-C into this laptop."),
    ("^FC link$", "", "Reading the FC over USB failed: its other checks are missing",
     "Close QGroundControl, unplug the FC's USB-C, plug it in again, run the checks again."),
    ("^FC disarmed", "no HEARTBEAT", "The FC does not answer: armed or not is unknown", "Run the checks again. Still the same: replug the FC's USB-C."),
    ("^FC disarmed", "", "The FC is ARMED: motors can spin", "Disarm it on the transmitter."),
    ("^Flight mode", "^(\\S+)", "Flight mode is {1}, not Position", "Set the mode switch to Position before take-off."),
    ("^FC sensor health", "unhealthy: (.*)", "The FC reports a fault: {1}", "Transmitter on, battery in. Still there: switch the FC off and on."),
    ("^PX4 pre-arm", "no SYS_STATUS", "The FC did not send its status", "Run the checks again."),
    ("^PX4 pre-arm", "Kill switch", "The FC will not arm: the kill switch is on", "Switch it off, then run the checks again to see what is left."),
    ("^PX4 pre-arm|^FC failsafe", "fd_(motor|esc|imbal|critical)", "The FC reports a motor or ESC failure",
     "Do not fly. Unplug the flight battery, wait 10 s, plug it in again, then do the motor test with PROPS OFF."),
    ("^PX4 pre-arm", "FAIL: (?:failsafe flags )?(.*)", _prearm, "Clear the other red lines first, then run the checks again."),
    ("^PX4 pre-arm", "", "The FC will not arm", "Clear the other red lines first. QGroundControl shows all reasons."),
    ("^FC CPU load", "(\\d+) %", "The FC is busy: {1} % CPU, under 70 % is normal", "Close QGroundControl and run the checks again. Leave IMU_GYRO_FFT_EN at 1."),
    ("^Battery", "no battery voltage", "The FC sees no flight battery", "Plug the flight battery in."),
    ("^Battery", "above 4\\.", "Wrong number of battery cells set: an empty pack can look full", "Check BAT1_N_CELLS over USB. Do not fly."),
    ("^Battery", "= ([\\d.]+) V/cell", "The battery is low: {1} V per cell", "Put in a full pack. Full is 4.2 V, fly from 3.85 V."),
    ("^Battery|^EKF2 solution|^Rangefinder|^FC failsafe", "^(nothing|no [A-Z_]+) from the FC", "The FC does not send this value",
     "Run the checks again. Still the same: press Start VIO, or replug the FC's USB-C."),
    ("^ESCs", "(\\d)/4 online", "{1} of 4 motor controllers answer, or one reports a fault", "Unplug the flight battery, wait 10 s, plug it in again."),
    ("^ESCs", "max (\\d+) C", "A motor controller is hot: {1} C", "Let it cool before you fly."),
    ("^ESCs", "", "Motor controller temperatures cannot be read", "Unplug the flight battery, wait 10 s, plug it in again."),
    ("^Level on the ground", "roll (\\S+), pitch (\\S+)", "The drone is not level: roll {1}, pitch {2} deg", "Put it on flat ground."),
    ("^Rangefinder", "no DISTANCE_SENSOR", "The rangefinder is silent", "Check the PB04's cable, then switch the FC off and on."),
    ("^Rangefinder", "^(\\d+) cm", "The rangefinder reads {1} cm on the ground, about 20 is normal", "Put the drone on its legs on flat ground. Clean the PB04."),
    ("^Rangefinder", "", "The FC does not trust the rangefinder's height", "Put the drone on flat ground that is not shiny. Clean the PB04."),
    ("^Optical flow", "", "No optical flow from the PB04", "Is there light and some pattern under the drone? Then run the checks again."),
    ("^EKF2 solution", "tilt NOT aligned|^NOT aligned", "The FC does not know which way is up yet", "Keep the drone still for 10 s, then run the checks again."),
    ("^EKF2 solution", "faults? (.*)", "The FC rejects a sensor: {1}", "Do not take off. Switch the FC off and on with the drone still."),
    ("^EKF2 solution", "yaw not aligned|no VIO position|missing", "The FC has no position yet", "Start VIO, wait until it is ready, then run the checks again."),
    ("^EKF2 solution", "", "The FC's position is not good yet", "Get \"VIO -> FC\" good first."),
    ("^RC link", "", "No signal from the transmitter", "Switch the transmitter on. Still nothing: is the ELRS receiver bound?"),
    ("^Kill switch \\(", "", "The kill switch is ON: motors cannot run", "Switch it off on the transmitter."),
    ("^FC failsafe", "manual_control_signal_lost", "Failsafe: the FC has no signal from the transmitter", "Switch the transmitter on, then run the checks again."),
    ("^FC failsafe", "battery_unhealthy", "Failsafe: the FC says the battery is not healthy", "Put in a full pack, then run the checks again."),
    ("^FC failsafe", "attitude_invalid|angular_velocity", "Failsafe: the FC does not know its attitude", "Do not take off. Switch the FC off and on with the drone still."),
    ("^FC failsafe", "local_(velocity|position|altitude)", "Failsafe: the FC has no good position yet", "Start VIO, wait until it is ready, then run the checks again."),
    ("^FC failsafe", "(.*)", "Failsafe set in the FC: {1}", "Clear the other red lines first, then run the checks again."),
    ("^FC parameters", "never", "The FC's parameters were never checked on this laptop", "At the bench: plug the FC's USB-C in and run the checks once."),
    ("^FC parameters", "", "The last check of the FC's parameters is old", "At the bench: plug the FC's USB-C in and run the checks."),
    ("^Param (\\S+)", "could not read", "FC parameter {name1} could not be read", "Run the checks again with the FC on USB."),
    ("^Param (\\S+)", "^(\\S+), want (\\S+?):", "FC parameter {name1} is {1}, it must be {2}", "Set it in QGroundControl over USB."),
    ("^Param IMU_GYRO", "", "The FC's vibration filter is off", "Set IMU_GYRO_FFT_EN = 1 and IMU_GYRO_DNF_EN = 3 over USB."),
    ("^Param BAT1_A_PER_V", "", "The battery current scale is the old one: the remaining % is wrong", "Trust the voltage, not the %."),
    ("^EKF2_EV_CTRL", "", "The FC uses a velocity that nobody checks (crash of log67)", ""),
    ("^Profile ", "(\\d+) differ", _say_params, "{fix} Needs the FC on USB."),
    ("^Belly camera flow", "no belly state", "No belly-camera velocity", "Fix the Jetson scripts line first, then press Start VIO."),
    ("^Belly camera flow", "tracker not running", "The belly-camera tracker is not running", "On the Jetson: sudo systemctl restart belly-cam"),
    ("^Belly camera flow", "turned (\\S+) deg", "The belly camera has turned by {1} deg", "Look at its O-ring mount and turn it back."),
    ("^Belly camera flow", "", "The belly camera's velocity is not used now", "Is there light and some pattern under the drone?"),
    ("^Motor test", "never", "The motor test was never run", "{fix} Needs the FC on USB."),
    ("^Motor test", "^FAILED[^:]*: (.*)", lambda m: "The last motor test failed: " + (
        ", ".join(re.findall(r"(M\d)[^M]*?BAD", m.group(1))) or m.group(1)), "Do not fly before it passes. {fix} Needs the FC on USB."),
    ("^Motor test", "^passed ([\\d.]+) h", "The last motor test is {1} h old, 12 h is the limit", "{fix} Needs the FC on USB."),
    ("^(Laptop|Jetson|FC) checks$", "", "This group of checks stopped with an error: its other lines are missing",
     "Run the checks again. Still there: Copy all and send it."),
)]
GROUP_NAME = {"link": "Laptop + radio link", "jetson": "Jetson", "fc": "Flight controller"}
HEADLINE_MAX = 110


def explain(c):
    """(what is wrong, what to do) for one check result, in short plain sentences. OK and INFO: (name, "")."""
    name, detail, fix = str(c.get("name")), str(c.get("detail") or ""), c.get("fix")
    if c.get("level") not in (FAIL, WARN):
        return name, ""
    head = todo = None
    for rn, rd, h, t in EXPLAIN:
        if not rn.search(name):
            continue
        m = rd.search(detail)
        if m is None:
            continue
        head, todo = (x(m) if callable(x) else re.sub(r"\{(\d)\}", lambda k: m.group(int(k.group(1))) or "?", x) for x in (h, t))
        if "{name1}" in head:
            head = head.replace("{name1}", rn.search(name).group(1))
        todo = todo.replace("{map}", HALL_MAP)
        break
    if head is None:            # a line nobody has a rule for yet: its own first sentence
        first = re.split(r"(?<=[.;])\s|\n", detail.strip(), maxsplit=1)[0].rstrip(";.")
        head, todo = "%s: %s" % (name, first) if first else name, ""
    head = " ".join(head.split())
    if len(head) > HEADLINE_MAX:    # the whole text always stands below it
        head = head[:HEADLINE_MAX].rsplit(" ", 1)[0].rstrip(" ,;:") + " ..."
    does = "Press Fix: %s." % FIX_DOES[fix] if fix in FIX_DOES else ""
    todo = todo if "{fix}" in todo else "{fix} " + todo
    todo = " ".join((todo.replace("{fix}", does) if does else re.sub(r"(Or )?\{fix\}", "", todo)).split()).replace("Or Press", "Or press")
    return head, todo or "Read the full text, then run the checks again."


def problems_first(checks):
    """Indices of checks: FAIL, WARN, INFO, OK, each in the order they ran."""
    rank = {FAIL: 0, WARN: 1, INFO: 2, OK: 3}
    return sorted(range(len(checks)), key=lambda i: rank.get(checks[i]["level"], 0))


def report_text(checks, when=None):
    """Everything, nothing cut, problems first: for Copy all and the file in the session folder."""
    nf, nw = (sum(c["level"] == lv for c in checks) for lv in (FAIL, WARN))
    out = ["Pre-flight checks %s: %s, %d FAIL, %d WARN, %d lines" % (
        when or time.strftime("%Y-%m-%d %H:%M:%S"), "NOT READY" if nf else "READY", nf, nw, len(checks)), ""]
    for i in problems_first(checks):
        c = checks[i]
        body = str(c["detail"]).split("\n")
        if c["level"] in (FAIL, WARN):
            head, todo = explain(c)
            out += ["%s  %s" % (c["level"].upper(), head), "      Do: %s" % todo, "      %s / %s: %s" % (
                GROUP_NAME.get(c["group"], c["group"]), c["name"], body[0])] + ["      " + b for b in body[1:]] + [""]
        else:
            out += ["%-4s  %s: %s" % (c["level"].upper(), c["name"], body[0])] + ["      " + b for b in body[1:]]
    return "\n".join(out) + "\n"


def save_report(folder, checks):
    """Write report_text() to <folder>/checks_<time>.txt. Returns its path, or None when it cannot be written."""
    path = os.path.join(folder, "checks_%s.txt" % time.strftime("%H%M%S"))
    try:
        with open(path, "w", encoding="utf-8", errors="replace") as f:
            f.write(report_text(checks))
        return path
    except OSError:
        return None


def error_text(e):
    """An exception in full: what it says first, then where it happened."""
    return "%s: %s\n%s" % (type(e).__name__, e, "".join(traceback.format_exception(type(e), e, e.__traceback__)).rstrip())


# ---------------------------------------------------------------- session log
class SessionLog:
    """One folder per console session: console.jsonl (checks, actions, 1 Hz status), motor tests."""

    def __init__(self, path=None):
        self.dir = path or os.path.join(SESS_DIR, time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.dir, exist_ok=True)
        self.f = open(os.path.join(self.dir, "console.jsonl"), "a", buffering=1)

    def write(self, kind, obj):
        try:
            self.f.write(json.dumps({"t": round(time.time(), 3), "kind": kind, "data": obj}) + "\n")
        except (OSError, TypeError, ValueError):
            pass


# ---------------------------------------------------------------- Jetson over HTTP / ssh
def http_get(path, timeout=4.0):
    """bench_ctl.py over the radio, the cable, then Wi-Fi (links whose laptop end exists). (reply, link) or (None, None)."""
    for name, host in jetson_link.hosts():
        try:
            with urllib.request.urlopen("http://%s:%d%s" % (host, CTL_PORT, path), timeout=timeout) as r:
                o = json.loads(r.read().decode())
            if path == "/status" and isinstance(o, dict):
                jetson_link.remember_wifi(o.get("wifi_ip"))
            return o, name
        except Exception:  # noqa: BLE001
            continue
    return None, None


def http_post(path, obj, timeout=40.0):
    for _name, host in jetson_link.hosts():
        req = urllib.request.Request("http://%s:%d%s" % (host, CTL_PORT, path), data=json.dumps(obj).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raw = ""
            try:
                raw = e.read().decode("utf-8", "replace")
                parsed = json.loads(raw) if raw else None
                if isinstance(parsed, dict):
                    parsed.setdefault("ok", False)
                    parsed.setdefault("msg", "HTTP %d" % e.code)
                    return parsed
            except (OSError, ValueError):
                pass
            finally:
                try:
                    e.close()
                except Exception:  # noqa: BLE001
                    pass
            return {"ok": False, "msg": raw.strip() or ("HTTP %d" % e.code)}
        except (socket.timeout, OSError, ValueError):
            continue
    return {"ok": False, "msg": "Jetson not reachable (cable 192.168.55.1 / radio 10.5.0.2 / Jetson AP 10.43.0.1 / laptop AP 10.42.0.x / Wi-Fi %s)" % (
        jetson_link.wifi_ip() or "address unknown")}


def ssh_args():
    """ssh options + destination: the cable when it is in, else the radio, else Wi-Fi (jetson_link.py)."""
    return jetson_link.ssh_args() or ["jetson"]


def ssh(cmd, timeout=15):
    try:
        p = subprocess.run(["ssh", "-o", "ConnectTimeout=6", "-o", "BatchMode=yes"] + ssh_args() + [cmd],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, universal_newlines=True)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return -1, "timeout"


def cable_up():
    try:
        socket.create_connection(("192.168.55.1", 22), timeout=1.5).close()
        return True
    except OSError:
        return False


def _laptop_rtl8812_present():
    try:
        for n in os.listdir("/sys/class/net"):
            drv = os.path.basename(os.path.realpath("/sys/class/net/%s/device/driver" % n))
            if drv in ("rtl88x2eu", "8812eu", "rtl88xxau"):
                return True
    except OSError:
        pass
    return False


def _rtl8812_on_usb(root="/sys/bus/usb/devices"):
    """The dongle (0bda:a81a, RTL8812EU) is on USB, with or without a working driver."""
    try:
        for d in os.listdir(root):
            try:
                with open(os.path.join(root, d, "idVendor")) as f, open(os.path.join(root, d, "idProduct")) as g:
                    if (f.read().strip().lower(), g.read().strip().lower()) == ("0bda", "a81a"):
                        return True
            except OSError:
                continue
    except OSError:
        pass
    return False


def _wifi_power_save(ifname="wlp1s0"):
    try:
        out = subprocess.run(["iw", "dev", ifname, "get", "power_save"], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, universal_newlines=True, timeout=2).stdout.lower().split()
        return "on" if "on" in out else ("off" if "off" in out else None)
    except Exception:  # noqa: BLE001
        return None


def gnome_settings_pids():
    """PIDs of running gnome-control-center windows (pure /proc scan, zero subprocesses)."""
    pids = []
    try:
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                with open("/proc/%s/comm" % name) as fp_c:
                    if fp_c.read().strip() != "gnome-control-c":
                        continue
                with open("/proc/%s/cmdline" % name, "rb") as fp_cmd:
                    cmd = fp_cmd.read().split(b"\x00", 1)[0].decode("utf-8", "ignore")
                if os.path.basename(cmd) == "gnome-control-center":
                    pids.append(int(name))
            except OSError:
                continue
    except OSError:
        pass
    return pids


def gnome_settings_running():
    return bool(gnome_settings_pids())


def laptop_checks():
    out = []
    pid = None
    try:
        with open("/run/wfb-gs/supervisor.pid") as fp_pid:
            pid = int(fp_pid.read().strip())
        sup = os.path.exists("/proc/%d" % pid)  # root process: os.kill(pid, 0) would say EPERM
    except (OSError, ValueError):
        sup = False
    hs = dict(jetson_link.hosts())
    ap_if, ap_gw = jetson_link.ap_local_if()
    jap_if = jetson_link.jetson_ap_if()  # laptop is a client of the Jetson's own AP DroneJetson5G
    ap_ip = hs.get("wifi_ap")
    ap_up = bool(ap_ip and jetson_link.port_open(ap_ip, CTL_PORT, 1.0))
    wifi_ip = hs.get("wifi")
    wifi_up = bool(not sup and not ap_up and wifi_ip and jetson_link.port_open(wifi_ip, CTL_PORT, 1.0))
    ps = _wifi_power_save(jap_if or ap_if or "wlp1s0")

    if not sup:
        if ap_up:
            ps_bad = (ps == "on")
            out.append(check("link", "Laptop wireless link", WARN if ps_bad else OK,
                             "%s (Jetson %s, laptop power_save %s, unicast belly+IR video)" % (
                                 "Jetson 5 GHz AP DroneJetson5G" if jap_if else "5 GHz Laptop AP %s" % (ap_gw or "10.42.0.1"),
                                 ap_ip, ps or "off"),
                             "wifi_ap" if ps_bad else None))
            if gnome_settings_running():
                out.append(check("link", "GNOME Settings Wi-Fi scan", WARN,
                                 "gnome-control-center is open: triggers 8.2 s 62-channel scans per Wi-Fi iface every 15 s "
                                 "(16.4 s / 15 s with dual Wi-Fi -> 120-200 ms spikes & video stutter)",
                                 "close_settings"))
            return out
        if jap_if:
            out.append(check("link", "Laptop wireless link", WARN,
                             "on the Jetson's AP DroneJetson5G (%s) but bench_ctl does not answer at %s"
                             % (jap_if, jetson_link.JAP_GW), None))
            return out
        if ap_if:
            out.append(check("link", "Laptop wireless link", WARN,
                             "5 GHz Laptop AP up on %s (%s), waiting for Jetson wlan0 (first time: real/laptop/wifi_ap.sh jetson-join)"
                             % (ap_if, ap_gw), None))
            return out
        if wifi_up:
            out.append(check("link", "Laptop wireless link", WARN,
                             "2-hop Wi-Fi (%s, laptop power_save %s): 100-500 ms hotspot jitter; join the Jetson's 5 GHz AP"
                             % (wifi_ip, ps or "?"), "wifi_ap"))
            if gnome_settings_running():
                out.append(check("link", "GNOME Settings Wi-Fi scan", WARN,
                                 "gnome-control-center is open: triggers 8.2 s scans every 15 s (120-200 ms spikes)",
                                 "close_settings"))
            return out
        has_wfb_usb = _laptop_rtl8812_present()
        out.append(check("link", "Laptop wireless link", FAIL,
                         "not running (%s)" % ("start wfb-ng or 5 GHz Wi-Fi" if has_wfb_usb
                                               else "no RTL8812 USB radio: join the Jetson's 5 GHz AP DroneJetson5G"),
                         "wfb_gs" if has_wfb_usb else "wifi_ap"))
        return out

    out.append(check("link", "Laptop wfb-ng end", OK, "supervisor pid %s" % pid))
    try:
        with open("/run/wfb-gs/supervisor.log") as fp_log:
            last = fp_log.read().splitlines()[-1]
    except (OSError, IndexError):
        last = ""
    if "no RTL8812 card" in last:
        out.append(check("link", "Laptop RTL8812 radio", FAIL,
                         ("on USB but its driver could not start it: unplug it for 10 s and use another USB port"
                          if _rtl8812_on_usb() else "not on USB: replug it")
                         + ", or join the Jetson's 5 GHz AP DroneJetson5G", "wifi_ap"))
    out.append(radio_video_check(link_quality()))
    return out


def _ago(s):
    return "%.0f s" % s if s < 300 else ("%.0f min" % (s / 60) if s < 7200 else "%.0f h" % (s / 3600))


def radio_video_check(q):
    name = "Belly video over wfb"
    if q["age"] is None:
        return check("link", name, WARN, "no receiver stats")
    if q["age"] > 3 or not q["active"]:
        return check("link", name, WARN, "no packets for %s" % _ago(max(q["age"], q["silent"])))
    # one lost packet is normal (6 % of the seconds on a good link): the verdict looks at the last seconds together
    return check("link", name, OK if q["level"] == "good" else WARN, q["text"] + (". " + q["advice"] if q["advice"] else ""))


def jetson_checks():
    out = []
    st, link = http_get("/status")
    if st is None:
        out.append(check("jetson", "Jetson control (bench_ctl)", FAIL,
                         "no answer on cable, radio, or Wi-Fi",
                         "jetson_services" if cable_up() else "wifi_ap"))
        return out
    if link == "cable":
        # cable is preferred while plugged in at the bench: also check whether wireless field control is ready
        hs = dict(jetson_link.hosts())
        wl = next(((n, ip) for n in ("radio", "wifi_ap", "wifi")
                   for ip in [hs.get(n)] if ip and jetson_link.port_open(ip, CTL_PORT, 1.0)), None)
        if wl is None:
            out.append(check("jetson", "Jetson control (bench_ctl)", WARN,
                             "over the cable (wireless link not up: join the Jetson's 5 GHz AP or start the wfb radio before unplugging)",
                             "wifi_ap"))
        elif wl[0] == "wifi":
            out.append(check("jetson", "Jetson control (bench_ctl)", WARN,
                             "over the cable (2-hop Wi-Fi %s up; prefer the Jetson's 5 GHz AP for flight)" % wl[1],
                             "wifi_ap"))
        else:
            out.append(check("jetson", "Jetson control (bench_ctl)", OK,
                             "over the cable (%s %s also ready for flight)" % (wl[0], wl[1])))
    elif link == "wifi":
        out.append(check("jetson", "Jetson control (bench_ctl)", WARN,
                         "over 2-hop Wi-Fi (prefer the Jetson's 5 GHz AP DroneJetson5G for low-latency flight)", "wifi_ap"))
    else:
        out.append(check("jetson", "Jetson control (bench_ctl)", OK, "over %s" % link))
    via = jetson_link.ssh_link_name(jetson_link.ssh_args()) or "no ssh link"
    t0 = time.time()
    rc, jt = ssh("date +%s.%N", timeout=8)
    t1 = time.time()
    try:
        off = (t0 + t1) / 2 - float(jt.strip())
        out.append(check("jetson", "Jetson clock", OK if abs(off) < 2 else WARN,
                         "%+.1f s from the laptop (over the %s)%s" % (
                             off, via, "" if abs(off) < 2 else ": recording and log names use it"),
                         None if abs(off) < 2 else "jetson_clock"))
    except ValueError:
        out.append(check("jetson", "Jetson clock / scripts", WARN, "no ssh over the %s: %s" % (via, jt.strip() or "no output, exit code %s" % rc)))
    stale = sync_diff()
    if stale is not None:
        out.append(check("jetson", "Jetson scripts = this repo", OK if not stale else FAIL,
                         "in sync (%d files)" % len(SYNCED) if not stale else "differ: %s" % ", ".join(stale),
                         None if not stale else "sync"))
    old = old_processes()
    if old is not None:
        out.append(check("jetson", "Jetson runs the synced scripts", OK if not old else FAIL,
                         "every process is newer than its files" if not old else "; ".join(t for t, _f in old),
                         next((f for _t, f in reversed(old) if f), None)))
    out.append(hall_map_check())
    chk, _ = http_get("/checks", timeout=12)
    if isinstance(chk, list):
        for c in chk:
            out.append(check("jetson", c["name"], c["level"], c["detail"], c.get("fix")))
    else:
        out.append(check("jetson", "Jetson /checks", WARN, "bench_ctl.py too old (no /checks): sync + restart", "sync"))
    return out


# The hall map Auto-Map must take. On 2026-12-23 hall_merged_20261220.npz replaced hall_ba_20261222.npz again: at the take-off spot in
# use it locks more of the time (runs of flight #14: 453/864/432 steps against 422/805/389) and never in a wrong place (0 against 23).
# Its 178 deg wrong locks of 2026-12-22 are gone with the check against the earlier scans (pos_supervisor._best_place).
HALL_MAP, OLD_HALL_MAP = "hall_merged_20261220.npz", "hall_ba_20261222.npz"


# The copy with the take-off spot in it (map_start.py, 2026-12-25). Same name as the old one, so the content is compared: with the old
# copy the rule against places one hall length off (pos_supervisor.py HOME_SPOT_M) is off without a word. real/laptop/install_drone.sh copies it.
HALL_MAP_FILE = os.path.join(REPO, "data_bench/map_home_spot_20261225", HALL_MAP)


def hall_map_verdict(names, got=None, want=None):
    """names: the .npz files in the Jetson's map folder, newest first. Auto-Map tries the newest 5.
    got, want: md5 of the hall map there and here (None = not known, not compared)."""
    if HALL_MAP not in names:
        return FAIL, "%s is not on the Jetson: only small maps, no lidar position beyond ~4 m" % HALL_MAP
    if OLD_HALL_MAP in names:
        return FAIL, "%s is still in the map folder: move it to data/old_maps, it locks worse at the take-off spot" % OLD_HALL_MAP
    k = names.index(HALL_MAP) + 1
    if k > 5:
        return FAIL, "%s is only the %dth newest map, Auto-Map tries 5: touch it" % (HALL_MAP, k)
    if got and want and got != want:
        return WARN, "%s is another copy than on the laptop, maybe without the take-off spot: run real/laptop/install_drone.sh" % HALL_MAP
    return OK, "%s (of %d maps)" % (HALL_MAP, len(names))


def hall_map_check():
    rc, txt = ssh("cd ~/drone_ws/data && ls -t *.npz && { md5sum %s 2>/dev/null || true; }" % HALL_MAP)
    if rc != 0:
        return check("jetson", "Hall map", WARN, "could not list the maps over ssh: %s" % (txt.strip() or "no output, exit code %s" % rc))
    rows = [r.split() for r in txt.splitlines() if r.strip()]
    got = next((r[0] for r in rows if len(r) == 2), None)
    lv, detail = hall_map_verdict([r[0] for r in rows if len(r) == 1], got, md5(HALL_MAP_FILE) if os.path.exists(HALL_MAP_FILE) else None)
    return check("jetson", "Hall map", lv, detail)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def sync_diff():
    """Files whose copy on the Jetson differs from this repo, or None if ssh failed."""
    rc, out = ssh("cd ~/drone_ws && md5sum %s 2>/dev/null; true" % " ".join(shlex.quote(r) for _l, r in SYNCED))
    if rc != 0:
        return None
    remote = {}
    for line in out.splitlines():
        p = line.split()
        if len(p) == 2:
            remote[p[1]] = p[0]
    stale = []
    for loc, rem in SYNCED:
        lp = os.path.join(REPO, loc)
        if os.path.exists(lp) and remote.get(rem) != md5(lp):
            stale.append(os.path.basename(rem))
    return stale


def old_processes():
    """Processes on the Jetson that started before one of their files was synced, as (text with what to restart, name of the Fix). None if ssh failed.

    The time of the sync is the ctime: rsync keeps the laptop's mtime. A process that does not run is not reported here."""
    files = sorted({f for _n, _r, fs, _w, _f in RUNS for f in fs})
    rc, out = ssh("cd ~/drone_ws && date +%%s && { stat -c 'F %%Z %%n' %s 2>/dev/null; ps -eo etimes=,args= | cut -c1-200; }"
                  % " ".join(shlex.quote(f) for f in files))
    lines = out.splitlines()
    if rc != 0 or not lines or not lines[0].strip().isdigit():
        return None
    now, synced, procs = int(lines[0]), {}, []
    for ln in lines[1:]:
        p = ln.split(None, 2 if ln.startswith("F ") else 1)
        if ln.startswith("F ") and len(p) == 3:
            synced[p[2]] = int(p[1])
        elif len(p) == 2 and p[0].isdigit():
            procs.append((now - int(p[0]), p[1]))
    bad = []
    for name, rx, fs, what, fix in RUNS:
        started = [t for t, args in procs if re.search(rx, args)]
        new = [os.path.basename(f) for f in fs if started and synced.get(f, 0) > min(started)]
        if new:
            bad.append(("%s started before %s was synced: %s" % (
                name, ", ".join(new[:4]) + (" and %d more" % (len(new) - 4) if len(new) > 4 else ""), what), fix))
    return bad


# ---------------------------------------------------------------- FC over MAVLink
MAVLINK_MSG_ID_ESC_INFO = 290
MAVLINK_MSG_ID_ESC_STATUS = 291


def _decode_esc_msg(msg):
    """Decode MAVLink2 ESC_INFO (290) / ESC_STATUS (291) even when pymavlink dialect omits WIP ESC msgs."""
    t = msg.get_type()
    if t == "ESC_INFO":
        return ("ESC_INFO", {
            "index": msg.index, "count": msg.count, "conn": msg.connection_type, "online": msg.info,
            "err": list(msg.error_count[:4]), "fail": list(msg.failure_flags[:4]),
            "temp_c": [round(x / 100.0, 1) if x != 32767 else None for x in msg.temperature[:4]],
        })
    if t == "ESC_STATUS":
        return ("ESC_STATUS", {
            "index": msg.index, "rpm": list(msg.rpm[:4]),
            "volt": list(msg.voltage[:4]), "curr": list(msg.current[:4]),
        })
    if t in ("UNKNOWN_290", "UNKNOWN_291"):
        buf = bytes(msg.get_msgbuf())
        if len(buf) < 10 or buf[0] != 0xFD:
            return (None, None)
        payload = buf[10:10 + buf[1]]
        if t == "UNKNOWN_290":
            u = struct.unpack("<Q4IH4H4hBBBB", payload.ljust(46, b"\x00")[:46])
            return ("ESC_INFO", {
                "index": u[14], "count": u[15], "conn": u[16], "online": u[17],
                "err": list(u[1:5]), "fail": list(u[6:10]),
                "temp_c": [round(x / 100.0, 1) if x != 32767 else None for x in u[10:14]],
            })
        u = struct.unpack("<Q4i4f4fB", payload.ljust(57, b"\x00")[:57])
        return ("ESC_STATUS", {
            "index": u[13], "rpm": list(u[1:5]),
            "volt": list(u[5:9]), "curr": list(u[9:13]),
        })
    return (None, None)


class Fc:
    """One MAVLink connection to the FC (its USB on this laptop, or tcp through fc_tcp_relay.py)."""

    def __init__(self, port=None):
        from pymavlink import mavutil
        import px4_params
        self.mavutil, self.pp = mavutil, px4_params
        self.port = port or self.find_port()
        if self.port is None:
            raise RuntimeError("FC not found: not on this laptop's USB (%s)" % FC_USB)
        try:
            self.m = px4_params.connect(self.port)
        except SystemExit as e:
            raise RuntimeError(str(e))
        self.last = {}

    @staticmethod
    def find_port():
        return FC_USB if os.path.exists(FC_USB) else None

    def close(self):
        try:
            self.m.close()
        except Exception:  # noqa: BLE001
            pass

    def request_rates(self):
        L = self.mavutil.mavlink
        for msg, hz in ((L.MAVLINK_MSG_ID_SYS_STATUS, 2), (L.MAVLINK_MSG_ID_BATTERY_STATUS, 2),
                        (L.MAVLINK_MSG_ID_DISTANCE_SENSOR, 10), (L.MAVLINK_MSG_ID_OPTICAL_FLOW_RAD, 10),
                        (L.MAVLINK_MSG_ID_ESTIMATOR_STATUS, 2), (L.MAVLINK_MSG_ID_RC_CHANNELS, 5),
                        (L.MAVLINK_MSG_ID_ATTITUDE, 10), (L.MAVLINK_MSG_ID_LOCAL_POSITION_NED, 5),
                        (L.MAVLINK_MSG_ID_EXTENDED_SYS_STATE, 2), (L.MAVLINK_MSG_ID_VIBRATION, 2),
                        (MAVLINK_MSG_ID_ESC_INFO, 2), (MAVLINK_MSG_ID_ESC_STATUS, 10)):
            self.m.mav.command_long_send(self.m.target_system, 1, L.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                         msg, 1e6 / hz, 0, 0, 0, 0, 0)
        self.m.mav.command_long_send(self.m.target_system, 1, L.MAV_CMD_REQUEST_MESSAGE, 0,
                                     L.MAVLINK_MSG_ID_AUTOPILOT_VERSION, 0, 0, 0, 0, 0, 0)

    def pump(self, secs):
        """Read messages for secs; keep the newest of each type in self.last (+ a few lists)."""
        t_end = time.time() + secs
        while time.time() < t_end:
            msg = self.m.recv_match(blocking=True, timeout=0.2)
            if msg is None:
                continue
            t = msg.get_type()
            if t == "BAD_DATA":
                continue
            if t == "HEARTBEAT" and msg.get_srcComponent() != 1:
                continue
            self.last[t] = msg
            if t == "STATUSTEXT":
                self.last.setdefault("_texts", []).append(msg.text)
            if t == "DISTANCE_SENSOR":
                self.last.setdefault("_rng", []).append(msg.current_distance)
            if t == "OPTICAL_FLOW_RAD":
                self.last.setdefault("_flowq", []).append(msg.quality)
            et, ed = _decode_esc_msg(msg)
            if et == "ESC_INFO" and ed["index"] == 0:
                self.last["_esc_info"] = ed
            elif et == "ESC_STATUS" and ed["index"] == 0:
                self.last["_esc_status"] = ed

    def params(self, names):
        out = {}
        for n in names:
            try:
                out[n] = self.pp.get_param(self.m, n)[0]
            except Exception:  # noqa: BLE001
                out[n] = None
        return out

    def autopilot_version(self, timeout=1.0):
        av = self.last.get("AUTOPILOT_VERSION")
        if av is not None:
            return av
        L = self.mavutil.mavlink
        try:
            self.m.mav.command_long_send(self.m.target_system, 1, L.MAV_CMD_REQUEST_MESSAGE, 0,
                                         L.MAVLINK_MSG_ID_AUTOPILOT_VERSION, 0, 0, 0, 0, 0, 0)
            av = self.m.recv_match(type="AUTOPILOT_VERSION", blocking=True, timeout=timeout)
            if av is not None:
                self.last["AUTOPILOT_VERSION"] = av
        except Exception:  # noqa: BLE001
            return None
        return av

    def armed(self):
        hb = self.last.get("HEARTBEAT")
        return bool(hb and hb.base_mode & self.mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)


def _px4_version(av):
    """Return (major, minor, patch) from a MAVLink AUTOPILOT_VERSION message, or (0, 0, 0)."""
    if av is None:
        return (0, 0, 0)
    v = getattr(av, "flight_sw_version", None)
    if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
        return (0, 0, 0)
    return ((v >> 24) & 0xFF, (v >> 16) & 0xFF, (v >> 8) & 0xFF)


def _backup_filename(av, ts=None):
    """Build USB param backup filename matching fc_backup naming (e.g. kakuteh7_px4_1180_YYYYMMDD_HHMM.params)."""
    ts = ts or time.strftime("%Y%m%d_%H%M")
    maj, min_, pat = _px4_version(av)
    tag = "%d%02d%d_" % (maj, min_, pat) if maj > 0 else ""
    return "kakuteh7_px4_%s%s.params" % (tag, ts)


def _fc_check_param_names(px4_ver):
    """Return FC param names to query in fc_checks(), skipping params removed in PX4 v1.18 (4.5 s timeout each)."""
    v118_or_newer = px4_ver >= (1, 18)
    v117_or_older = (0, 0) < px4_ver < (1, 18)
    names = [n for n in CRITICAL if not (v118_or_newer and n == "COM_MOT_TEST_EN")]
    extra = ["EKF2_EV_CTRL", "BAT1_N_CELLS", "RC_MAP_KILL_SW", "RC_KILLSWITCH_TH",
             "DSHOT_TEL_CFG", "BAT1_A_PER_V",
             "IMU_GYRO_DNF_EN", "IMU_GYRO_FFT_EN", "CA_R0_SLEW", "CP_DIST"]
    if v117_or_older:
        extra.append("DSHOT_BIDIR_EN")
    else:
        # PX4 v1.18 removed DSHOT_BIDIR_EN (BDShot uses negative PWM_MAIN_TIM* + DSHOT_BIDIR_EDT)
        extra.append("DSHOT_BIDIR_EDT")
    return names + extra


PX4_MODES = {1: "Manual", 2: "Altitude", 3: "Position", 4: "Auto", 5: "Acro", 6: "Offboard", 7: "Stabilized"}
SENSOR_BITS = [("gyro", 1), ("accel", 2), ("mag", 4), ("baro", 8), ("optical flow", 64), ("rangefinder", 256),
               ("RC receiver", 65536), ("battery", 33554432), ("motor outputs", 32768), ("AHRS", 2097152)]


def fc_checks(fc, log=None):
    out = []
    G = "fc"
    L = fc.mavutil.mavlink
    fc.request_rates()
    fc.pump(3.0)
    hb = fc.last.get("HEARTBEAT")
    av = fc.last.get("AUTOPILOT_VERSION")
    maj, min_, pat = _px4_version(av)
    px4_ver = (maj, min_)
    ver = ""
    if av is not None and maj > 0:
        ver = "PX4 %d.%d.%d git %s" % (maj, min_, pat,
                                       bytes(reversed(list(av.flight_custom_version))).hex()[:7] if av.flight_custom_version else "?")
    out.append(check(G, "FC link", OK, "%s on %s" % (ver or "PX4", fc.port)))
    out.append(check(G, "FC disarmed", FAIL if fc.armed() or hb is None else OK,
                     "armed!" if fc.armed() else ("disarmed" if hb is not None else "no HEARTBEAT in 3 s: not known")))
    for mt, nm in (("SYS_STATUS", "PX4 pre-arm checks"), ("BATTERY_STATUS", "Battery"), ("ESTIMATOR_STATUS", "EKF2 solution")):
        if fc.last.get(mt) is None:  # else the line would only be missing from the list
            out.append(check(G, nm, FAIL, "no %s from the FC in 3 s: run the checks again" % mt))
    if hb is not None:
        main = (hb.custom_mode >> 16) & 0xFF
        out.append(check(G, "Flight mode", OK if main == 3 else WARN, "%s%s" % (
            PX4_MODES.get(main, str(main)), "" if main == 3 else " (take off in Position)")))
    ss = fc.last.get("SYS_STATUS")
    if ss is not None:
        bad = [n for n, b in SENSOR_BITS if (ss.onboard_control_sensors_enabled & b) and not (ss.onboard_control_sensors_health & b)]
        out.append(check(G, "FC sensor health", OK if not bad else FAIL, "all enabled sensors healthy" if not bad else
                         "unhealthy: " + ", ".join(bad)))
        b = L.MAV_SYS_STATUS_PREARM_CHECK
        pre = bool(ss.onboard_control_sensors_health & b)
        texts = [t for t in fc.last.get("_texts", []) if "reflight" in t or "rming" in t]
        out.append(check(G, "PX4 pre-arm checks", OK if pre else FAIL, "pass" if pre else
                         "FAIL%s" % ((": " + "; ".join(texts[-3:])) if texts else
                                                     " (reasons: the other FAIL lines; QGC lists all)")))
        load = ss.load / 10.0
        out.append(check(G, "FC CPU load", OK if load < 70 else WARN,
                         "%.0f %%%s" % (load, "" if load < 70 else " (enable SPI1 DMA for SD offload; keep IMU_GYRO_FFT_EN=1)")))
    p = fc.params(_fc_check_param_names(px4_ver))
    if log:
        log.write("fc_params", p)
    bat = fc.last.get("BATTERY_STATUS")
    cells = p.get("BAT1_N_CELLS") or 4
    if bat is not None:
        mv = [x for x in bat.voltages if 0 < x < 65535]
        v = sum(mv) / 1000.0 if mv else None
        if v is None and ss is not None and 0 < ss.voltage_battery < 65535:
            v = ss.voltage_battery / 1000.0
        if v is None:
            out.append(check(G, "Battery", FAIL, "no battery voltage (flight battery not connected?)"))
        else:
            per = v / cells
            lvl = cell_level(per)
            cur = bat.current_battery / 100.0 if bat.current_battery >= 0 else float("nan")
            out.append(check(G, "Battery", lvl, "%.2f V = %.2f V/cell (%dS), %.2f A%s" % (
                v, per, cells, cur, "" if per < 4.25 else " (above 4.25 V/cell: BAT1_N_CELLS wrong?)")))
    bat_v_fc = v if (bat is not None and "v" in locals() and v is not None) else None
    ei = fc.last.get("_esc_info")
    es_m = fc.last.get("_esc_status") or {}
    if ei is not None and ei["count"] > 0:
        n_esc = min(ei["count"], 4)
        online_n = sum(1 for k in range(n_esc) if ei["online"] & (1 << k))
        temps = [t for t in ei["temp_c"][:n_esc] if t is not None and t > 0]
        fail_n = sum(1 for f in ei["fail"][:n_esc] if f)
        esc_vs = [x for x in (es_m.get("volt") or [])[:n_esc] if x is not None and math.isfinite(x) and x > 1.0]
        edt_suspect = bool(bat_v_fc and bat_v_fc > 5.0 and esc_vs
                           and any(abs(ev - bat_v_fc) > 1.5 or abs(ev / bat_v_fc - 1.0) > 0.10 for ev in esc_vs))
        if online_n < 4 or fail_n > 0:
            lvl = FAIL
        elif edt_suspect:
            lvl = INFO
        elif temps and max(temps) >= 100:
            lvl = FAIL
        elif temps and max(temps) >= 90:
            lvl = WARN
        else:
            lvl = OK
        t_str = "/".join("%.0f" % t for t in ei["temp_c"][:n_esc] if t is not None and t > 0) or "?"
        note = " (AM32 EDT drift suspect: ESC V %.1f vs FC %.1f V)" % (max(esc_vs), bat_v_fc) if edt_suspect else ""
        out.append(check(G, "ESCs (BDShot)", lvl, "%d/4 online, temp %s C, fail %d%s" % (online_n, t_str, fail_n, note)))
    att = fc.last.get("ATTITUDE")
    if att is not None:
        r, pi = math.degrees(att.roll), math.degrees(att.pitch)
        lvl = OK if max(abs(r), abs(pi)) < 5 else WARN
        out.append(check(G, "Level on the ground", lvl, "roll %+.1f, pitch %+.1f deg" % (r, pi)))
    rng = fc.last.get("_rng", [])
    if rng:
        d = sorted(rng)[len(rng) // 2]
        out.append(check(G, "Rangefinder (PB04)", OK if 12 <= d <= 35 else WARN,
                         "%d cm on the ground (standing reads ~20 cm), %d samples" % (d, len(rng))))
    else:
        out.append(check(G, "Rangefinder (PB04)", FAIL, "no DISTANCE_SENSOR: pb04 driver / SENS_PB04_CFG"))
    fq = fc.last.get("_flowq", [])
    if fq:
        out.append(check(G, "Optical flow (PB04)", OK if max(fq) > 0 else WARN, "quality max %d over %d samples" % (max(fq), len(fq))))
    else:
        out.append(check(G, "Optical flow (PB04)", WARN, "no OPTICAL_FLOW_RAD on this link"))
    es = fc.last.get("ESTIMATOR_STATUS")
    if es is not None:
        f = es.flags
        miss = [n for n, b in (("attitude", L.ESTIMATOR_ATTITUDE), ("horizontal velocity", L.ESTIMATOR_VELOCITY_HORIZ),
                               ("vertical velocity", L.ESTIMATOR_VELOCITY_VERT), ("relative position", L.ESTIMATOR_POS_HORIZ_REL))
                if not f & b]
        lvl = FAIL if (f & L.ESTIMATOR_ACCEL_ERROR or not f & L.ESTIMATOR_ATTITUDE) else (WARN if miss else OK)
        out.append(check(G, "EKF2 solution", lvl, "attitude, velocity, position OK" if not miss else
                         "missing: %s (VIO not fused yet?)" % ", ".join(miss)))
    rc = fc.last.get("RC_CHANNELS")
    ks = p.get("RC_MAP_KILL_SW")
    if rc is None or rc.chancount == 0:
        out.append(check(G, "RC link", FAIL, "no RC channels: transmitter on? ELRS bound?"))
    else:
        out.append(check(G, "RC link", OK, "%d channels, rssi %s" % (rc.chancount, rc.rssi)))
        if ks:
            raw = getattr(rc, "chan%d_raw" % int(ks), 0)
            th = p.get("RC_KILLSWITCH_TH") or 0.75
            norm = (raw - 1500) / 500.0
            on = norm > th if th >= 0 else norm < th
            out.append(check(G, "Kill switch (ch%d)" % ks, FAIL if on else OK, "%d us = %s" % (raw, "KILL ON" if on else "off")))
    for n, (want, lvl, why) in CRITICAL.items():
        got = p.get(n)
        if got is None:
            if n == "COM_MOT_TEST_EN" and px4_ver >= (1, 18):
                continue  # removed in PX4 v1.18 (actuator test always allowed when disarmed + safety off)
            out.append(check(G, "Param " + n, WARN, "could not read"))
        elif abs(float(got) - want) > 1e-4:
            out.append(check(G, "Param " + n, lvl, "%s, want %s: %s" % (got, want, why)))
    ev = p.get("EKF2_EV_CTRL")
    if ev is not None and int(ev) & 4:
        out.append(check(G, "EKF2_EV_CTRL", INFO, "%d: EV velocity = belly camera + OpenVINS fallback (log25; "
                         "log67 reset paths guarded in belly_vel.py & pos_supervisor.py). Off: ~/drone_ws/data/.belly_vel = 0 "
                         "or EKF2_EV_CTRL 9" % ev))
    prof = read_params_file(PROFILE)
    if prof:
        got = fc.params(list(prof))
        diff = ["%s %s->%s" % (k, fmt(got[k]), fmt(v)) for k, v in prof.items() if got.get(k) is None or abs(float(got[k]) - v) > 1e-4]
        out.append(check(G, "Profile %s" % os.path.basename(PROFILE), OK if not diff else WARN,
                         "all %d match" % len(prof) if not diff else "%d differ: %s" % (len(diff), "; ".join(diff)),
                         None if not diff else "apply_profile"))
    if p.get("CP_DIST") and p["CP_DIST"] > 0:
        out.append(check(G, "Collision prevention", INFO, "CP_DIST %.2f m: PX4 will not move sideways without "
                         "obstacle data (Jetson must run in flight mode)" % p["CP_DIST"]))
    fft_en = _num(p.get("IMU_GYRO_FFT_EN"))
    dnf_en = _num(p.get("IMU_GYRO_DNF_EN"))
    fft_off = (fft_en is not None and int(round(fft_en)) == 0)
    dnf_no_fft = (dnf_en is not None and not (int(round(dnf_en)) & 2))
    if fft_off or dnf_no_fft:
        out.append(check(G, "Param IMU_GYRO_FFT_EN", WARN,
                         "IMU_GYRO_FFT_EN=%s, IMU_GYRO_DNF_EN=%s: FFT dynamic notch OFF excites Tarot T810 "
                         "41-46 / 61-67 Hz frame modes (log19/20: 3.8x motor chatter, 4.2x ICM42688P vib for only "
                         "2.0%% CPU saved); keep IMU_GYRO_FFT_EN=1 and IMU_GYRO_DNF_EN=3 (or 2), and use SPI1 DMA "
                         "for FC CPU relief" % (p.get("IMU_GYRO_FFT_EN"), p.get("IMU_GYRO_DNF_EN"))))
    elif fft_en is not None and int(round(fft_en)) == 1 and dnf_en is not None and (int(round(dnf_en)) & 2):
        out.append(check(G, "Param IMU_GYRO_FFT_EN", INFO,
                         "1 + IMU_GYRO_DNF_EN=%d: FFT dynamic notch active for Tarot T810 41-46 / 61-67 Hz "
                         "frame modes (do NOT disable FFT; use SPI1 DMA for FC CPU relief)" % int(round(dnf_en))))
    if p.get("DSHOT_BIDIR_EDT") == 1 and p.get("BAT1_A_PER_V") is not None and abs(float(p["BAT1_A_PER_V"]) - 19.8) < 0.5:
        out.append(check(G, "Param BAT1_A_PER_V", WARN,
                         "19.8 (old ESC scale) with BDShot EDT ESC: log13 read 7 A vs ~21 A real (remaining %% inflated); "
                         "calibrate with clamp meter or use voltage-only battery params"))
    out.append(motor_test_check())
    save_usb_snapshot([c for c in out if c["name"].startswith(SNAP_PREFIXES)], p)
    return out


def motor_test_check():
    mt = last_motor_test()
    if mt is None:
        return check("fc", "Motor test (props off)", WARN, "never run: after log67's motor-1 loss, run it", "motortest")
    age_h = (time.time() - mt["t"]) / 3600.0
    lvl = FAIL if not mt["pass"] else (OK if age_h < 12 else WARN)
    return check("fc", "Motor test (props off)", lvl, "%s %.1f h ago: %s" % (
        "passed" if mt["pass"] else "FAILED", age_h, mt["summary"]), None if lvl == OK else "motortest")


# ---------------------------------------------------------------- FC over the Jetson's DDS link (field)
# On the drone the Kakute's USB-C is not on this laptop; its only link is TEL1 -> USB-TTL -> the Jetson's
# MicroXRCEAgent, which runs with VIO. vio_px4.py puts the FC topics in its state file ("fc"), bench_ctl
# serves it at /flight. Parameters cannot be read over DDS, so the parameter lines come from the last check
# with the FC on this laptop's USB (SNAP_FILE): params change only over USB (this tool or QGC).
SNAP_FILE = os.path.join(SESS_DIR, "last_fc_usb.json")
SNAP_PREFIXES = ("Param ", "EKF2_EV_CTRL", "Profile ")
SNAP_MAX_H = 48
NAV_STATES = {0: "Manual", 1: "Altitude", 2: "Position", 3: "Mission", 4: "Hold", 5: "Return", 10: "Acro",
              12: "Descend", 13: "Termination", 14: "Offboard", 15: "Stabilized", 17: "Takeoff", 18: "Land"}
# failsafe_flags that are normal on this drone (no GPS lock indoors, no GCS on MAVLink, no mission, no Remote ID)
FS_NORMAL = {"gcs_connection_lost", "home_position_invalid", "global_position_invalid",
             "global_position_invalid_relaxed", "auto_mission_missing", "offboard_control_signal_lost",
             "position_accuracy_low", "remote_id_unhealthy"}
FS_FAIL = {"fd_critical_failure", "fd_esc_arming_failure", "fd_imbalanced_prop", "fd_motor_failure",
           "battery_unhealthy", "attitude_invalid", "angular_velocity_invalid", "manual_control_signal_lost",
           "local_altitude_invalid"}


def save_usb_snapshot(checks, params):
    try:
        os.makedirs(SESS_DIR, exist_ok=True)
        with open(SNAP_FILE + ".tmp", "w") as f:
            json.dump({"t": time.time(), "checks": checks, "params": params}, f)
        os.replace(SNAP_FILE + ".tmp", SNAP_FILE)
    except (OSError, TypeError, ValueError):
        pass


BELLY_TURNED_DEG = 5.0


def belly_check(v, fl):
    """Belly-camera velocity (docs/vio-px4.md "Belly camera velocity"): tracker running, supervisor state."""
    G = "fc"
    b = (v or {}).get("belly") if isinstance(v, dict) else None
    tr = (fl or {}).get("belly_flow") if isinstance(fl, dict) else None
    tr = tr if isinstance(tr, dict) else {}
    if not isinstance(b, dict) or not b:
        return check(G, "Belly camera flow", WARN, "no belly state from pos_supervisor.py (old version on the Jetson, "
                     "or no belly_calib.json): the FC flies on PB04 + VIO/lidar only")
    trk = ""
    if tr:
        fps_v = _num(tr.get("fps"), 0.0)
        trk_v = _num(tr.get("tracked"), 0.0)
        nin_v = _num(tr.get("nin_med"), 0.0)
        trk = ", tracker %.0f fps, %.0f %% tracked, %.0f inliers" % (fps_v, 100.0 * trk_v, nin_v)
    if not b.get("on"):
        return check(G, "Belly camera flow", INFO, "OFF (~/drone_ws/data/.belly_vel = 0)%s" % trk)
    why = str(b.get("why") or "")
    if tr and (_age(tr, 0.0) > 3 or _num(tr.get("fps"), 0.0) < 8):
        return check(G, "Belly camera flow", WARN, "tracker not running (belly_cam.sh BELLY_FLOW=1?)%s" % trk)
    # The camera sits on four O-rings. It was steady to about 0.5 deg over five VIO starts, but nobody would notice it turning: the velocity
    # learns the angle (cal_deg, slowly, over several flights since the VIO start), the printed sheets use the file as it is.
    turned = _num(b.get("cal_deg"), 0.0)
    if abs(turned) > BELLY_TURNED_DEG:
        return check(G, "Belly camera flow", WARN, "camera turned %+.0f deg or more from belly_calib.json: look at its O-ring mount. Sheets A and B are "
                     "read turned by that much (real/laptop/analysis/belly_angle.py)%s" % (turned, trk))
    sent_n = int(_num(b.get("sent"), 0))
    if why == "ok" or why.startswith("ok ") or why.startswith("height"):
        return check(G, "Belly camera flow", OK, "%s (sends above 0.12 m), %d sent%s" % (
            "sending" if why.startswith("ok") else "waiting: " + why, sent_n, trk))
    return check(G, "Belly camera flow", WARN, "%s%s" % (why or "inactive", trk))


def esc_dds_check(fc):
    """Live ESC telemetry over DDS (requires PX4 v1.18 uxrce_esc_status patch).
    Cross-checks AM32 EDT ADC/VREF drift (edt_suspect) so drifted readings show INFO, never false FAIL."""
    G = "fc"
    esc = (fc or {}).get("esc") if isinstance(fc, dict) else None
    if not isinstance(esc, dict) or not esc or _age(esc, 99.0) > 5.0:
        return check(G, "ESCs (DDS)", INFO,
                     "no /fmu/out/esc_status over DDS (stock PX4 v1.18 omits it; see uxrce_esc_status_v1.18.0.patch)")
    temps = esc.get("temps_c") if isinstance(esc.get("temps_c"), (list, tuple)) else []
    t_str = "/".join(("%.0f" % tv) if tv is not None else "-" for tv in (_num(t) for t in temps[:4])) or "?"
    raw_mc = esc.get("max_c")
    max_c = _num(raw_mc)
    if esc.get("edt_suspect"):
        ratio = _num(esc.get("edt_v_ratio"))
        r_s = (" (ESC/FC V %.2fx)" % ratio) if ratio is not None else ""
        return check(G, "ESCs (DDS)", INFO,
                     "AM32 EDT drift suspect%s: raw %s C unreliable (AM32 Issue #376)" % (r_s, t_str))
    if max_c is None:
        online_m = int(_num(esc.get("online"), 0))
        if raw_mc is not None:
            return check(G, "ESCs (DDS)", WARN, "online mask 0x%x, non-finite temperature telemetry (%r)" % (online_m, raw_mc))
        return check(G, "ESCs (DDS)", INFO, "online mask 0x%x, no temperature telemetry" % online_m)
    lvl = FAIL if max_c >= 100.0 else (WARN if max_c >= 90.0 else OK)
    return check(G, "ESCs (DDS)", lvl, "temp %s C (max %.0f C)" % (t_str, max_c))


def offboard_dds_check(fl):
    """Autonomy / Offboard executive status from /dev/shm/drone_vio/.offboard.json (if running)."""
    ob = (fl or {}).get("offboard") if isinstance(fl, dict) else None
    if not isinstance(ob, dict) or not ob or _age(ob, 99.0) > 3.0:
        return check("jetson", "Offboard / Autonomy", INFO, "offboard_node not running (manual flight only)")
    st = str(ob.get("state") or "?")
    dry = " [DRY-RUN]" if ob.get("dry_run") else ""
    rdy = ob.get("ready") if isinstance(ob.get("ready"), dict) else {}
    fails = rdy.get("failures") if isinstance(rdy.get("failures"), (list, tuple)) else []
    if st == "FAULT":
        return check("jetson", "Offboard / Autonomy", WARN, "%s%s: %s" % (st, dry, ob.get("last_reason") or "fault"))
    if rdy.get("ok"):
        return check("jetson", "Offboard / Autonomy", OK, "%s%s, ready" % (st, dry))
    return check("jetson", "Offboard / Autonomy", INFO, "%s%s, waiting: %s" % (
        st, dry, ", ".join(str(x) for x in fails) or "preconditions"))


def usb_snapshot_checks():
    G = "fc"
    try:
        with open(SNAP_FILE) as fh:
            snap = json.load(fh)
    except (OSError, ValueError):
        return [check(G, "FC parameters", WARN, "never checked over USB on this laptop: plug the Kakute's USB-C "
                      "in once (bench) and Run checks")]
    age_h = (time.time() - snap["t"]) / 3600.0
    when = "USB check %.1f h ago" % age_h
    out = [check(G, "FC parameters", OK if age_h < SNAP_MAX_H else WARN, "from the last %s (DDS cannot read them)%s" % (
        when, "" if age_h < SNAP_MAX_H else ": re-check over USB"))]
    bad = [c for c in snap.get("checks", []) if c["level"] != OK]
    for c in bad:
        out.append(check(G, c["name"], c["level"], "%s (%s)" % (c["detail"], when), c.get("fix")))
    if not bad:
        out[0]["detail"] = "critical params + profile matched at the last %s (DDS cannot read them)" % when
    return out


def cell_level(per):
    """Level for V per cell. Above 4.3 V the cell count is wrong (4S read as 3S: 3.6 V/cell, empty, shows as 4.8)."""
    return FAIL if per > 4.3 or per < 3.7 else (OK if per >= 3.85 else WARN)


DDS_MAX_AGE = 5.0  # s; the slowest of these comes at about 1 Hz


def fc_dds_checks():
    G = "fc"
    fl, _ = http_get("/flight")
    fl = fl if isinstance(fl, dict) else {}
    v = fl.get("vio_px4") if isinstance(fl.get("vio_px4"), dict) else {}
    fc = v.get("fc") if isinstance(v.get("fc"), dict) else {}
    out = []
    if not fl.get("running") or not v or _age(v, 1e9) > 5:  # age: Jetson clock vs Jetson clock
        out.append(check(G, "FC link (DDS via the Jetson)", INFO, "read once VIO runs: drone still, Start VIO, "
                         "then Run checks again (the FC's USB-C is not on this laptop)"))
        return out + usb_snapshot_checks() + [motor_test_check()]
    st = fc.get("status") if isinstance(fc.get("status"), dict) else None
    st_age = _age(st, 99.0) if st else 99.0
    if not st or st_age > 3:
        out.append(check(G, "FC link (DDS via the Jetson)", FAIL, "VIO runs but no vehicle_status from the FC%s: "
                         "uXRCE-DDS session line above; FC powered?" % (
                             "" if not st else " for %.0f s" % st_age)))
        return out + usb_snapshot_checks() + [motor_test_check()]
    out.append(check(G, "FC link (DDS via the Jetson)", OK, "vehicle_status %.1f s old%s" % (
        st_age, ", FC USB connected (CBRK_USB_CHK)" if st.get("usb_connected") else "")))
    armed = st.get("arming_state") == 2
    out.append(check(G, "FC disarmed", FAIL if armed else OK, "armed!" if armed else "disarmed"))
    nav = st.get("nav_state")
    out.append(check(G, "Flight mode", OK if nav == 2 else WARN, "%s%s" % (
        NAV_STATES.get(nav, str(nav)), "" if nav == 2 else " (take off in Position)")))
    # Each of these comes on its own topic: one that never came or stopped must be red, not missing from the list or
    # green with its last value
    for key, nm in (("failsafe", "FC failsafe flags"), ("battery", "Battery"), ("rng", "Rangefinder (PB04)"),
                    ("ekf", "EKF2 solution")):
        d = fc.get(key) if isinstance(fc.get(key), dict) else None
        if not d or _age(d) > DDS_MAX_AGE:
            fc = dict(fc, **{key: None})
            out.append(check(G, nm, FAIL, "nothing from the FC%s" % (" for %.0f s" % _age(d) if d and _age(d) < 99 else "")))
    fs = fc.get("failsafe") if isinstance(fc.get("failsafe"), dict) else None
    fs_set = [f for f in ((fs or {}).get("set") or []) if isinstance(f, str) and not f.startswith("mode_req_")]
    odd = [f for f in fs_set if f not in FS_NORMAL]
    if st.get("pre_flight_checks_pass"):
        out.append(check(G, "PX4 pre-arm checks", OK, "pass"))
    else:
        out.append(check(G, "PX4 pre-arm checks", FAIL, "FAIL%s" % (
            (": failsafe flags " + ", ".join(odd)) if odd else
            " (reasons: the other FAIL lines below; QGC lists all)")))
    if fs is not None:
        lvl = FAIL if any(f in FS_FAIL for f in odd) else (WARN if odd else OK)
        out.append(check(G, "FC failsafe flags", lvl, ", ".join(odd) if odd else "none%s" % (
            " (normal here: %s)" % ", ".join(f for f in fs_set) if fs_set else "")))
    bat = fc.get("battery") if isinstance(fc.get("battery"), dict) else None
    bat_v = _num(bat.get("voltage_v")) if bat else None
    if bat is None:
        pass  # said above
    elif not bat.get("connected") or bat_v is None or bat_v <= 0.0:
        out.append(check(G, "Battery", FAIL, "no battery voltage (flight battery not connected?)"))
    else:
        cells = max(1, int(_num(bat.get("cell_count"), 4)))
        per = bat_v / cells
        lvl = cell_level(per)
        rem = _num(bat.get("remaining"))
        cur_d = _num(bat.get("current_filt_a"))
        if cur_d is None:
            cur_d = _num(bat.get("current_a"))
        out.append(check(G, "Battery", lvl, "%.2f V = %.2f V/cell (%dS), %.2f A%s%s" % (
            bat_v, per, cells, cur_d if cur_d is not None else float("nan"),
            ", %.0f %%" % (rem * 100) if rem is not None and rem >= 0 else "",
            " (above 4.3 V/cell: BAT1_N_CELLS wrong?)" if per > 4.3 else "")))
    att = v.get("att_deg")
    if isinstance(att, (list, tuple)) and len(att) >= 2:
        ar, ap_ = _num(att[0]), _num(att[1])
        if ar is not None and ap_ is not None:
            out.append(check(G, "Level on the ground", OK if max(abs(ar), abs(ap_)) < 5 else WARN,
                             "roll %+.1f, pitch %+.1f deg" % (ar, ap_)))
    ekf = fc.get("ekf") if isinstance(fc.get("ekf"), dict) else {}
    rng = fc.get("rng") if isinstance(fc.get("rng"), dict) else {}
    if rng:
        db_val = _num(rng.get("dist_bottom"))
        ok_r = (bool(rng.get("dist_bottom_valid")) and db_val is not None
                and ekf.get("cs_rng_hgt", True) is not False and not ekf.get("cs_rng_fault"))
        db_s = "%.2f m" % db_val if db_val is not None else "nan"
        out.append(check(G, "Rangefinder (PB04)", OK if ok_r else WARN, "EKF distance to ground %s, %s%s" % (
            db_s, "valid" if rng.get("dist_bottom_valid") else "NOT valid",
            ", fault" if ekf.get("cs_rng_fault") or ekf.get("cs_rng_stuck") else "")))
    if ekf:
        faults = [n for n in ("cs_baro_fault", "cs_rng_fault", "cs_rng_stuck", "fs_bad_acc_vertical",
                              "fs_bad_acc_clipping") if ekf.get(n)]
        vel_src = v.get("vel_src")
        ev_vel_lbl = "VIO vel" if vel_src == "vio" else ("zero vel" if vel_src == "zero" else "belly vel")
        aid = [n for n, k in (("VIO pos", "cs_ev_pos"), ("VIO yaw", "cs_ev_yaw"), (ev_vel_lbl, "cs_ev_vel"),
                              ("flow", "cs_opt_flow"), ("range hgt", "cs_rng_hgt"), ("baro hgt", "cs_baro_hgt"))
               if ekf.get(k)]
        # no compass on this drone: yaw aligns from VIO yaw, so before VIO is fused only tilt must be aligned
        tilt, yaw = ekf.get("cs_tilt_align"), ekf.get("cs_yaw_align")
        lvl = FAIL if faults or not tilt else (OK if ekf.get("cs_ev_pos") and yaw else WARN)
        pois_s = "; EKF vel suspect" if v.get("ekf_vel_suspect") else ""
        out.append(check(G, "EKF2 solution", lvl, "%s; fusing %s%s%s" % (
            "tilt + yaw aligned" if tilt and yaw else ("tilt NOT aligned" if not tilt else "yaw not aligned (waits for VIO yaw)"),
            ", ".join(aid) or "nothing",
            ("; faults " + ", ".join(faults)) if faults else ("" if ekf.get("cs_ev_pos") else
                                                             " (no VIO position yet: OpenVINS initialised? quality >= 50?)"),
            pois_s)))
        is_sup = v.get("source") is not None
        if ekf.get("cs_ev_vel") and not v.get("belly") and vel_src not in ("vio", "zero") and not is_sup:
            out.append(check(G, "EKF2_EV_CTRL", FAIL, "EKF fuses EV velocity but pos_supervisor sends no belly "
                             "velocity: an old VIO publisher? (log67 crash trigger)", "apply_profile"))
    out.append(belly_check(v, fl))
    out.append(esc_dds_check(fc))
    out.append(offboard_dds_check(fl))
    rc = fc.get("rc") if isinstance(fc.get("rc"), dict) else None
    rc_age = _age(rc, 99.0) if rc else 99.0
    if not rc or rc_age > 1.5 or not rc.get("valid"):
        out.append(check(G, "RC link", FAIL, "no manual_control_setpoint%s: transmitter on? ELRS bound?" % (
            "" if not rc else " for %.0f s" % rc_age)))
    else:
        thr_v = _num(rc.get("throttle"), 0.0)
        out.append(check(G, "RC link", OK, "sticks arriving (source %s), throttle %+.2f" % (
            rc.get("data_source"), thr_v)))
    out.append(check(G, "Kill switch", INFO, "not on the DDS link: flip it once and check QGC / the motors stay off"))
    return out + usb_snapshot_checks() + [motor_test_check()]


def fmt(v):
    return "-" if v is None else ("%g" % v)


def read_params_file(path):
    out = {}
    try:
        with open(path) as fh:
            for line in fh:
                if line.startswith("#") or not line.strip():
                    continue
                p = line.split()
                if len(p) >= 4:
                    out[p[2]] = float(p[3])
    except OSError:
        return {}
    return out


def last_motor_test():
    files = sorted(glob.glob(os.path.join(SESS_DIR, "*", "motor_test_*.json")), key=os.path.getmtime)
    for f in reversed(files):
        try:
            with open(f) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            continue
    return None


def run_all(fc_on=True, log=None, fc=None):
    res = []
    for group, name, fn in (("link", "Laptop checks", laptop_checks), ("jetson", "Jetson checks", jetson_checks)):
        try:
            res += fn()
        except Exception as e:  # noqa: BLE001 - one broken group must not hide the others
            res.append(check(group, name, FAIL, error_text(e)))
    if fc_on and (fc is not None or Fc.find_port()):
        own = fc is None
        try:
            if own:
                fc = Fc()
            res += fc_checks(fc, log)
        except Exception as e:  # noqa: BLE001
            # RuntimeError is our own message (not found, no heartbeat); anything else needs the place it happened
            # FAIL, not WARN (2026-12-24): none of the FC checks ran, so the verdict must not be READY. Untick "include FC" to leave it out.
            res.append(check("fc", "FC link", FAIL, "%s (USB)" % e if isinstance(e, RuntimeError) else "USB: " + error_text(e)))
        finally:
            if own and fc is not None:
                fc.close()
    elif fc_on:  # field: FC on the drone, reached only through the Jetson
        try:
            res += fc_dds_checks()
        except Exception as e:  # noqa: BLE001
            res.append(check("fc", "FC checks", FAIL, error_text(e)))
        if log:
            log.write("fc_dds", ((http_get("/flight")[0] or {}).get("vio_px4") or {}).get("fc"))
    if log:
        log.write("checks", res)
    return res


# ---------------------------------------------------------------- fixes
def in_terminal(cmd, title):
    """sudo steps need a password: run them in a terminal window (CLAUDE.md: never work around sudo)."""
    full = "%s; echo; read -r -p 'Done. Press Enter to close' _" % cmd
    subprocess.Popen(["gnome-terminal", "--title", title, "--", "bash", "-c", full])
    return True, "opened a terminal: %s" % cmd


def fix_sync():
    st, _ = http_get("/status")
    if st and (st.get("rec") or {}).get("active"):
        return False, "a recording is running on the Jetson: stop it first"
    p = subprocess.run([os.path.join(REPO, "real", "jetson", "sync.sh")], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, universal_newlines=True, timeout=600,
                       env=dict(os.environ, JETSON_HOST=ssh_args()[-1], JETSON_SSH_OPTS=" ".join(ssh_args()[:-1])))
    if p.returncode != 0:
        return False, "sync.sh failed (exit code %d):\n%s" % (p.returncode, p.stdout.strip())
    # bench-ctl.service has Restart=always (3 s): killing it as the user loads the new bench_ctl.py.
    # Its MainPID only: `pgrep -f bench_ctl.py` also matches the VIO container's `docker run` (vio_bench.sh's
    # inline script names bench_ctl.py in a comment) and stopped a running VIO (2026-12-03).
    # The belly tracker (the python process only) comes back by itself too, 2 s later, from the loop in belly_cam.sh.
    ssh("p=$(systemctl show -p MainPID --value bench-ctl); [ \"$p\" -gt 0 ] && kill $p; "
        "pgrep -f '^[^ ]*python3 [^ ]*[b]elly_flow[.]py' | xargs -r kill")
    for _ in range(20):
        time.sleep(1)
        if http_get("/status", timeout=2)[0] is not None:
            break
    return True, "synced; bench_ctl and the belly tracker restarted. A running VIO keeps the old scripts until Start VIO."


def fix_apply_profile(log=None):
    """Dump all FC params to real/params/fc_backup first, then apply PROFILE (values that differ only)."""
    import io
    import contextlib
    import px4_params
    fc = Fc()
    try:
        if fc.m.armed:
            return False, "FC is armed"
        av = fc.autopilot_version(timeout=1.0)
        out = os.path.join(REPO, "real", "params", "fc_backup", _backup_filename(av))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                px4_params.dump(fc.m, out)
            except SystemExit as e:
                return False, "backup incomplete (%s): nothing applied" % e
            try:
                px4_params.apply(fc.m, PROFILE, False)
            except SystemExit as e:
                print("apply: %s" % e)
        if log:
            log.write("apply_profile", {"backup": out, "output": buf.getvalue()})
        return True, "backup %s; applied %s:\n%s" % (os.path.relpath(out, REPO), os.path.basename(PROFILE),
                                                     buf.getvalue().strip())
    finally:
        fc.close()


def fix_close_settings(log=None):
    pids = gnome_settings_pids()
    if not pids:
        return True, "gnome-control-center is already closed"
    for pid in pids:
        try:
            os.kill(pid, 15)
        except OSError:
            pass
    return True, "closed gnome-control-center (pid %s) — Wi-Fi background scanning stopped" % ", ".join(str(p) for p in pids)


# D430 projector on every other frame (rs_ir_pub.py --alternate, active depth); the console's "dots"
# default too. On since 2026-12-03 (docs/flight-console.md).
VIO_ALTERNATE = True

FIXES = {
    "close_settings": ("Close GNOME Settings (stops 62-channel Wi-Fi scans every 15 s)", fix_close_settings),
    "wfb_gs": ("Start the laptop radio end (sudo)", lambda log=None: in_terminal(
        "sudo %s start" % os.path.join(REPO, "real/laptop/wfb_gs.sh"), "wfb-ng laptop end")),
    # wifi_ap.sh join: join the Jetson's 5 GHz AP DroneJetson5G only (never start a laptop DroneLink5G hotspot)
    "wifi_ap": ("Join the Jetson's 5 GHz AP (DroneJetson5G)", lambda log=None: in_terminal(
        "%s join" % os.path.join(REPO, "real/laptop/wifi_ap.sh"),
        "5 GHz Wi-Fi (DroneJetson5G)")),
    "jetson_services": ("Start Jetson services (sudo on the Jetson)", lambda log=None: in_terminal(
        "ssh -t jetson 'sudo systemctl start wfb-link belly-cam bench-ctl'", "Jetson services")),
    "jetson_clock": ("Set the Jetson clock + services (field_start.sh)", lambda log=None: in_terminal(
        os.path.join(REPO, "real/laptop/field_start.sh") + " --no-gui", "Jetson clock")),
    "sync": ("Copy this repo's Jetson scripts (sync.sh) + restart bench_ctl", lambda log=None: fix_sync()),
    "start_vio": ("Start VIO in flight mode (--px4 --lidar, auto-map)", lambda log=None: (lambda r: (r.get("ok"), r.get("msg")))(
        http_post("/apply", {"mode": "flight", "lidar": True, "lidar_map": "auto", "exposure": 0, "gain": 160,
                             "depth": True, "alternate": VIO_ALTERNATE}))),
    "apply_profile": ("Back up FC params, then apply " + os.path.basename(PROFILE), fix_apply_profile),
    "motortest": ("Motor test (props OFF): flight_console.py or `preflight.py motortest`",
                  lambda log=None: (False, "run it from the console's Motor test button or `preflight.py motortest` (props off)")),
}


# ---------------------------------------------------------------- motor test
def evaluate_motor_test_results(res, accepted_val=0):
    """Evaluate per-motor results from motor_test().
    When BDShot eRPM is present on all motors, gate pass on ok_ack + healthy symmetric RPM (>= 500, within
    +-25% of median) without failing on unloaded current delta_a (which swings negative on a shared Jetson
    battery rail or uncalibrated BAT1_A_PER_V — seen 2026-12-16 on patched AM32 ESCs: M1 3600 rpm -4.52 A).
    When eRPM is absent (non-BDShot ESCs), fall back to requiring delta_a >= 0.08 A."""
    rpm_vals = [r["rpm"] for r in res if r.get("rpm") is not None]
    has_rpm = len(rpm_vals) == len(res) and len(res) > 0
    med_all = sorted(rpm_vals)[len(rpm_vals) // 2] if has_rpm else 0
    for r in res:
        ok_ack = bool(r.get("ok_ack")) if "ok_ack" in r else (
            bool(r.get("ack")) and all(a == accepted_val for a in r["ack"]))
        if has_rpm:
            rpm_ok = r["rpm"] >= 500 and abs(r["rpm"] - med_all) <= max(250, 0.25 * med_all)
            r["rpm_ok"] = rpm_ok
            r["pass"] = bool(ok_ack and rpm_ok)
        else:
            d = r.get("delta_a")
            d_ok = (d is not None and math.isfinite(d) and d >= 0.08)
            r["pass"] = bool(ok_ack and d_ok)
        r.pop("ok_ack", None)

    passed = all(r["pass"] for r in res)

    def _tag(r):
        if r["pass"]:
            return ""
        if not r.get("ack"):
            return " BAD(no ack)"
        if any(a != accepted_val for a in r["ack"]):
            return " BAD(ack=%s)" % r["ack"][0]
        if has_rpm and not r.get("rpm_ok", True):
            return " BAD(rpm)"
        return " BAD"

    def _fmt(r):
        d = r.get("delta_a")
        d_s = ("%+.2f A" % d) if (d is not None and math.isfinite(d)) else "? A"
        if r.get("rpm") is not None:
            t_s = (", %.0fC" % r["temp_c"]) if r.get("temp_c") is not None else ""
            return "M%d %d rpm (%s%s)%s" % (r["motor"], r["rpm"], d_s, t_s, _tag(r))
        return "M%d %s%s" % (r["motor"], d_s, _tag(r))

    summary = ", ".join(_fmt(r) for r in res)
    return passed, summary


def motor_test(fc, log_dir, say=print, value=0.15, secs=2.0):
    """Props OFF. Spins motor 1..4 one at a time with MAV_CMD_ACTUATOR_TEST and measures eRPM (BDShot)
    and battery current rise. When all 4 ESCs report eRPM, pass requires accepted ACK + symmetric RPM
    (>= 500, +-25%); otherwise falls back to >= 0.08 A current rise over the 1 s idle baseline."""
    L = fc.mavutil.mavlink
    if fc.m.armed:
        return {"pass": False, "summary": "FC armed"}
    fc.request_rates()
    res = []

    def _drain():
        # Flush buffered MAVLink packets so previous motor/Jetson spikes do not bias the 1 s baseline
        while fc.m.recv_match(blocking=False) is not None:
            pass

    def current(secs_):
        vals = []
        t_end = time.time() + secs_
        while time.time() < t_end:
            m = fc.m.recv_match(type="BATTERY_STATUS", blocking=True, timeout=0.3)
            if m is not None and m.current_battery >= 0:
                vals.append(m.current_battery / 100.0)
        return sorted(vals)[len(vals) // 2] if vals else float("nan")

    for i in range(4):
        _drain()
        base = current(1.0)
        say("motor %d" % (i + 1))
        acks = []
        t_end = time.time() + secs
        vals = []
        rpms = []
        temp_c = None
        fn = 1101 + i  # MAV_CMD_ACTUATOR_TEST param5: 1000 + PX4 ActuatorTest::FUNCTION_MOTOR1 (101) + i
        while time.time() < t_end:
            # re-sent every 0.5 s with a 1 s timeout: if this tool dies the motor stops by itself
            fc.m.mav.command_long_send(fc.m.target_system, 1, L.MAV_CMD_ACTUATOR_TEST, 0,
                                       value, 1.0, 0, 0, fn, 0, 0)
            t_send = time.time()
            while time.time() - t_send < 0.5:
                m = fc.m.recv_match(blocking=True, timeout=0.2)
                if m is None:
                    continue
                mt = m.get_type()
                settled = (time.time() - (t_end - secs)) > 0.6
                if mt == "COMMAND_ACK" and m.command == L.MAV_CMD_ACTUATOR_TEST:
                    acks.append(m.result)
                elif mt == "BATTERY_STATUS" and settled and m.current_battery >= 0:
                    vals.append(m.current_battery / 100.0)
                else:
                    et, ed = _decode_esc_msg(m)
                    if et == "ESC_STATUS" and ed["index"] == 0 and settled:
                        rpms.append(abs(ed["rpm"][i]))
                    elif et == "ESC_INFO" and ed["index"] == 0 and ed["temp_c"][i] is not None and ed["temp_c"][i] > 0:
                        temp_c = ed["temp_c"][i]
        fc.m.mav.command_long_send(fc.m.target_system, 1, L.MAV_CMD_ACTUATOR_TEST, 0, float("nan"), 0, 0, 0, fn, 0, 0)
        on = sorted(vals)[len(vals) // 2] if vals else float("nan")
        d = on - base
        rpm_med = int(sorted(rpms)[len(rpms) // 2]) if rpms else None
        ok_ack = bool(acks) and all(a == L.MAV_RESULT_ACCEPTED for a in acks)
        res.append({"motor": i + 1,
                    "base_a": round(base, 3) if math.isfinite(base) else None,
                    "on_a": round(on, 3) if math.isfinite(on) else None,
                    "delta_a": round(d, 3) if math.isfinite(d) else float("nan"),
                    "rpm": rpm_med, "temp_c": temp_c, "ack": acks[:3], "ok_ack": ok_ack})
        time.sleep(0.8)

    passed, summary = evaluate_motor_test_results(res, accepted_val=L.MAV_RESULT_ACCEPTED)
    out = {"t": time.time(), "pass": passed, "summary": summary, "value": value, "motors": res}
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "motor_test_%s.json" % time.strftime("%H%M%S")), "w") as fp:
        json.dump(out, fp, indent=1)
    return out


# ---------------------------------------------------------------- FC log download
def fc_log_entries(fc):
    """{id: LOG_ENTRY} of the logs on the FC. The highest id is not the newest log: fc_logs.py finds them by path."""
    m = fc.m
    m.mav.log_request_list_send(m.target_system, 1, 0, 0xFFFF)
    entries = {}
    t_end = time.time() + 5
    while time.time() < t_end:
        e = m.recv_match(type="LOG_ENTRY", blocking=True, timeout=0.5)
        if e is None:
            continue
        entries[e.id] = e
        t_end = time.time() + 1.0
        if e.num_logs and len(entries) >= e.num_logs:
            break
    return entries


def fc_log_download(fc, log_id=None, out_dir=None, progress=print, name=None):
    """LOG_REQUEST_LIST / LOG_REQUEST_DATA over the FC's USB (~250 KB/s). name: file name to save as."""
    m = fc.m
    out_dir = out_dir or os.path.join(REPO, "data_bench", "fclog")
    os.makedirs(out_dir, exist_ok=True)
    entries = fc_log_entries(fc)
    if not entries:
        return None, "no logs on the FC"
    lid = log_id if log_id is not None else max(entries)
    if lid not in entries:
        return None, "log %d not on the FC (have %s)" % (lid, sorted(entries))
    size = entries[lid].size
    buf = bytearray(size)
    have = bytearray(size)  # 1 per byte received (simple; logs are < 200 MB)
    got = 0
    path = os.path.join(out_dir, name or "log%d_%s.ulg" % (lid, time.strftime("%Y%m%d_%H%M%S",
                                                                        time.localtime(entries[lid].time_utc or time.time()))))
    ofs = 0
    t0 = time.time()
    while got < size:
        # next gap
        while ofs < size and have[ofs]:
            ofs += 1
        if ofs >= size:
            ofs = have.find(0)
            if ofs < 0:
                break
        m.mav.log_request_data_send(m.target_system, 1, lid, ofs, min(size - ofs, 512 * 1024))
        idle = time.time()
        while time.time() - idle < 0.6:
            d = m.recv_match(type="LOG_DATA", blocking=True, timeout=0.3)
            if d is None or d.id != lid:
                continue
            idle = time.time()
            n = min(d.count, size - d.ofs)
            if n <= 0:
                continue
            if not have[d.ofs]:
                got += sum(1 for j in range(d.ofs, d.ofs + n) if not have[j])
                buf[d.ofs:d.ofs + n] = bytes(d.data[:n])
                have[d.ofs:d.ofs + n] = b"\x01" * n
            if d.ofs + n >= ofs + min(size - ofs, 512 * 1024):
                break
        progress("log %d: %.1f / %.1f MB (%.0f KB/s)" % (lid, got / 1e6, size / 1e6, got / 1e3 / max(time.time() - t0, 1e-3)))
    m.mav.log_request_end_send(m.target_system, 1)
    with open(path, "wb") as f:
        f.write(buf)
    return path, "log %d, %.1f MB in %.0f s" % (lid, size / 1e6, time.time() - t0)


# ---------------------------------------------------------------- CLI
COL = {OK: "\033[32m OK \033[0m", WARN: "\033[33mWARN\033[0m", FAIL: "\033[31mFAIL\033[0m", INFO: "\033[36mINFO\033[0m"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="check", choices=["check", "motortest", "fclog"])
    ap.add_argument("--no-fc", action="store_true")
    ap.add_argument("--fix", choices=sorted(FIXES))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--id", type=int, default=None, help="fclog: log id (default newest)")
    a = ap.parse_args()
    log = SessionLog()
    if a.fix:
        ok, msg = FIXES[a.fix][1](log=log)
        log.write("fix", {"name": a.fix, "ok": ok, "msg": msg})
        print(("OK  " if ok else "FAILED  ") + str(msg))
        return 0 if ok else 1
    if a.cmd == "motortest":
        r = input("Motor test spins each motor at %d %% for 2 s. PROPS OFF? Type yes: " % 15)
        if r.strip().lower() != "yes":
            print("not run")
            return 1
        fc = Fc()
        try:
            res = motor_test(fc, log.dir)
        finally:
            fc.close()
        print(("PASS  " if res["pass"] else "FAIL  ") + res["summary"])
        return 0 if res["pass"] else 1
    if a.cmd == "fclog":
        fc = Fc()
        try:
            path, msg = fc_log_download(fc, a.id, progress=lambda s: print("\r" + s, end="", flush=True))
        finally:
            fc.close()
        print("\n" + msg + ("  -> " + path if path else ""))
        return 0 if path else 1
    res = run_all(fc_on=not a.no_fc, log=log)
    if a.json:
        print(json.dumps(res, indent=1))
    else:
        grp = None
        for c in res:
            if c["group"] != grp:
                grp = c["group"]
                print("\n== %s" % GROUP_NAME.get(grp, grp))
            print("  %s  %-34s %s%s" % (COL[c["level"]], c["name"], c["detail"], ("   [fix: %s]" % c["fix"]) if c["fix"] else ""))
        nf = sum(c["level"] == FAIL for c in res)
        nw = sum(c["level"] == WARN for c in res)
        if nf or nw:
            print("\n== What to do")
        for i in problems_first(res)[:nf + nw]:
            head, todo = explain(res[i])
            print("  %s  %s\n        %s" % (COL[res[i]["level"]], head, re.sub("[Pp]ress Fix:", "--fix %s" % res[i]["fix"], todo)))
        path = save_report(log.dir, res)
        print("\n%s: %d FAIL, %d WARN  (full text %s)" % ("NOT READY" if nf else "READY", nf, nw,
                                                         os.path.relpath(path or log.dir, REPO)))
    return 1 if any(c["level"] == FAIL for c in res) else 0


if __name__ == "__main__":
    sys.exit(main())
