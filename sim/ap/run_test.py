#!/usr/bin/env python3
"""Closed-loop test of the ArduPilot drone's position hold + go-to, on simulated floors and light.

Everything that will fly is real here except the physics and the pictures:
  Gazebo (sim/ap/scenarios.py world, sim/models/ap_quad)  -- JSON lock-step --  ArduCopter SITL
      |  IR pair 15 Hz, FC IMU 200 Hz                            ^  ^ OPTICAL_FLOW + DISTANCE_SENSOR
      v                                                          |  |   100 Hz on SERIAL1
  sim/ap/sensor_noise.py (light, noise, blur, vibration)         |  sim/ap/mtf01_sim.py (flow from
      v                                                          |   the 48x48 floor camera)
  OpenVINS (sim/openvins_fc config) -> vio_mavlink.Bridge -> ODOMETRY on SERIAL0
  ArduCopter = 4.8.0 at 2959cdfa + our flow patch, real/params/ap_mtf01p_flow_uart1.param +
  ap_vio_flow.param (EKF3: VIO pos/vel + flow velocity + rangefinder height).

The flight (GUIDED, EKF origin set by us, yaw held at 90 deg = facing +x in Gazebo):
  hold1   20 s at (0, 0, 1.5 m)
  wp1-4   (N, E) = (0, 3) (3, 3) (3, 0) (0, 0), 12 s each, 1 m/s (WPNAV_SPEED 100)
          (3, 0) and (0, 0)... pass under the ceiling lamps of the shiny scenarios
  hold2   20 s back at (0, 0): what the whole 12 m loop left as error
Disturbance: --gust N of random force on the airframe (sim/ap/gust_plugin), always on.
  land
Scores (truth = Gazebo pose; positions in the EKF's NED frame, which starts at the boot point):
  hold*_wander   max / rms horizontal distance of the TRUE position from the hold point
  wpN_err        true distance from the target over the last 2 s of the leg
  wpN_overshoot  how far past the target the true position went
  ekf_err        |EKF - truth|, max over the flight (what the estimator believed vs reality)
  loop_err       hold2 mean true distance from (0, 0) = drift after the loop

  python3 sim/ap/run_test.py --scenario nominal [--flow avg|stock|fast] [--no-vio] [--instance 0]
         [--vib-acc 0.3 --vib-gyr 0.02] [--imu-div 1] [--lag 0.08] [--tag name] [--out logs/ap_scen]
         [--param NAME=VALUE ...]
Output: <out>/<tag>/{summary.json, track.csv, *.log}; last line "RESULT <tag> {...}".
Needs: ~/src/ardupilot_gazebo/build (ArduPilotPlugin), the SITL binaries in ~/src/ap_bins (docs/sim-ap.md),
ros2_ws with ov_msckf, ROS 2 Jazzy. Run from a ROS-sourced shell (scripts/env.sh); Gazebo itself
is started with the ROS paths stripped, like scripts/sim.sh.
"""
import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time

os.environ.setdefault("MAVLINK20", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))
import scenarios  # noqa: E402
import vio_mavlink as vm  # noqa: E402

AP = os.path.expanduser("~/src/ardupilot")
APGZ = os.path.expanduser("~/src/ardupilot_gazebo")
GUST_BUILD = os.path.expanduser("~/src/gust_build")  # sim/ap/gust_plugin, see docs/sim-ap.md
# SITL builds of 4.8.0 at 2959cdfa (~/src/ap_bins): "avg" = + flow_mav_average.patch (what the drone
# runs now), "fast" = + sim/ap/ekf3_flow_fast.patch (EKF3 takes flow every 20 ms, 23 ms windows)
SITL_BINS = {"avg": os.path.expanduser("~/src/ap_bins/arducopter_sitl_avg"),
             "fast": os.path.expanduser("~/src/ap_bins/arducopter_sitl_fast")}

# SITL-only settings on top of the drone's param files
SITL_PARAMS = {
    "AHRS_EKF_TYPE": 3,             # EKF3 flies the drone (SITL JSON would pick 10 = truth otherwise)
    "SIM_GPS1_ENABLE": 0, "GPS1_TYPE": 0,
    "ARMING_SKIPCHK": -1, "FS_EKF_ACTION": 0, "FS_THR_ENABLE": 0, "FS_GCS_ENABLE": 0,
    "SERIAL1_PROTOCOL": 2,          # MAVLink2 (TCP in SITL; the real port is 115200)
    "SERIAL2_PROTOCOL": 2,
    "FLOW_POS_X": -0.10, "RNGFND1_POS_X": -0.10, "FLOW_POS_Z": 0.06, "RNGFND1_POS_Z": 0.06,
    "RNGFND1_GNDCLR": 0.13,         # flow/ToF is 0.135 m above the floor on the ground
    "RNGFND1_MAX": 8,
    # 4.8 renamed WPNAV_SPEED (cm/s) etc. to WP_SPD (m/s): the old names are silently ignored
    "WP_SPD": 1.0, "WP_ACC": 1.0, "WP_SPD_UP": 0.5, "WP_SPD_DN": 0.5,
    "LOG_BACKEND_TYPE": 1, "LOG_DISARMED": 0,
    # the iris + copter.parm defaults limit-cycle in roll at 17 Hz (0.47 rad/s std on the IMU,
    # 2026-11-20); that shook VIO's IMU and made OpenVINS reject every MSCKF update. Lower roll
    # rate gains: 0.002 rad/s. A sim-airframe tune only, nothing to do with the real drone.
    "ATC_RAT_RLL_P": 0.09, "ATC_RAT_RLL_I": 0.09, "ATC_RAT_RLL_D": 0.002,
}
FLOW_MODES = {
    "stock": {"FLOW_OPTIONS": 0},  # EKF3 keeps 1 of every 5 samples
    "avg": {"FLOW_OPTIONS": 2},    # our patch: average all samples over >= 53 ms (flashed now)
    "fast": {"FLOW_OPTIONS": 6},   # needs sim/ap/ekf3_flow_fast.patch build: 23 ms windows, EKF every 20 ms
}
PLAN = [("hold1", 20, (0.0, 0.0)), ("wp1", 12, (0.0, 3.0)), ("wp2", 12, (3.0, 3.0)),
        ("wp3", 12, (3.0, 0.0)), ("wp4", 12, (0.0, 0.0)), ("hold2", 20, (0.0, 0.0))]
ALT = 1.5
YAW = math.pi / 2


def ros_free_env(env):
    out = dict(env)
    for k in ("PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "CMAKE_PREFIX_PATH", "AMENT_PREFIX_PATH"):
        if k in out:
            out[k] = ":".join(p for p in out[k].split(":") if "/opt/ros" not in p and "ros2_ws" not in p)
    for k in list(out):
        if k.startswith("ROS_") or k.startswith("AMENT") or k.startswith("COLCON"):
            del out[k]
    return out


def make_models(dst, inst, gust, seed):
    """Per-instance copies of ap_quad + iris_with_ardupilot with the JSON port moved, plus gusts."""
    for name, src in (("ap_quad", os.path.join(ROOT, "sim/models/ap_quad")),
                      ("iris_with_ardupilot", os.path.join(APGZ, "models/iris_with_ardupilot"))):
        d = os.path.join(dst, name)
        if os.path.exists(d):
            shutil.rmtree(d)
        shutil.copytree(src, d)
    sdf = os.path.join(dst, "iris_with_ardupilot", "model.sdf")
    # no_time_sync 1 (ardupilot_gazebo's default) makes SITL's JSON backend default AHRS_EKF_TYPE
    # to 10 = the simulator's perfect attitude and position: the EKF would not be flying the drone
    txt = open(sdf).read().replace("<fdm_port_in>9002</fdm_port_in>",
                                   "<fdm_port_in>%d</fdm_port_in>" % (9002 + 10 * inst))
    txt = txt.replace("<no_time_sync>1</no_time_sync>", "<no_time_sync>0</no_time_sync>")
    open(sdf, "w").write(txt)
    if gust > 0:
        sdf = os.path.join(dst, "ap_quad", "model.sdf")
        plug = ("    <plugin filename=\"GustForce\" name=\"gz::sim::systems::GustForce\">"
                "<link_name>iris_with_standoffs::base_link</link_name><std_xy>%g</std_xy>"
                "<std_z>%g</std_z><tau>1.5</tau><seed>%d</seed></plugin>\n  </model>" % (gust, gust / 3, seed))
        txt = open(sdf).read()
        i = txt.rindex("</model>")
        open(sdf, "w").write(txt[:i] + plug + txt[i + len("</model>"):])


def param_file(path, extra):
    vals = {}
    for f in ("ap_mtf01p_flow_uart1.param", "ap_vio_flow.param"):
        for line in open(os.path.join(ROOT, "real/params", f)):
            line = line.split("#")[0].strip()
            if line:
                k, v = line.split(",")
                vals[k.strip()] = float(v)
    vals.update(SITL_PARAMS)
    vals.update(extra)
    with open(path, "w") as f:
        for k, v in vals.items():
            f.write("%s %s\n" % (k, repr(float(v))))
    return vals


class Procs:
    def __init__(self, logdir):
        self.p = []
        self.logdir = logdir

    def start(self, name, cmd, env, cwd=None):
        log = open(os.path.join(self.logdir, name + ".log"), "w")
        p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
        self.p.append((name, p))
        return p

    def stop(self, name=None):
        for n, p in list(self.p):
            if name is not None and n != name:
                continue
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
        t = time.time()
        for n, p in list(self.p):
            if name is not None and n != name:
                continue
            try:
                p.wait(timeout=max(0.1, 8 - (time.time() - t)))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self.p.remove((n, p))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="nominal", choices=sorted(scenarios.SCENARIOS))
    ap.add_argument("--flow", default="avg", choices=sorted(FLOW_MODES))
    ap.add_argument("--no-vio", action="store_true", help="flow + rangefinder only (today's EKF setup)")
    ap.add_argument("--vio-shadow", action="store_true",
                    help="run OpenVINS and score it against the truth, but fly on flow only (VIO not sent)")
    ap.add_argument("--instance", type=int, default=0)
    ap.add_argument("--vib-acc", type=float, default=0.0)
    ap.add_argument("--vib-gyr", type=float, default=0.0)
    ap.add_argument("--imu-div", type=int, default=1)
    ap.add_argument("--imu-raw", action="store_true",
                    help="VIO gets point-sampled IMU (no FC low-pass before decimation)")
    ap.add_argument("--flow-div", type=int, default=1, help="mtf01_sim --rate-div")
    ap.add_argument("--flow-scale", type=float, nargs=2, default=[1.04, 0.97],
                    help="flow scale error x y (FLOW_FXSCALER/FYSCALER not calibrated on the drone yet)")
    ap.add_argument("--lag", type=float, default=0.08, help="extra VIO pose lag, s of sim time (Nano: ~80 ms)")
    ap.add_argument("--light", type=float, help="override the scenario's light")
    ap.add_argument("--gust", type=float, default=0.5,
                    help="random force on the airframe, N 1-sigma per horizontal axis, 1.5 s correlation "
                         "(0.5 N ~ 0.3 m/s2 on the 1.5 kg iris: indoor drafts, prop wash off walls)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--param", action="append", default=[], help="NAME=VALUE for the FC")
    ap.add_argument("--vio-args", default="", help="extra mtf01/vio flags, e.g. '--feat-good 50'")
    ap.add_argument("--ov-verbosity", default="INFO")
    ap.add_argument("--ov-config", default=os.path.join(ROOT, "sim/openvins_fc"), help="OpenVINS config dir")
    ap.add_argument("--tag")
    ap.add_argument("--out", default=os.path.join(ROOT, "logs", "ap_scen"))
    ap.add_argument("--timeout", type=float, default=900, help="wall-clock limit, s")
    a = ap.parse_args()

    tag = a.tag or "%s_%s%s" % (a.scenario, a.flow, "_novio" if a.no_vio else "_shadow" if a.vio_shadow else "")
    out = os.path.join(os.path.abspath(a.out), tag)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    inst = a.instance
    sc = scenarios.write(a.scenario, os.path.join(out, "world"))
    light = a.light if a.light is not None else sc["light"]
    flow_light = a.light if a.light is not None else sc["flow_light"]
    make_models(os.path.join(out, "models"), inst, a.gust, a.seed)

    extra = dict(FLOW_MODES[a.flow])
    if a.no_vio or a.vio_shadow:
        extra.update({"EK3_SRC1_POSXY": 0, "EK3_SRC1_VELXY": 5, "EK3_SRC_OPTIONS": 0})
    else:
        extra["VISO_DELAY_MS"] = round(a.lag * 1000 + 5)
    for kv in a.param:
        k, v = kv.split("=")
        extra[k] = float(v)
    params = param_file(os.path.join(out, "params.parm"), extra)

    procs = Procs(out)
    env = dict(os.environ)
    env["GZ_PARTITION"] = "apscen%d" % inst
    env["ROS_DOMAIN_ID"] = str(40 + inst)
    env["ROS_LOCALHOST_ONLY"] = "1"
    os.environ.update({k: env[k] for k in ("GZ_PARTITION", "ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY")})
    genv = ros_free_env(env)
    genv["GZ_SIM_RESOURCE_PATH"] = ":".join([os.path.join(out, "models"), os.path.join(ROOT, "sim/models"),
                                             os.path.join(APGZ, "models")])
    genv["GZ_SIM_SYSTEM_PLUGIN_PATH"] = ":".join([os.path.join(APGZ, "build"), GUST_BUILD])
    t_wall0 = time.time()
    events = []

    def say(s, t_sim=None):
        line = "[%6.1f wall %6.1f sim] %s" % (time.time() - t_wall0, t_sim or 0.0, s)
        print(line, flush=True)
        events.append(line)

    try:
        procs.start("gz", ["gz", "sim", "-s", "-r", "--headless-rendering", os.path.join(out, "world/world.sdf")], genv)
        procs.start("bridge", ["ros2", "run", "ros_gz_bridge", "parameter_bridge", "--ros-args",
                               "-p", "config_file:=" + os.path.join(HERE, "bridge.yaml")], env)
        sitl_dir = os.path.join(out, "sitl")
        os.makedirs(sitl_dir)
        defaults = ",".join([os.path.join(AP, "Tools/autotest/default_params/copter.parm"),
                             os.path.join(AP, "Tools/autotest/default_params/gazebo-iris.parm"),
                             os.path.join(out, "params.parm")])
        sitl_cmd = [os.environ.get("AP_SITL_BIN", SITL_BINS["fast" if a.flow == "fast" else "avg"]), "--model", "JSON:127.0.0.1", "--speedup", "1", "-I%d" % inst, "--defaults", defaults]
        # two boots: VISO_* exist only once VISO_TYPE is set and the FC restarted
        from pymavlink import mavutil
        procs.start("sitl_boot1", sitl_cmd + ["-w"], env, cwd=sitl_dir)
        m = mavutil.mavlink_connection("tcp:127.0.0.1:%d" % (5760 + 10 * inst), source_system=255,
                                       autoreconnect=True, retries=60)
        m.wait_heartbeat(timeout=90)
        say("SITL boot 1 up")
        time.sleep(3)
        m.close()
        procs.stop("sitl_boot1")
        procs.start("sitl", sitl_cmd, env, cwd=sitl_dir)
        m = mavutil.mavlink_connection("tcp:127.0.0.1:%d" % (5760 + 10 * inst), source_system=255,
                                       autoreconnect=True, retries=60)
        m.wait_heartbeat(timeout=90)
        say("SITL up (sysid %d)" % m.target_system)

        noise_cmd = ["python3", os.path.join(HERE, "sensor_noise.py"), "--light", str(light),
                     "--vib-acc", str(a.vib_acc), "--vib-gyr", str(a.vib_gyr), "--imu-div", str(a.imu_div),
                     "--seed", str(a.seed + 4)] + (["--no-lpf"] if a.imu_raw else [])
        procs.start("sensor_noise", noise_cmd, env)
        procs.start("mtf01", ["python3", os.path.join(HERE, "mtf01_sim.py"), "--port", str(5762 + 10 * inst),
                              "--scale", str(a.flow_scale[0]), str(a.flow_scale[1]),
                              "--light", str(flow_light), "--rate-div", str(a.flow_div),
                              "--seed", str(a.seed + 2)], env)
        if not a.no_vio:
            cfg = os.path.abspath(a.ov_config)
            procs.start("openvins", [
                "ros2", "run", "ov_msckf", "run_subscribe_msckf", "--ros-args", "-r", "__ns:=/ov_msckf",
                "-p", "use_sim_time:=true", "-p", "config_path:=%s/estimator_config.yaml" % cfg,
                "-p", "verbosity:=" + a.ov_verbosity, "-p", "use_stereo:=true", "-p", "max_cameras:=2",
                "-r", "/camera/infra1/image_rect_raw:=/camera/infra1/image_sim",
                "-r", "/camera/infra2/image_rect_raw:=/camera/infra2/image_sim"], env)
        result = fly(a, m, out, say, params)
    finally:
        procs.stop()
    result["tag"] = tag
    result["scenario"] = a.scenario
    result["flow"] = a.flow
    result["vio"] = "shadow" if a.vio_shadow else (not a.no_vio)
    result["wall_s"] = round(time.time() - t_wall0)
    result["events"] = events
    json.dump(result, open(os.path.join(out, "summary.json"), "w"), indent=1)
    short = {k: v for k, v in result.items() if k not in ("events", "legs")}
    print("RESULT %s %s" % (tag, json.dumps(short)), flush=True)


def fly(a, m, out, say, params):
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from nav_msgs.msg import Odometry
    from pymavlink import mavutil
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2

    rclpy.init()
    node = rclpy.create_node("ap_scen_test")
    st = {"t": None, "truth": None, "truth_v": None, "yaw": 0.0}
    poses = []  # pending VIO poses (stamp, p, q, cov) waiting out the lag
    br = vm.Bridge(flow_check=True)

    def on_gt(msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        p = msg.pose.pose.position
        v = msg.twist.twist.linear
        st["t"] = t
        st["truth"] = (p.y, p.x, -p.z)  # ENU -> NED
        st["truth_v"] = (v.y, v.x, -v.z)
        q = msg.pose.pose.orientation
        st["yaw"] = math.pi / 2 - math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def on_pose(msg):
        p, o = msg.pose.pose.position, msg.pose.pose.orientation
        poses.append((msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, (p.x, p.y, p.z),
                      (o.x, o.y, o.z, o.w), list(msg.pose.covariance)))

    node.create_subscription(Odometry, "/sim/ground_truth/odom", on_gt, qos_profile_sensor_data)
    # the IMU ArduPilot flies on (1 kHz), to report body-rate oscillation per phase
    from gz.transport13 import Node as GzNode
    from gz.msgs10.imu_pb2 import IMU as GzImu
    gyro = {"phase": None, "acc": {}}

    def on_ap_imu(msg):
        ph = gyro["phase"]
        if ph is not None:
            w = msg.angular_velocity
            gyro["acc"].setdefault(ph, []).append((w.x, w.y, w.z))
    gz_node = GzNode()
    gz_node.subscribe(GzImu, "/world/ap_indoor/model/ap_quad/model/iris_with_standoffs/link/imu_link/sensor/imu_sensor/imu",
                      on_ap_imu)
    node.create_subscription(PoseWithCovarianceStamped, "/ov_msckf/poseimu", on_pose, 50)
    for kind in ("msckf", "slam"):
        node.create_subscription(PointCloud2, "/ov_msckf/points_" + kind,
                                 lambda msg, k=kind: br.on_features(k, msg.width * msg.height, st["t"] or 0.0), 5)

    def interval(msgid, hz):
        m.mav.command_long_send(m.target_system, m.target_component,
                                mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0, msgid, 1e6 / hz, 0, 0, 0, 0, 0)

    def set_mode(num):
        m.mav.set_mode_send(m.target_system, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, num)

    def goto(n, e):
        m.mav.set_position_target_local_ned_send(0, m.target_system, m.target_component,
                                                 mavutil.mavlink.MAV_FRAME_LOCAL_NED, 0b100111111000,
                                                 n, e, -ALT, 0, 0, 0, 0, 0, 0, YAW, 0)

    rows = []
    yaw_off, cy, sy = 0.0, 1.0, 0.0
    phase, t_phase = "boot", None
    armed, mode = False, -1
    t_hb = t_req = t_cmd = t_row = t_goto = 0.0
    truth0 = None
    flow_q = 0
    hold_pt = (0.0, 0.0)
    plan = {p[0]: p for p in PLAN}
    names = [p[0] for p in PLAN]
    statustext = open(os.path.join(out, "fc_statustext.log"), "w")
    wall0 = time.time()
    t_boot_sim = None
    resets_seen = set()
    fail = None
    while True:
        rclpy.spin_once(node, timeout_sec=0.005)
        now = st["t"]
        r = m.recv_match(blocking=False)
        while r is not None:
            k = r.get_type()
            if k == "STATUSTEXT":
                statustext.write("%.2f %s\n" % (now or 0, r.text))
                statustext.flush()
                if any(s in r.text for s in ("EKF", "external nav", "optical flow", "Arm", "PreArm", "failsafe", "Crash")):
                    say("FC: " + r.text, now)
            elif k in ("ATTITUDE", "LOCAL_POSITION_NED", "OPTICAL_FLOW", "HEARTBEAT", "EKF_STATUS_REPORT"):
                d = r.to_dict()
                if k == "HEARTBEAT":
                    d = {"type": r.type}
                    if r.get_srcComponent() == 1 and r.type not in (6, 18):
                        armed = bool(r.base_mode & 128)
                        mode = r.custom_mode
                if k == "OPTICAL_FLOW":
                    flow_q = r.quality
                br.on_fc(k, r.get_srcSystem(), r.get_srcComponent(), d, now or 0.0)
            r = m.recv_match(blocking=False)
        if time.time() - wall0 > a.timeout:
            fail = "wall-clock timeout in phase %s" % phase
            break
        if now is None:
            continue
        if t_boot_sim is None:
            t_boot_sim = now
            t_phase = now
        # VIO poses, released once they are --lag old in sim time (the Nano's processing delay)
        while poses and now - poses[0][0] >= a.lag:
            s, p, q, cov = poses.pop(0)
            br.on_pose(s, p, q, cov, now)
            if br.sessions not in resets_seen:
                resets_seen.add(br.sessions)
                say("VIO session %d" % br.sessions, now)
        for f in br.out():
            if not a.vio_shadow:
                m.write(f)
        if now - t_hb > 1.0:
            m.mav.heartbeat_send(6, 8, 0, 0, 0)
            t_hb = now
        if now - t_req > 5.0:
            for msgid, hz in ((30, 20), (32, 20), (100, 20), (193, 5)):
                interval(msgid, hz)
            t_req = now

        el = now - t_phase
        gyro["phase"] = phase if phase in plan else None
        flags = br.ekf_flags
        # On the ground OpenVINS initialises from stillness and then runs zero-velocity updates,
        # publishing no pose until the drone moves: VIO starts at take-off (as on the real drone),
        # flow + rangefinder carry the EKF until then. So arming does not wait for VIO.
        vio_ok = True
        if phase == "boot":
            if el > 25 and br.fc_pos is not None and (flags & 0x18) and vio_ok and st["truth"]:
                truth0 = st["truth"]
                say("EKF flags 0x%x, VIO %s: origin, GUIDED, arm" % (flags, "off" if a.no_vio else "q%d" % br.last.get("q", 0)), now)
                m.mav.set_gps_global_origin_send(m.target_system, int(-35.363262e7), int(149.165237e7), 584000, 0)
                set_mode(4)
                phase, t_phase = "arm", now
            elif el > 150:
                fail = "never ready (EKF flags 0x%x, VIO poses sent %d)" % (flags, br.stats["sent"])
                break
        elif phase == "arm":
            if armed:
                say("armed: takeoff %.1f m" % ALT, now)
                m.mav.command_long_send(m.target_system, m.target_component, 22, 0, 0, 0, 0, 0, 0, 0, ALT)
                phase, t_phase, t_cmd = "climb", now, now
            elif now - t_cmd > 2:
                if mode != 4:
                    set_mode(4)
                else:
                    m.mav.command_long_send(m.target_system, m.target_component, 400, 0, 1, 0, 0, 0, 0, 0, 0)
                t_cmd = now
            if el > 60:
                fail = "could not arm"
                break
        elif phase == "climb":
            alt = -(st["truth"][2] - truth0[2])
            if not armed and now - t_cmd > 3:
                phase, t_phase = "arm", now
            elif alt < 0.2 and now - t_cmd > 4:
                m.mav.command_long_send(m.target_system, m.target_component, 22, 0, 0, 0, 0, 0, 0, 0, ALT)
                t_cmd = now
            elif alt > ALT - 0.2 and el > 6:
                # EKF heading vs true heading, once flying: before the EKF origin is set ArduPilot
                # has no location, so no magnetic declination (SITL's site: ~13 deg); setting the
                # origin applies it. Score in the EKF's frame from here on: a constant rotation
                # costs nothing indoors, targets are given in the same frame.
                yaw_off = vm.wrap_pi(br.fc_yaw - st["yaw"]) if br.fc_yaw is not None else 0.0
                cy, sy = math.cos(yaw_off), math.sin(yaw_off)
                say("EKF yaw - true yaw: %+.1f deg" % math.degrees(yaw_off), now)
                phase, t_phase = names[0], now
                say("start %s" % phase, now)
            elif el > 40:
                fail = "takeoff failed"
                break
        elif phase in plan:
            tgt = plan[phase][2]
            if now - t_goto > 1.0:
                goto(*tgt)
                t_goto = now
            if el > plan[phase][1]:
                i = names.index(phase)
                if i + 1 == len(names):
                    set_mode(9)  # LAND
                    phase, t_phase = "land", now
                    say("LAND", now)
                else:
                    phase, t_phase = names[i + 1], now
                    goto(*plan[phase][2])
                    t_goto = now
                    say("start %s -> %s" % (phase, plan[phase][2]), now)
        elif phase == "land":
            if (not armed and el > 3) or el > 25:
                break
        if phase not in ("boot", "arm") and truth0 and now - t_row >= 0.05:
            t_row = now
            d0 = [st["truth"][i] - truth0[i] for i in range(3)]
            tr = [cy * d0[0] - sy * d0[1], sy * d0[0] + cy * d0[1], d0[2]]  # into the EKF frame
            ek = br.fc_pos[1] if br.fc_pos else [float("nan")] * 3
            tgt = plan[phase][2] if phase in plan else (float("nan"), float("nan"))
            # body-frame (FRD) true velocity vs what the FC's compensated flow says (sign/scale check)
            vn, ve = st["truth_v"][0], st["truth_v"][1]
            c, s_ = math.cos(st["yaw"]), math.sin(st["yaw"])
            tvx, tvy = vn * c + ve * s_, -vn * s_ + ve * c
            fl = br.flow if (br.flow and now - br.flow[0] < 0.3) else (0, float("nan"), float("nan"))
            vio_xy = br.last["pos"][:2] if br.last.get("pos") else (float("nan"), float("nan"))
            rows.append((now, phase, tr[0], tr[1], -tr[2], ek[0], ek[1], tgt[0], tgt[1],
                         br.last.get("q", 0) if not a.no_vio else 0, flow_q, flags, br.sessions,
                         tvx, tvy, fl[1], fl[2], (br.last.get("why") or "").split(" ")[0],
                         br.feats.get("msckf", (0, -1))[1], br.feats.get("slam", (0, -1))[1],
                         vio_xy[0], vio_xy[1]))
            if phase in plan and -tr[2] < 0.3 and el > 3:
                fail = "fell / landed during %s" % phase
                break
            if math.hypot(tr[0], tr[1]) > 8:
                fail = "flew away (%.1f m from start) in %s" % (math.hypot(tr[0], tr[1]), phase)
                break
    statustext.close()
    node.destroy_node()
    rclpy.shutdown()
    with open(os.path.join(out, "track.csv"), "w") as f:
        f.write("t,phase,tn,te,alt,ekf_n,ekf_e,tgt_n,tgt_e,vio_q,flow_q,ekf_flags,vio_sessions,"
                "true_vx,true_vy,flow_vx,flow_vy,vio_why,n_msckf,n_slam,vio_n,vio_e\n")
        for r in rows:
            f.write("%.3f,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%s,%d,%d,%.3f,%.3f\n" % r)
    res = score(rows, fail)
    res["yaw_offset_deg"] = round(math.degrees(yaw_off), 1)
    for ph in ("hold1", "hold2"):
        g = gyro["acc"].get(ph)
        if g and len(g) > 100:
            import statistics
            res["gyro_std_" + ph] = [round(statistics.pstdev([x[i] for x in g]), 3) for i in range(3)]
    return res


def score(rows, fail):
    res = {"fail": fail, "legs": {}}
    if not rows:
        return res
    for name, dur, tgt in PLAN:
        rr = [r for r in rows if r[1] == name]
        if not rr:
            continue
        d = [math.hypot(r[2] - tgt[0], r[3] - tgt[1]) for r in rr]
        t_end = rr[-1][0]
        last = [x for r, x in zip(rr, d) if r[0] > t_end - 2.0]
        leg = {"s": round(t_end - rr[0][0], 1), "err_end": round(sum(last) / len(last), 3),
               "err_max": round(max(d), 3)}
        if name.startswith("hold"):
            leg["rms"] = round(math.sqrt(sum(x * x for x in d) / len(d)), 3)
        else:
            # overshoot: largest progress past the target along the leg direction
            prev = PLAN[[p[0] for p in PLAN].index(name) - 1][2]
            ux, uy = tgt[0] - prev[0], tgt[1] - prev[1]
            L = math.hypot(ux, uy) or 1.0
            ux, uy = ux / L, uy / L
            leg["overshoot"] = round(max(0.0, max((r[2] - tgt[0]) * ux + (r[3] - tgt[1]) * uy for r in rr)), 3)
            within = [r[0] for r, x in zip(rr, d) if x < 0.25]
            leg["t_to_0.25m"] = round(within[0] - rr[0][0], 1) if within else None
        res["legs"][name] = leg
    # VIO's own error (shadow or fused): |VIO - truth| change since the first in-flight sample, with
    # the same offset removed (VIO is aligned to the EKF, whose origin sits where it sits)
    vv = [r for r in rows if r[1] in dict((p[0], 1) for p in PLAN) and not math.isnan(r[20])]
    if vv:
        o0 = (vv[0][20] - vv[0][2], vv[0][21] - vv[0][3])
        ve = [math.hypot(r[20] - r[2] - o0[0], r[21] - r[3] - o0[1]) for r in vv]
        res["vio_err_max"] = round(max(ve), 3)
        res["vio_err_end"] = round(ve[-1], 3)
    ek = [math.hypot(r[5] - r[2], r[6] - r[3]) for r in rows if r[1] in dict((p[0], 1) for p in PLAN) and not math.isnan(r[5])]
    res["ekf_err_max"] = round(max(ek), 3) if ek else None
    res["ekf_err_end"] = round(ek[-1], 3) if ek else None
    L = res["legs"]
    if "hold1" in L:
        res["hold1_max"], res["hold1_rms"] = L["hold1"]["err_max"], L["hold1"]["rms"]
    if "hold2" in L:
        res["loop_err"], res["hold2_max"] = L["hold2"]["err_end"], L["hold2"]["err_max"]
    wps = [L[w] for w in ("wp1", "wp2", "wp3", "wp4") if w in L]
    if wps:
        res["wp_err_mean"] = round(sum(w["err_end"] for w in wps) / len(wps), 3)
        res["wp_overshoot_max"] = max(w["overshoot"] for w in wps)
    inflight = [r for r in rows if r[1] in dict((p[0], 1) for p in PLAN)]
    if inflight:
        res["vio_fused_pct"] = round(100.0 * sum(r[9] >= 50 for r in inflight) / len(inflight))
        res["flow_q_mean"] = round(sum(r[10] for r in inflight) / len(inflight))
        res["vio_sessions"] = inflight[-1][12]
        low = [r[17] or "?" for r in inflight if r[9] < 50]
        if low:
            res["vio_low_q_why"] = {k: round(100.0 * low.count(k) / len(inflight)) for k in sorted(set(low))}
        fv = [r for r in inflight if not math.isnan(r[15]) and math.hypot(r[13], r[14]) > 0.3]
        if len(fv) > 20:
            for ax, i in (("x", 13), ("y", 14)):
                num = sum(r[i] * r[i + 2] for r in fv)
                den = sum(r[i] * r[i] for r in fv) or 1e-9
                res["flow_gain_" + ax] = round(num / den, 2)
            res["flow_vel_rmse"] = round(math.sqrt(sum((r[13] - r[15]) ** 2 + (r[14] - r[16]) ** 2 for r in fv) / len(fv)), 3)
    return res


if __name__ == "__main__":
    sys.exit(main())
