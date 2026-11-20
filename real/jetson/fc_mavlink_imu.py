#!/usr/bin/env python3
"""Read the IMU of an ArduPilot flight controller over MAVLink (USB), for the Jetson test bench.

The bench FC (ArduPilot 4.8.0: since 2026-11-18 an Omnibus F4 Pro, MPU6000, which sends no
HIGHRES_IMU, so RAW_IMU is used; before that a MicoAir743v2) only sends a 1 Hz HEARTBEAT on USB until a ground station asks for data, so this script plays
ground station: it sends a GCS heartbeat and asks for RAW_IMU, SCALED_IMU2, HIGHRES_IMU and
ATTITUDE with MAV_CMD_SET_MESSAGE_INTERVAL, then re-asks every few seconds (the request is lost
when the FC reboots).

Standard library only (Python 3.6 on the Jetson host and in drone-ros:humble), so no pymavlink
or pyserial to install. MAVLink v1/v2 frames, CRC checked, signing ignored.

  ./fc_mavlink_imu.py                       print rates + latest values once a second
  ./fc_mavlink_imu.py --csv /data/imu.csv   also log every unique IMU sample
  ./fc_mavlink_imu.py --ros                 publish sensor_msgs/Imu on /fmu_imu (in the container)
  ./fc_mavlink_imu.py --param INS_GYRO_FILTER --param SCHED_LOOP_RATE   read FC parameters
  ./fc_mavlink_imu.py --ros --udp 14600     also act as the MAVLink router for the companion
  ./fc_mavlink_imu.py --ros --udp 14600 --dflog /data/fclog   also record the FC's DataFlash log

--udp PORT (the drone, 2026-11-20): this script owns the FC's USB serial port, so everything else
that talks to the FC goes through it. Every frame from the FC is copied to each UDP peer, every
datagram from a peer is written to the FC. A peer is whoever sent us a datagram in the last 10 s
(vio_mavlink.py, depth_obstacle.py, a ground station), plus --udp-peer host:port ones. --udp-bind
0.0.0.0 lets a GCS on the laptop connect over Wi-Fi ("UDP client" to <Jetson Wi-Fi IP>:PORT).

--dflog DIR: the MicoAir743v2's SD card is dead (2026-11-19), so the FC streams its DataFlash log
over MAVLink instead (LOG_BACKEND_TYPE 2, real/params/ap_vio_flow.param): this script starts the
stream, acks every 200-byte block and writes DIR/fc_<UTC time>.bin, a normal .bin log for
MAVExplorer / Mission Planner. A new file per FC boot. Blocks are not forwarded to UDP peers.

What the FC sends (ArduPilot): RAW_IMU / SCALED_IMU2 carry the primary / second IMU's accel in
milli-g and gyro in mrad/s, taken from AP_InertialSensor *after* its low-pass and notch filters
(INS_GYRO_FILTER, INS_ACCEL_FILTER, INS_HNTCH_*), i.e. the filtered signal VIO wants, not the
aliased raw samples (see scripts/px4_imu_to_ros.py for why that matters). HIGHRES_IMU is the same
in SI floats, if the firmware sends it. Body frame FRD; --ros converts to ROS FLU, so at rest
linear_acceleration.z = +9.8.

Timestamps: the FC's time_usec (since its boot) moved onto the Jetson's wall clock with an offset
that tracks the smallest (host receive - FC) difference seen, i.e. the least-delayed message, and
may creep up 50 us/s for clock drift. The USB latency left over is absorbed by OpenVINS's
calib_cam_timeoffset.
"""
import argparse
import os
import select
import socket
import struct
import sys
import termios
import time

G = 9.80665
DEV_DEFAULT = "/dev/ttyACM0"

# id: (name, crc_extra, wire format, field names in wire order)
MSGS = {
    0: ("HEARTBEAT", 50, "<IBBBBB", "custom_mode type autopilot base_mode system_status mavlink_version"),
    1: ("SYS_STATUS", 124, "<IIIHHhHHHHHHb", "present enabled health load vbat ibat d1 d2 d3 d4 d5 d6 battery_remaining"),
    22: ("PARAM_VALUE", 220, "<fHH16sB", "param_value param_count param_index param_id param_type"),
    26: ("SCALED_IMU", 170, "<Ihhhhhhhhhh", "time_boot_ms xacc yacc zacc xgyro ygyro zgyro xmag ymag zmag temperature"),
    27: ("RAW_IMU", 144, "<QhhhhhhhhhBh", "time_usec xacc yacc zacc xgyro ygyro zgyro xmag ymag zmag id temperature"),
    30: ("ATTITUDE", 39, "<Iffffff", "time_boot_ms roll pitch yaw rollspeed pitchspeed yawspeed"),
    32: ("LOCAL_POSITION_NED", 185, "<Iffffff", "time_boot_ms x y z vx vy vz"),
    49: ("GPS_GLOBAL_ORIGIN", 39, "<iiiQ", "latitude longitude altitude time_usec"),
    77: ("COMMAND_ACK", 143, "<HBBiBB", "command result progress result_param2 target_system target_component"),
    100: ("OPTICAL_FLOW", 175, "<QfffhhBBff",
          "time_usec flow_comp_m_x flow_comp_m_y ground_distance flow_x flow_y sensor_id quality flow_rate_x flow_rate_y"),
    105: ("HIGHRES_IMU", 93, "<QfffffffffffffHB",
          "time_usec xacc yacc zacc xgyro ygyro zgyro xmag ymag zmag abs_pressure diff_pressure pressure_alt temperature fields_updated id"),
    184: ("REMOTE_LOG_DATA_BLOCK", 159, "<IBB200s", "seqno target_system target_component data"),
    193: ("EKF_STATUS_REPORT", 71, "<fffffHf",
          "velocity_variance pos_horiz_variance pos_vert_variance compass_variance terrain_alt_variance flags airspeed_variance"),
    116: ("SCALED_IMU2", 76, "<Ihhhhhhhhhh", "time_boot_ms xacc yacc zacc xgyro ygyro zgyro xmag ymag zmag temperature"),
    129: ("SCALED_IMU3", 46, "<Ihhhhhhhhhh", "time_boot_ms xacc yacc zacc xgyro ygyro zgyro xmag ymag zmag temperature"),
    148: ("AUTOPILOT_VERSION", 178, "<QQIIII", "capabilities uid flight_sw_version middleware_sw_version os_sw_version board_version"),
    253: ("STATUSTEXT", 83, "<B50s", "severity text"),
}
ID_BY_NAME = {v[0]: k for k, v in MSGS.items()}
CRC_COMMAND_LONG, CRC_PARAM_REQUEST_READ, CRC_HEARTBEAT = 152, 214, 50
MAV_CMD_SET_MESSAGE_INTERVAL = 511
MAV_CMD_REQUEST_MESSAGE = 512


def x25(data, crc=0xFFFF):
    for b in data:
        tmp = b ^ (crc & 0xFF)
        tmp = (tmp ^ (tmp << 4)) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc


def frame_v2(msgid, crc_extra, payload, seq, sysid, compid):
    """One MAVLink v2 frame (unsigned)."""
    hdr = struct.pack("<BBBBBBBHB", 0xFD, len(payload), 0, 0, seq & 0xFF, sysid, compid,
                      msgid & 0xFFFF, msgid >> 16)
    crc = x25(bytes([crc_extra]), x25(hdr[1:] + payload))
    return hdr + payload + struct.pack("<H", crc)


class Parser:
    """MAVLink v1/v2 byte stream -> frames. feed() yields (name, sysid, compid, fields, raw frame);
    name and fields are None for message ids not in MSGS (their CRC can't be checked)."""

    def __init__(self):
        self.buf = bytearray()
        self.crc_errors = 0

    def feed(self, chunk):
        buf = self.buf
        buf += chunk
        while True:
            i = next((k for k, b in enumerate(buf) if b in (0xFD, 0xFE)), -1)
            if i < 0:
                buf.clear()
                return
            if i:
                del buf[:i]
            v2 = buf[0] == 0xFD
            hlen = 10 if v2 else 6
            if len(buf) < hlen:
                return
            plen = buf[1]
            sig = 13 if (v2 and buf[2] & 1) else 0
            flen = hlen + plen + 2 + sig
            if len(buf) < flen:
                return
            if v2:
                sysid, compid = buf[5], buf[6]
                msgid = buf[7] | buf[8] << 8 | buf[9] << 16
            else:
                sysid, compid, msgid = buf[3], buf[4], buf[5]
            info = MSGS.get(msgid)
            if info is None:
                raw = bytes(buf[:flen])
                del buf[:flen]
                yield None, sysid, compid, None, raw
                continue
            name, crc_extra, fmt, fields = info
            crc = struct.unpack_from("<H", buf, hlen + plen)[0]
            if crc != x25(bytes([crc_extra]), x25(bytes(buf[1:hlen + plen]))):
                self.crc_errors += 1
                del buf[:1]  # resync
                continue
            payload = bytes(buf[hlen:hlen + plen])
            raw = bytes(buf[:flen])
            del buf[:flen]
            size = struct.calcsize(fmt)
            payload = (payload + bytes(size))[:size]  # v2 trims trailing zeros
            yield name, sysid, compid, dict(zip(fields.split(), struct.unpack(fmt, payload))), raw


class Mav:
    """Minimal MAVLink v1/v2 reader/writer on a raw serial fd."""

    def __init__(self, dev):
        self.fd = os.open(dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        attr = termios.tcgetattr(self.fd)
        attr[0] = 0  # iflag
        attr[1] = 0  # oflag
        attr[2] = termios.CS8 | termios.CREAD | termios.CLOCAL  # cflag
        attr[3] = 0  # lflag
        attr[4] = attr[5] = termios.B115200  # USB CDC ignores the rate
        attr[6][termios.VMIN] = 0
        attr[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attr)
        termios.tcflush(self.fd, termios.TCIOFLUSH)
        self.parser = Parser()
        self.seq = 0
        self.target = (1, 1)
        self.router = None  # Router: gets every raw frame, and its socket is polled in read()

    @property
    def crc_errors(self):
        return self.parser.crc_errors

    def write(self, data):
        try:
            os.write(self.fd, data)
        except (BlockingIOError, InterruptedError):
            pass  # USB buffer full: drop rather than stall the IMU loop

    def send(self, msgid, crc_extra, payload, sysid=255, compid=190):
        self.write(frame_v2(msgid, crc_extra, payload, self.seq, sysid, compid))
        self.seq += 1

    def heartbeat(self):
        # MAV_TYPE_GCS=6, MAV_AUTOPILOT_INVALID=8
        self.send(0, CRC_HEARTBEAT, struct.pack("<IBBBBB", 0, 6, 8, 0, 0, 3))

    def command_long(self, command, *params):
        p = list(params) + [0.0] * (7 - len(params))
        payload = struct.pack("<fffffffHBBB", *p, command, self.target[0], self.target[1], 0)
        self.send(76, CRC_COMMAND_LONG, payload)

    def set_interval(self, msgid, hz):
        self.command_long(MAV_CMD_SET_MESSAGE_INTERVAL, float(msgid), 1e6 / hz if hz > 0 else -1.0)

    def param_read(self, name):
        payload = struct.pack("<hBB16s", -1, self.target[0], self.target[1], name.encode())
        self.send(20, CRC_PARAM_REQUEST_READ, payload)

    def read(self, timeout):
        """Yield (name, sysid, compid, fields dict) for every complete, valid frame."""
        fds = [self.fd] + ([self.router.sock] if self.router else [])
        r, _, _ = select.select(fds, [], [], timeout)
        if self.router and self.router.sock in r:
            self.router.pump()
        if self.fd in r:
            try:
                chunk = os.read(self.fd, 4096)
            except BlockingIOError:
                chunk = b""
            if not chunk:
                raise IOError("serial device closed (FC unplugged or rebooted?)")
            for name, sysid, compid, m, raw in self.parser.feed(chunk):
                if self.router and name != "REMOTE_LOG_DATA_BLOCK":
                    self.router.from_fc(raw)
                if name is not None:
                    yield name, sysid, compid, m


class Router:
    """UDP side of the router: FC frames out to every live peer, peer datagrams in to the FC."""

    def __init__(self, mav, port, bind="127.0.0.1", static=(), peer_timeout=10.0):
        self.mav = mav
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((bind, port))
        self.sock.setblocking(False)
        self.peers = {}  # addr -> last datagram time (inf for --udp-peer)
        for addr in static:
            self.peers[addr] = float("inf")
        self.timeout = peer_timeout
        self.n_in = self.n_out = 0
        mav.router = self

    def pump(self):
        now = time.time()
        while True:
            try:
                data, addr = self.sock.recvfrom(65535)
            except (BlockingIOError, InterruptedError):
                break
            if addr not in self.peers:
                print("router: new peer %s:%d" % addr, flush=True)
            if self.peers.get(addr) != float("inf"):
                self.peers[addr] = now
            self.mav.write(data)
            self.n_in += 1

    def from_fc(self, raw):
        now = time.time()
        for addr, t in list(self.peers.items()):
            if now - t > self.timeout:
                print("router: peer %s:%d gone" % addr, flush=True)
                del self.peers[addr]
                continue
            try:
                self.sock.sendto(raw, addr)
                self.n_out += 1
            except OSError:
                pass


class DfLog:
    """The FC's DataFlash log over MAVLink (REMOTE_LOG_DATA_BLOCK), written to a .bin file."""
    START, STOP, ACK = 2147483646, 2147483645, 1

    def __init__(self, mav, outdir):
        self.mav = mav
        self.dir = outdir
        os.makedirs(outdir, exist_ok=True)
        self.f = None
        self.path = None
        self.t_block = 0.0
        self.t_start = 0.0
        self.max_seq = -1
        self.blocks = 0

    def status(self, seqno, ack=True):
        payload = struct.pack("<IBBB", seqno, self.mav.target[0], self.mav.target[1], self.ACK if ack else 0)
        self.mav.send(185, 186, payload)

    def tick(self, now):
        # (re)start the stream while no blocks arrive: the request is lost when the FC reboots
        if now - self.t_block > 3.0 and now - self.t_start > 3.0:
            self.status(self.START)
            self.t_start = now

    def on_block(self, m, now):
        seq = m["seqno"]
        if self.f is None or seq + 1000 < self.max_seq:  # first block, or FC rebooted: new log
            if self.f:
                self.f.close()
                print("dflog: closed %s (%d blocks)" % (self.path, self.blocks), flush=True)
            self.path = os.path.join(self.dir, "fc_%s.bin" % time.strftime("%Y%m%d_%H%M%S", time.gmtime()))
            self.f = open(self.path, "wb")
            self.max_seq, self.blocks = -1, 0
            print("dflog: writing %s" % self.path, flush=True)
        self.f.seek(seq * 200)
        self.f.write(m["data"])
        self.max_seq = max(self.max_seq, seq)
        self.blocks += 1
        self.t_block = now
        self.status(seq)

    def close(self):
        if self.f:
            self.f.close()


class ClockMap:
    """FC microseconds -> host wall-clock seconds (least-delay offset, slow drift allowed)."""

    def __init__(self, drift_us_per_s=50.0):
        self.off = None
        self.last_host = None
        self.drift = drift_us_per_s

    def __call__(self, fc_us, host_s):
        host_us = host_s * 1e6
        o = host_us - fc_us
        if self.off is None or o < self.off or o - self.off > 0.5e6:  # first, better, or FC rebooted
            self.off = o
        else:
            self.off += self.drift * (host_s - self.last_host)
            self.off = min(self.off, o)
        self.last_host = host_s
        return (fc_us + self.off) * 1e-6


def imu_si(name, m):
    """(fc_time_us, acc FRD m/s2, gyro FRD rad/s) from an IMU message."""
    if name == "HIGHRES_IMU":
        t = m["time_usec"]
        return t, (m["xacc"], m["yacc"], m["zacc"]), (m["xgyro"], m["ygyro"], m["zgyro"])
    t = m["time_usec"] if name == "RAW_IMU" else m["time_boot_ms"] * 1000
    k = G / 1000.0
    return t, (m["xacc"] * k, m["yacc"] * k, m["zacc"] * k), (m["xgyro"] * 1e-3, m["ygyro"] * 1e-3, m["zgyro"] * 1e-3)


def make_ros(topic):
    import rclpy
    from sensor_msgs.msg import Imu

    rclpy.init()
    node = rclpy.create_node("fc_mavlink_imu")
    pub = node.create_publisher(Imu, topic, 500)

    def publish(stamp, acc, gyr):
        msg = Imu()
        sec = int(stamp)
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = int((stamp - sec) * 1e9)
        msg.header.frame_id = "base_link"
        msg.orientation_covariance[0] = -1.0  # no orientation
        # FRD -> FLU
        msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = acc[0], -acc[1], -acc[2]
        msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = gyr[0], -gyr[1], -gyr[2]
        if rclpy.ok():
            pub.publish(msg)

    return publish, node


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", default=DEV_DEFAULT)
    ap.add_argument("--rate", type=float, default=200.0,
                    help="requested IMU message rate, Hz (ArduPilot refuses >= SCHED_LOOP_RATE; 200 gives every sample unique)")
    ap.add_argument("--source", default="auto", choices=["auto", "RAW_IMU", "HIGHRES_IMU", "SCALED_IMU2"],
                    help="which message feeds --csv/--ros. auto (default): HIGHRES_IMU (SI floats) if the firmware "
                         "sends it within 3 s, else RAW_IMU (gyro rounded to 1 mrad/s, accel to 1 mg). The F4 "
                         "build on the Omnibus F4 Pro bench FC has no HIGHRES_IMU (2026-11-18)")
    ap.add_argument("--ros", action="store_true", help="publish sensor_msgs/Imu (needs rclpy)")
    ap.add_argument("--topic", default="/fmu_imu")
    ap.add_argument("--csv", help="write unique samples of --source here")
    ap.add_argument("--param", action="append", default=[], help="read and print this FC parameter")
    ap.add_argument("--duration", type=float, default=0, help="stop after N seconds (0 = run until Ctrl-C)")
    ap.add_argument("--quiet", action="store_true", help="no 1 Hz status lines")
    ap.add_argument("--udp", type=int, default=0, help="router: UDP port for companion processes / a GCS (0 = off)")
    ap.add_argument("--udp-bind", default="127.0.0.1", help="router bind address (0.0.0.0 = also over Wi-Fi)")
    ap.add_argument("--udp-peer", action="append", default=[], help="host:port that always gets the FC's frames")
    ap.add_argument("--dflog", help="record the FC's DataFlash log (MAVLink backend) into this directory")
    a = ap.parse_args()

    mav = Mav(a.dev)
    router = dflog = None
    if a.udp:
        peers = [(h, int(p)) for h, p in (x.rsplit(":", 1) for x in a.udp_peer)]
        router = Router(mav, a.udp, a.udp_bind, peers)
        print("router: UDP %s:%d" % (a.udp_bind, a.udp), flush=True)
    if a.dflog:
        dflog = DfLog(mav, a.dflog)
    publish = node = None
    if a.ros:
        publish, node = make_ros(a.topic)
    csv = open(a.csv, "w") if a.csv else None
    if csv:
        csv.write("host_s,stamp_s,fc_us,ax,ay,az,gx,gy,gz\n")  # FRD, m/s2, rad/s

    auto = a.source == "auto"
    want = {"RAW_IMU": a.rate, "SCALED_IMU2": a.rate if a.source == "SCALED_IMU2" else 50,
            "HIGHRES_IMU": a.rate if a.source in ("HIGHRES_IMU", "auto") else 50, "ATTITUDE": 20}
    t_first_imu = None
    clock = ClockMap()
    counts, uniq, last_t, latest = {}, 0, None, {}
    got_fc = False
    params_left = set(p.upper() for p in a.param)
    t0 = t_hb = t_req = t_print = time.time()
    try:
        while True:
            now = time.time()
            if a.duration and now - t0 > a.duration:
                break
            if now - t_hb >= 1.0:
                mav.heartbeat()
                t_hb = now
            if dflog and got_fc:
                dflog.tick(now)
            if got_fc and now - t_req >= 3.0:
                for name, hz in want.items():
                    if counts.get(name, 0) < 0.5 * min(hz, 50) * (now - t_print + 1e-9) or now - t0 < 4:
                        mav.set_interval(ID_BY_NAME[name], hz)
                for p in params_left:
                    mav.param_read(p)
                t_req = now
            for name, sysid, compid, m in mav.read(0.02):
                host = time.time()
                if name == "HEARTBEAT" and compid == 1 and m["type"] != 6:
                    if not got_fc:
                        got_fc = True
                        mav.target = (sysid, compid)
                        print("FC sysid %d: autopilot %d, type %d, armed %s" % (
                            sysid, m["autopilot"], m["type"], bool(m["base_mode"] & 128)), flush=True)
                        mav.command_long(MAV_CMD_REQUEST_MESSAGE, 148.0)
                        for nm, hz in want.items():
                            mav.set_interval(ID_BY_NAME[nm], hz)
                        for p in params_left:
                            mav.param_read(p)
                        t_req = host
                counts[name] = counts.get(name, 0) + 1
                latest[name] = m
                if name == "AUTOPILOT_VERSION":
                    v = m["flight_sw_version"]
                    print("firmware %d.%d.%d (type %d), board_version 0x%08x" % (
                        v >> 24, (v >> 16) & 255, (v >> 8) & 255, v & 255, m["board_version"]), flush=True)
                elif name == "STATUSTEXT":
                    print("FC: %s" % m["text"].split(b"\0")[0].decode(errors="replace"), flush=True)
                elif name == "REMOTE_LOG_DATA_BLOCK":
                    if dflog:
                        dflog.on_block(m, host)
                    continue
                elif name == "PARAM_VALUE":
                    pid = m["param_id"].split(b"\0")[0].decode()
                    if pid in params_left:
                        params_left.discard(pid)
                        print("param %s = %g" % (pid, m["param_value"]), flush=True)
                elif name == "COMMAND_ACK" and m["result"] != 0 and m["command"] == MAV_CMD_SET_MESSAGE_INTERVAL:
                    pass  # unsupported message ids are refused; the rate table shows what arrives
                elif auto and name in ("HIGHRES_IMU", "RAW_IMU"):
                    # decide once: never switch mid-stream (the two messages' stamps differ slightly)
                    if name == "HIGHRES_IMU":
                        a.source = name
                    elif t_first_imu is None:
                        t_first_imu = host
                    elif host - t_first_imu > 3.0:
                        a.source = name
                    if a.source != "auto":
                        auto = False
                        print("IMU source: %s" % a.source, flush=True)
                if name == a.source:
                    t_us, acc, gyr = imu_si(name, m)
                    if t_us == last_t:
                        continue  # stream faster than the FC's IMU update: same sample again
                    last_t = t_us
                    uniq += 1
                    stamp = clock(t_us, host)
                    if csv:
                        csv.write("%.6f,%.6f,%d,%.5f,%.5f,%.5f,%.6f,%.6f,%.6f\n" % ((host, stamp, t_us) + acc + gyr))
                    if publish:
                        publish(stamp, acc, gyr)
            if not a.quiet and now - t_print >= 1.0:
                dt = now - t_print
                parts = ["%s %.0f" % (k, v / dt) for k, v in sorted(counts.items()) if k in want]
                line = "Hz: " + ", ".join(parts) + " | unique %s %.0f Hz" % (a.source, uniq / dt)
                if a.source in latest:
                    _, acc, gyr = imu_si(a.source, latest[a.source])
                    line += " | acc FRD %+.2f %+.2f %+.2f |a| %.2f | gyro %+.3f %+.3f %+.3f" % (
                        acc + (sum(x * x for x in acc) ** 0.5,) + gyr)
                if "ATTITUDE" in latest:
                    at = latest["ATTITUDE"]
                    line += " | rpy %+.1f %+.1f %+.1f deg" % tuple(x * 57.2958 for x in (at["roll"], at["pitch"], at["yaw"]))
                if not got_fc:
                    line = "waiting for the FC heartbeat on %s ..." % a.dev
                if mav.crc_errors:
                    line += " | crc errors %d" % mav.crc_errors
                print(line, flush=True)
                counts, uniq, t_print = {}, 0, now
    except KeyboardInterrupt:
        pass
    finally:
        if csv:
            csv.close()
        if dflog:
            dflog.close()
        if node is not None:
            node.destroy_node()


if __name__ == "__main__":
    sys.exit(main())
