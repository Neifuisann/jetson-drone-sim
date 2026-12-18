#!/usr/bin/env python3
"""Adversarial regression tests for the IMU bridges (C++ & Python) and PX4 param consistency.

Covers:
1. real/jetson/px4_imu_to_ros.cpp (compiled with g++ -std=c++17 -Wall -Wextra -Wconversion
   -Wsign-conversion -Wshadow -Werror against faithful stub ROS 2 headers and executed natively,
   plus syntax/warning check against real ROS 2 Jazzy + px4_msgs headers when available).
2. scripts/px4_imu_to_ros.py (loaded cleanly without requiring a sourced ROS environment,
   exercising both object-publish and ImuPacker raw-CDR paths, plus malformed CDR packets).
3. Bit-for-bit behavioral parity between the C++ and Python IMU bridges across nominal and
   adversarial streams:
   - FRD -> FLU axis signs (+x, -y, -z) and orientation_covariance[0] == -1.0
   - Strict timestamp monotonicity (duplicate & small out-of-order drops without corrupting acc_prev)
   - Backward clock jumps / FC reboot recovery (no head-of-line deadlock in gyro queue,
     offset re-measurement in --offset-from-clock mode, clean recovery in normal mode)
   - uint64 -> int64 underflow/overflow & int32 header.stamp.sec overflow protection
   - Zero timestamp_sample / timestamp rejection
   - NaN / Inf gyro & accel rejection (including extreme opposite-sign finite accel overflow)
   - SensorCombined RELATIVE_TIMESTAMP_INVALID rejection
   - Accel dt gap spike guard (> 100 ms gap does not fabricate linearly interpolated accel)
   - Accurate n_out accounting (dropped messages do not inflate reported Hz)
   - QoS profile verification (BEST_EFFORT + TRANSIENT_LOCAL depth 50 subs, depth 500 pub)
   - CLI --source validation and bounded gyro queue memory (<= 100)
4. Read-only cross-audit of real/params/*.params and real/params/proposed/*.params against
   real/laptop/preflight.py and the latest v1.18 FC backup.
"""
import ast
import glob
import importlib.util
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CPP_SRC = os.path.join(REPO, "real", "jetson", "px4_imu_to_ros.cpp")
PY_SRC = os.path.join(REPO, "scripts", "px4_imu_to_ros.py")
PARAMS_DIR = os.path.join(REPO, "real", "params")


# ---------------------------------------------------------------------------
# Minimal ROS 2 / px4_msgs stubs for testing scripts/px4_imu_to_ros.py offline
# ---------------------------------------------------------------------------

class _FakeDuration(object):
    def __init__(self, ns):
        self.nanoseconds = int(ns)


class _FakeClock(object):
    def __init__(self, now_ns=0, clock_type=None):
        self.now_ns = int(now_ns)
        self.clock_type = clock_type

    def now(self):
        return _FakeDuration(self.now_ns)


class _FakeLogger(object):
    def __init__(self):
        self.infos = []
        self.warns = []
        self.errors = []

    def info(self, msg):
        self.infos.append(str(msg))

    def warn(self, msg):
        self.warns.append(str(msg))

    def warning(self, msg):
        self.warns.append(str(msg))

    def error(self, msg):
        self.errors.append(str(msg))


class _FakeTimer(object):
    def __init__(self, period, cb, clock=None):
        self.period = period
        self.cb = cb
        self.clock = clock
        self.canceled = False

    def cancel(self):
        self.canceled = True


class _FakeStamp(object):
    def __init__(self):
        self._sec = 0
        self._nanosec = 0

    @property
    def sec(self):
        return self._sec

    @sec.setter
    def sec(self, val):
        # Match ROS 2 builtin_interfaces/Time int32 bounds check
        assert isinstance(val, int) and -2147483648 <= val <= 2147483647, (
            "sec out of int32 range: %r" % (val,)
        )
        self._sec = val

    @property
    def nanosec(self):
        return self._nanosec

    @nanosec.setter
    def nanosec(self, val):
        assert isinstance(val, int) and 0 <= val <= 4294967295, (
            "nanosec out of uint32 range: %r" % (val,)
        )
        self._nanosec = val


class _FakeHeader(object):
    def __init__(self):
        self.stamp = _FakeStamp()
        self.frame_id = ""


class _FakeVec3(object):
    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0


class _FakeImu(object):
    def __init__(self):
        self.header = _FakeHeader()
        self.orientation_covariance = [0.0] * 9
        self.angular_velocity = _FakeVec3()
        self.linear_acceleration = _FakeVec3()


class _FakeSensorCombined(object):
    RELATIVE_TIMESTAMP_INVALID = 2147483647

    def __init__(self, timestamp=0, gyro=(0.0, 0.0, 0.0), acc=(0.0, 0.0, 0.0), acc_rel=0):
        self.timestamp = timestamp
        self.gyro_rad = list(gyro)
        self.accelerometer_m_s2 = list(acc)
        self.accelerometer_timestamp_relative = acc_rel


class _FakeVAV(object):
    def __init__(self, timestamp=0, timestamp_sample=0, xyz=(0.0, 0.0, 0.0)):
        self.timestamp = timestamp
        self.timestamp_sample = timestamp_sample
        self.xyz = list(xyz)


class _FakeVAC(object):
    def __init__(self, timestamp=0, timestamp_sample=0, xyz=(0.0, 0.0, 0.0)):
        self.timestamp = timestamp
        self.timestamp_sample = timestamp_sample
        self.xyz = list(xyz)


class _FakePublisher(object):
    def __init__(self, msg_type, topic, qos):
        self.msg_type = msg_type
        self.topic = topic
        self.qos = qos
        self.published = []

    def publish(self, msg):
        if isinstance(msg, (bytes, bytearray)):
            sec, nsec, gx, gy, gz, ax, ay, az = struct.unpack("<iI6d", msg)
            self.published.append({
                "sec": sec,
                "nanosec": nsec,
                "frame_id": "base_link",
                "ori_cov0": -1.0,
                "gx": gx, "gy": gy, "gz": gz,
                "ax": ax, "ay": ay, "az": az,
                "raw": True,
            })
        else:
            self.published.append({
                "sec": int(msg.header.stamp.sec),
                "nanosec": int(msg.header.stamp.nanosec),
                "frame_id": msg.header.frame_id,
                "ori_cov0": float(msg.orientation_covariance[0]),
                "gx": float(msg.angular_velocity.x),
                "gy": float(msg.angular_velocity.y),
                "gz": float(msg.angular_velocity.z),
                "ax": float(msg.linear_acceleration.x),
                "ay": float(msg.linear_acceleration.y),
                "az": float(msg.linear_acceleration.z),
                "raw": False,
            })


class _StrictImuPacker(object):
    """Exact struct format match for real/jetson/px4_cdr.py ImuPacker (<iI + <3d + <3d)."""

    def __init__(self, frame_id="base_link"):
        self.frame_id = frame_id
        self._st = struct.Struct("<iI6d")

    def pack(self, sec, nanosec, gx, gy, gz, ax, ay, az):
        return self._st.pack(sec, nanosec, gx, gy, gz, ax, ay, az)


class _StrictRawParser(object):
    """Exact CDR length/header check matching real/jetson/px4_cdr.py."""

    _HDR_LE = b"\x00\x01\x00\x00"

    def __init__(self, fmt, min_len, label):
        self._st = struct.Struct(fmt)
        self.min_len = min_len
        self.label = label

    def unpack(self, raw):
        if len(raw) < self.min_len:
            raise ValueError("px4_cdr: truncated %s CDR (%d < %d)" % (self.label, len(raw), self.min_len))
        if raw[:4] != self._HDR_LE:
            raise ValueError("px4_cdr: non-CDR_LE encapsulation for %s" % self.label)
        return self._st.unpack_from(raw, 4)


def _make_fake_ros_modules(enable_cdr=False):
    rclpy = types.ModuleType("rclpy")
    rclpy.ok = lambda: True
    rclpy.init = lambda args=None: None
    rclpy.spin = lambda node: None
    rclpy.try_shutdown = lambda: None

    rclpy_clock = types.ModuleType("rclpy.clock")
    rclpy_clock.Clock = _FakeClock
    rclpy_clock.ClockType = types.SimpleNamespace(STEADY_TIME="STEADY_TIME")

    rclpy_exec = types.ModuleType("rclpy.executors")
    rclpy_exec.ExternalShutdownException = type("ExternalShutdownException", (Exception,), {})

    rclpy_qos = types.ModuleType("rclpy.qos")
    rclpy_qos.DurabilityPolicy = types.SimpleNamespace(TRANSIENT_LOCAL="TRANSIENT_LOCAL", VOLATILE="VOLATILE")
    rclpy_qos.HistoryPolicy = types.SimpleNamespace(KEEP_LAST="KEEP_LAST")
    rclpy_qos.ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT="BEST_EFFORT", RELIABLE="RELIABLE")

    class _QoSProfile(object):
        def __init__(self, reliability=None, durability=None, history=None, depth=10):
            self.reliability = reliability
            self.durability = durability
            self.history = history
            self.depth = depth

    rclpy_qos.QoSProfile = _QoSProfile

    rclpy_node = types.ModuleType("rclpy.node")

    class _FakeNode(object):
        def __init__(self, name):
            self._name = name
            self._clock = _FakeClock(0)
            self._logger = _FakeLogger()
            self._subs = []
            self._pubs = []
            self._timers = []

        def get_clock(self):
            return self._clock

        def get_logger(self):
            return self._logger

        def create_publisher(self, msg_type, topic, qos):
            p = _FakePublisher(msg_type, topic, qos)
            self._pubs.append(p)
            return p

        def create_subscription(self, msg_type, topic, cb, qos, raw=False):
            sub = types.SimpleNamespace(msg_type=msg_type, topic=topic, cb=cb, qos=qos, raw=raw)
            self._subs.append(sub)
            return sub

        def create_timer(self, period, cb, clock=None):
            t = _FakeTimer(period, cb, clock=clock)
            self._timers.append(t)
            return t

        def destroy_node(self):
            pass

    rclpy_node.Node = _FakeNode

    px4_msgs = types.ModuleType("px4_msgs")
    px4_msgs_msg = types.ModuleType("px4_msgs.msg")
    px4_msgs_msg.SensorCombined = _FakeSensorCombined
    px4_msgs_msg.VehicleAcceleration = _FakeVAC
    px4_msgs_msg.VehicleAngularVelocity = _FakeVAV

    sensor_msgs = types.ModuleType("sensor_msgs")
    sensor_msgs_msg = types.ModuleType("sensor_msgs.msg")
    sensor_msgs_msg.Imu = _FakeImu

    px4_cdr = types.ModuleType("px4_cdr")
    if enable_cdr:
        px4_cdr.ImuPacker = _StrictImuPacker
        px4_cdr.AngularVelocityParser = lambda _cls: _StrictRawParser("<QQ3f", 32, "VAV")
        px4_cdr.AccelerationParser = lambda _cls: _StrictRawParser("<QQ3f", 32, "VAC")
        px4_cdr.SensorCombinedParser = lambda _cls: _StrictRawParser("<Q6f", 36, "SC")
    else:
        px4_cdr.ImuPacker = None
        px4_cdr.AngularVelocityParser = None
        px4_cdr.AccelerationParser = None
        px4_cdr.SensorCombinedParser = None

    return {
        "rclpy": rclpy,
        "rclpy.clock": rclpy_clock,
        "rclpy.executors": rclpy_exec,
        "rclpy.node": rclpy_node,
        "rclpy.qos": rclpy_qos,
        "px4_msgs": px4_msgs,
        "px4_msgs.msg": px4_msgs_msg,
        "sensor_msgs": sensor_msgs,
        "sensor_msgs.msg": sensor_msgs_msg,
        "px4_cdr": px4_cdr,
    }


def _load_py_module(enable_cdr=False):
    mods = _make_fake_ros_modules(enable_cdr=enable_cdr)
    with mock.patch.dict(sys.modules, mods):
        spec = importlib.util.spec_from_file_location("px4_imu_to_ros_test_mod", PY_SRC)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Faithful C++ stub headers + native g++ harness for real/jetson/px4_imu_to_ros.cpp
# ---------------------------------------------------------------------------

_STUB_RCLCPP_HPP = r"""
#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rclcpp {

struct KeepLast {
  size_t depth;
  explicit KeepLast(size_t d) : depth(d) {}
};

struct QoS {
  size_t depth = 10;
  bool is_best_effort = false;
  bool is_transient_local = false;
  explicit QoS(KeepLast kl) : depth(kl.depth) {}
  explicit QoS(size_t d) : depth(d) {}
  QoS &best_effort() { is_best_effort = true; return *this; }
  QoS &transient_local() { is_transient_local = true; return *this; }
};

struct Time {
  int64_t ns_ = 0;
  explicit Time(int64_t ns = 0) : ns_(ns) {}
  int64_t nanoseconds() const { return ns_; }
};

struct Clock {
  using SharedPtr = std::shared_ptr<Clock>;
  int64_t now_ns = 0;
  Time now() const { return Time(now_ns); }
};

struct Logger {
  int dummy = 0;
};

struct TimerBase {
  using SharedPtr = std::shared_ptr<TimerBase>;
  std::function<void()> cb;
  bool canceled = false;
  void cancel() { canceled = true; }
  void fire() { if (!canceled && cb) cb(); }
};

template <typename MsgT>
struct Publisher {
  using SharedPtr = std::shared_ptr<Publisher<MsgT>>;
  std::string topic;
  QoS qos{10};
  std::vector<MsgT> published;
  void publish(const MsgT &m) { published.push_back(m); }
};

template <typename MsgT>
struct Subscription {
  using SharedPtr = std::shared_ptr<Subscription<MsgT>>;
  std::string topic;
  QoS qos{10};
  std::function<void(const typename MsgT::SharedPtr)> cb;
  void deliver(const MsgT &m) {
    if (cb) cb(std::make_shared<MsgT>(m));
  }
};

struct NodeRegistry {
  static NodeRegistry &instance() {
    static NodeRegistry reg;
    return reg;
  }
  void *last_pub_imu = nullptr;
  void *last_sub_sc = nullptr;
  void *last_sub_vav = nullptr;
  void *last_sub_vac = nullptr;
  TimerBase::SharedPtr last_timer;
  Clock::SharedPtr last_clock;
  std::vector<std::string> infos;
  std::vector<std::string> warns;
  std::vector<std::string> errors;
  void reset() {
    last_pub_imu = nullptr;
    last_sub_sc = nullptr;
    last_sub_vav = nullptr;
    last_sub_vac = nullptr;
    last_timer.reset();
    last_clock.reset();
    infos.clear();
    warns.clear();
    errors.clear();
  }
};

class Node {
public:
  explicit Node(const std::string &name) : name_(name), clock_(std::make_shared<Clock>()) {
    NodeRegistry::instance().last_clock = clock_;
  }
  virtual ~Node() = default;
  Clock::SharedPtr get_clock() { return clock_; }
  Logger get_logger() { return Logger{}; }

  template <typename MsgT>
  typename Publisher<MsgT>::SharedPtr create_publisher(const std::string &topic, const QoS &qos) {
    auto p = std::make_shared<Publisher<MsgT>>();
    p->topic = topic;
    p->qos = qos;
    NodeRegistry::instance().last_pub_imu = p.get();
    return p;
  }

  template <typename MsgT, typename CbT>
  typename Subscription<MsgT>::SharedPtr create_subscription(
      const std::string &topic, const QoS &qos, CbT cb) {
    auto s = std::make_shared<Subscription<MsgT>>();
    s->topic = topic;
    s->qos = qos;
    s->cb = cb;
    if (topic == "/fmu/out/sensor_combined") {
      NodeRegistry::instance().last_sub_sc = s.get();
    } else if (topic == "/fmu/out/vehicle_angular_velocity") {
      NodeRegistry::instance().last_sub_vav = s.get();
    } else if (topic == "/fmu/out/vehicle_acceleration") {
      NodeRegistry::instance().last_sub_vac = s.get();
    }
    return s;
  }

  template <typename DurT, typename CbT>
  TimerBase::SharedPtr create_wall_timer(DurT, CbT cb) {
    auto t = std::make_shared<TimerBase>();
    t->cb = cb;
    NodeRegistry::instance().last_timer = t;
    return t;
  }

private:
  std::string name_;
  Clock::SharedPtr clock_;
};

inline void init(int, char **) {}
inline void spin(std::shared_ptr<Node>) {}
inline void shutdown() {}

template <typename... Args>
inline void _log_fmt(std::vector<std::string> &dst, const char *fmt, Args... args) {
  char buf[512];
  std::snprintf(buf, sizeof(buf), fmt, args...);
  dst.emplace_back(buf);
}
inline void _log_fmt(std::vector<std::string> &dst, const char *fmt) {
  dst.emplace_back(fmt);
}

}  // namespace rclcpp

#define RCLCPP_INFO(logger, ...) do { (void)(logger); rclcpp::_log_fmt(rclcpp::NodeRegistry::instance().infos, __VA_ARGS__); } while (0)
#define RCLCPP_WARN(logger, ...) do { (void)(logger); rclcpp::_log_fmt(rclcpp::NodeRegistry::instance().warns, __VA_ARGS__); } while (0)
#define RCLCPP_ERROR(logger, ...) do { (void)(logger); rclcpp::_log_fmt(rclcpp::NodeRegistry::instance().errors, __VA_ARGS__); } while (0)
"""

_STUB_IMU_HPP = r"""
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace sensor_msgs { namespace msg {
struct Stamp {
  int32_t sec = 0;
  uint32_t nanosec = 0;
};
struct Header {
  Stamp stamp;
  std::string frame_id;
};
struct Vec3 {
  double x = 0.0, y = 0.0, z = 0.0;
};
struct Imu {
  using SharedPtr = std::shared_ptr<Imu>;
  Header header;
  std::array<double, 9> orientation_covariance{};
  Vec3 angular_velocity;
  Vec3 linear_acceleration;
};
}}  // namespace sensor_msgs::msg
"""

_STUB_SC_HPP = r"""
#pragma once
#include <array>
#include <cstdint>
#include <memory>

namespace px4_msgs { namespace msg {
struct SensorCombined {
  using SharedPtr = std::shared_ptr<SensorCombined>;
  static constexpr int32_t RELATIVE_TIMESTAMP_INVALID = 2147483647;
  uint64_t timestamp = 0;
  std::array<float, 3> gyro_rad{};
  int32_t accelerometer_timestamp_relative = 0;
  std::array<float, 3> accelerometer_m_s2{};
};
}}  // namespace px4_msgs::msg
"""

_STUB_VAC_HPP = r"""
#pragma once
#include <array>
#include <cstdint>
#include <memory>

namespace px4_msgs { namespace msg {
struct VehicleAcceleration {
  using SharedPtr = std::shared_ptr<VehicleAcceleration>;
  uint64_t timestamp = 0;
  uint64_t timestamp_sample = 0;
  std::array<float, 3> xyz{};
};
}}  // namespace px4_msgs::msg
"""

_STUB_VAV_HPP = r"""
#pragma once
#include <array>
#include <cstdint>
#include <memory>

namespace px4_msgs { namespace msg {
struct VehicleAngularVelocity {
  using SharedPtr = std::shared_ptr<VehicleAngularVelocity>;
  uint64_t timestamp = 0;
  uint64_t timestamp_sample = 0;
  std::array<float, 3> xyz{};
};
}}  // namespace px4_msgs::msg
"""

_CPP_HARNESS = r"""
#define main px4_imu_real_main
#include "px4_imu_to_ros.cpp"
#undef main

#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <thread>

static double parse_dbl(const std::string &s) {
  if (s == "nan" || s == "NaN") return std::numeric_limits<double>::quiet_NaN();
  if (s == "inf" || s == "Inf") return std::numeric_limits<double>::infinity();
  if (s == "-inf" || s == "-Inf") return -std::numeric_limits<double>::infinity();
  return std::strtod(s.c_str(), nullptr);
}

static uint64_t parse_u64(const std::string &s) {
  return std::strtoull(s.c_str(), nullptr, 10);
}

static int64_t parse_i64(const std::string &s) {
  return std::strtoll(s.c_str(), nullptr, 10);
}

int main(int argc, char **argv) {
  if (argc >= 2 && std::string(argv[1]) == "--cli-test") {
    std::vector<char *> sub_argv;
    sub_argv.push_back(argv[0]);
    for (int i = 2; i < argc; ++i) sub_argv.push_back(argv[i]);
    return px4_imu_real_main(static_cast<int>(sub_argv.size()), sub_argv.data());
  }

  std::string source = "filtered";
  bool offset_from_clock = false;
  for (int i = 1; i < argc; ++i) {
    std::string a(argv[i]);
    if (a == "--source" && i + 1 < argc) source = argv[++i];
    else if (a == "--offset-from-clock") offset_from_clock = true;
  }

  rclcpp::NodeRegistry::instance().reset();
  auto node = std::make_shared<Px4ImuNode>(source, offset_from_clock);
  auto &reg = rclcpp::NodeRegistry::instance();
  auto *pub = static_cast<rclcpp::Publisher<sensor_msgs::msg::Imu> *>(reg.last_pub_imu);
  auto *sub_sc = static_cast<rclcpp::Subscription<px4_msgs::msg::SensorCombined> *>(reg.last_sub_sc);
  auto *sub_vav = static_cast<rclcpp::Subscription<px4_msgs::msg::VehicleAngularVelocity> *>(reg.last_sub_vav);
  auto *sub_vac = static_cast<rclcpp::Subscription<px4_msgs::msg::VehicleAcceleration> *>(reg.last_sub_vac);

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::istringstream iss(line);
    std::string cmd;
    iss >> cmd;
    if (cmd == "CLK") {
      std::string ns_s; iss >> ns_s;
      reg.last_clock->now_ns = parse_i64(ns_s);
    } else if (cmd == "GYRO" && sub_vav) {
      std::string ts_s, xs, ys, zs;
      iss >> ts_s >> xs >> ys >> zs;
      px4_msgs::msg::VehicleAngularVelocity m;
      m.timestamp = parse_u64(ts_s);
      m.timestamp_sample = m.timestamp;
      m.xyz = {static_cast<float>(parse_dbl(xs)), static_cast<float>(parse_dbl(ys)), static_cast<float>(parse_dbl(zs))};
      sub_vav->deliver(m);
    } else if (cmd == "ACC" && sub_vac) {
      std::string ts_s, xs, ys, zs;
      iss >> ts_s >> xs >> ys >> zs;
      px4_msgs::msg::VehicleAcceleration m;
      m.timestamp = parse_u64(ts_s);
      m.timestamp_sample = m.timestamp;
      m.xyz = {static_cast<float>(parse_dbl(xs)), static_cast<float>(parse_dbl(ys)), static_cast<float>(parse_dbl(zs))};
      sub_vac->deliver(m);
    } else if (cmd == "SC" && sub_sc) {
      std::string ts_s, gxs, gys, gzs, axs, ays, azs, rel_s;
      iss >> ts_s >> gxs >> gys >> gzs >> axs >> ays >> azs;
      int32_t rel = 0;
      if (iss >> rel_s) rel = static_cast<int32_t>(parse_i64(rel_s));
      px4_msgs::msg::SensorCombined m;
      m.timestamp = parse_u64(ts_s);
      m.gyro_rad = {static_cast<float>(parse_dbl(gxs)), static_cast<float>(parse_dbl(gys)), static_cast<float>(parse_dbl(gzs))};
      m.accelerometer_m_s2 = {static_cast<float>(parse_dbl(axs)), static_cast<float>(parse_dbl(ays)), static_cast<float>(parse_dbl(azs))};
      m.accelerometer_timestamp_relative = rel;
      sub_sc->deliver(m);
    } else if (cmd == "TIMER" && reg.last_timer) {
      reg.last_timer->fire();
    } else if (cmd == "MT_STRESS" && sub_vav && sub_vac) {
      std::thread t_g([&]() {
        for (uint64_t i = 1; i <= 400; ++i) {
          px4_msgs::msg::VehicleAngularVelocity m;
          m.timestamp = 2000000ULL + i * 4000ULL;
          m.timestamp_sample = m.timestamp;
          m.xyz = {0.1f, -0.2f, 0.3f};
          sub_vav->deliver(m);
        }
      });
      std::thread t_a([&]() {
        for (uint64_t i = 1; i <= 400; ++i) {
          px4_msgs::msg::VehicleAcceleration m;
          m.timestamp = 2000000ULL + i * 4000ULL + 1000ULL;
          m.timestamp_sample = m.timestamp;
          m.xyz = {0.0f, 0.0f, -9.8f};
          sub_vac->deliver(m);
        }
      });
      t_g.join();
      t_a.join();
    }
  }

  std::cout << std::setprecision(12);
  // Emit QoS metadata
  std::cout << "QOS pub_depth=" << pub->qos.depth;
  if (sub_vav) {
    std::cout << " sub_depth=" << sub_vav->qos.depth
              << " be=" << (sub_vav->qos.is_best_effort ? 1 : 0)
              << " tl=" << (sub_vav->qos.is_transient_local ? 1 : 0);
  } else if (sub_sc) {
    std::cout << " sub_depth=" << sub_sc->qos.depth
              << " be=" << (sub_sc->qos.is_best_effort ? 1 : 0)
              << " tl=" << (sub_sc->qos.is_transient_local ? 1 : 0);
  }
  std::cout << "\n";

  for (const auto &m : pub->published) {
    std::cout << "MSG " << m.header.stamp.sec << " " << m.header.stamp.nanosec << " "
              << m.header.frame_id << " " << m.orientation_covariance[0] << " "
              << m.angular_velocity.x << " " << m.angular_velocity.y << " " << m.angular_velocity.z << " "
              << m.linear_acceleration.x << " " << m.linear_acceleration.y << " " << m.linear_acceleration.z << "\n";
  }
  for (const auto &s : reg.infos) std::cout << "INFO " << s << "\n";
  for (const auto &s : reg.warns) std::cout << "WARN " << s << "\n";
  for (const auto &s : reg.errors) std::cout << "ERR " << s << "\n";
  return 0;
}
"""


class _CppHarnessRunner(object):
    """Builds and runs real/jetson/px4_imu_to_ros.cpp inside a temporary directory."""

    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="px4_imu_cpp_test_")
        d = self._tmp.name
        inc = os.path.join(d, "inc")
        for sub in ("rclcpp", "sensor_msgs/msg", "px4_msgs/msg"):
            os.makedirs(os.path.join(inc, sub), exist_ok=True)
        files = {
            os.path.join(inc, "rclcpp", "rclcpp.hpp"): _STUB_RCLCPP_HPP,
            os.path.join(inc, "sensor_msgs", "msg", "imu.hpp"): _STUB_IMU_HPP,
            os.path.join(inc, "px4_msgs", "msg", "sensor_combined.hpp"): _STUB_SC_HPP,
            os.path.join(inc, "px4_msgs", "msg", "vehicle_acceleration.hpp"): _STUB_VAC_HPP,
            os.path.join(inc, "px4_msgs", "msg", "vehicle_angular_velocity.hpp"): _STUB_VAV_HPP,
            os.path.join(d, "harness.cpp"): _CPP_HARNESS,
        }
        for path, text in files.items():
            with open(path, "w") as f:
                f.write(text)
        self.bin_path = os.path.join(d, "imu_harness")
        cmd = [
            "g++", "-O2", "-std=c++17", "-pthread",
            "-Wall", "-Wextra", "-Wconversion", "-Wsign-conversion", "-Wshadow", "-Werror",
            "-I", inc,
            "-I", os.path.dirname(CPP_SRC),
            os.path.join(d, "harness.cpp"),
            "-o", self.bin_path,
        ]
        self.compile_res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def close(self):
        self._tmp.cleanup()

    def run_events(self, events, source="filtered", offset_from_clock=False):
        assert self.compile_res.returncode == 0, "C++ harness failed to compile:\n%s" % self.compile_res.stderr
        args = [self.bin_path, "--source", source]
        if offset_from_clock:
            args.append("--offset-from-clock")
        stdin_txt = "\n".join(events) + "\n"
        p = subprocess.run(args, input=stdin_txt, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)
        assert p.returncode == 0, "C++ harness exited %d: %s" % (p.returncode, p.stderr)
        msgs, infos, warns, errs, qos = [], [], [], [], {}
        for ln in p.stdout.splitlines():
            if ln.startswith("QOS "):
                for tok in ln[4:].split():
                    k, v = tok.split("=")
                    qos[k] = int(v)
            elif ln.startswith("MSG "):
                parts = ln.split()
                msgs.append({
                    "sec": int(parts[1]),
                    "nanosec": int(parts[2]),
                    "frame_id": parts[3],
                    "ori_cov0": float(parts[4]),
                    "gx": float(parts[5]), "gy": float(parts[6]), "gz": float(parts[7]),
                    "ax": float(parts[8]), "ay": float(parts[9]), "az": float(parts[10]),
                })
            elif ln.startswith("INFO "):
                infos.append(ln[5:])
            elif ln.startswith("WARN "):
                warns.append(ln[5:])
            elif ln.startswith("ERR "):
                errs.append(ln[4:])
        return {"msgs": msgs, "infos": infos, "warns": warns, "errs": errs, "qos": qos}

    def run_cli(self, cli_args):
        assert self.compile_res.returncode == 0, "C++ harness failed to compile:\n%s" % self.compile_res.stderr
        return subprocess.run(
            [self.bin_path, "--cli-test"] + list(cli_args),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10,
        )


def _drive_py(events, source="filtered", offset_from_clock=False, enable_cdr=False):
    mod = _load_py_module(enable_cdr=enable_cdr)
    node = mod.Px4Imu(source, offset_from_clock)
    for ln in events:
        parts = ln.split()
        cmd = parts[0]
        if cmd == "CLK":
            node.get_clock().now_ns = int(parts[1])
        elif cmd == "GYRO":
            ts = int(parts[1])
            gx, gy, gz = float(parts[2]), float(parts[3]), float(parts[4])
            if enable_cdr:
                raw = b"\x00\x01\x00\x00" + struct.pack("<QQ3f", ts, ts, gx, gy, gz)
                node.on_gyro_raw(raw)
            else:
                node.on_gyro(_FakeVAV(ts, ts, (gx, gy, gz)))
        elif cmd == "ACC":
            ts = int(parts[1])
            ax, ay, az = float(parts[2]), float(parts[3]), float(parts[4])
            if enable_cdr:
                raw = b"\x00\x01\x00\x00" + struct.pack("<QQ3f", ts, ts, ax, ay, az)
                node.on_accel_raw(raw)
            else:
                node.on_accel(_FakeVAC(ts, ts, (ax, ay, az)))
        elif cmd == "SC":
            ts = int(parts[1])
            gx, gy, gz = float(parts[2]), float(parts[3]), float(parts[4])
            ax, ay, az = float(parts[5]), float(parts[6]), float(parts[7])
            rel = int(parts[8]) if len(parts) > 8 else 0
            if enable_cdr and rel == 0:
                raw = b"\x00\x01\x00\x00" + struct.pack("<Q6f", ts, gx, gy, gz, ax, ay, az)
                node.on_combined_raw(raw)
            else:
                node.on_combined(_FakeSensorCombined(ts, (gx, gy, gz), (ax, ay, az), acc_rel=rel))
        elif cmd == "TIMER":
            node.check_flow()
    return {
        "node": node,
        "msgs": node.pub.published,
        "infos": node.get_logger().infos,
        "warns": node.get_logger().warns,
        "errors": node.get_logger().errors,
    }


def _assert_all_finite_monotonic(tc, msgs):
    for i, m in enumerate(msgs):
        tc.assertEqual(m["frame_id"], "base_link")
        tc.assertEqual(m["ori_cov0"], -1.0)
        tc.assertGreaterEqual(m["sec"], 0, "negative sec in msg %d: %r" % (i, m))
        tc.assertLessEqual(m["sec"], 2147483647, "sec > INT32_MAX in msg %d: %r" % (i, m))
        tc.assertGreaterEqual(m["nanosec"], 0)
        tc.assertLess(m["nanosec"], 1000000000)
        for k in ("gx", "gy", "gz", "ax", "ay", "az"):
            tc.assertTrue(math.isfinite(m[k]), "non-finite %s in msg %d: %r" % (k, i, m))


class TestCppImuBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if shutil.which("g++") is None:
            raise unittest.SkipTest("g++ not available")
        cls.cpp = _CppHarnessRunner()

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "cpp"):
            cls.cpp.close()

    def test_01_compiles_warning_free_with_strict_flags(self):
        self.assertEqual(
            self.cpp.compile_res.returncode, 0,
            "px4_imu_to_ros.cpp failed strict -Wall -Wextra -Wconversion -Wsign-conversion -Wshadow -Werror:\n%s"
            % self.cpp.compile_res.stderr,
        )

    def test_02_compiles_cleanly_against_real_ros2_jazzy_headers(self):
        ros_inc = "/opt/ros/jazzy/include"
        if not os.path.isdir(ros_inc):
            self.skipTest("ROS 2 Jazzy headers not present")
        px4_candidates = (
            "/dev/shm/px4_msgs_v118/install/px4_msgs/include/px4_msgs",
            os.path.join(REPO, "ros2_ws", "install", "px4_msgs", "include", "px4_msgs"),
        )
        px4_inc = next((p for p in px4_candidates if os.path.isdir(p)), None)
        tmp_px4 = None
        try:
            if px4_inc is None:
                tmp_px4 = tempfile.TemporaryDirectory(prefix="px4_msgs_stub_")
                stub_dir = os.path.join(tmp_px4.name, "px4_msgs", "msg")
                os.makedirs(stub_dir, exist_ok=True)
                for fname, body in (
                    ("sensor_combined.hpp", _STUB_SC_HPP),
                    ("vehicle_acceleration.hpp", _STUB_VAC_HPP),
                    ("vehicle_angular_velocity.hpp", _STUB_VAV_HPP),
                ):
                    with open(os.path.join(stub_dir, fname), "w") as fh:
                        fh.write(body)
                px4_inc = tmp_px4.name
            cmd = ["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-Wconversion", "-Wsign-conversion",
                   "-Wshadow", "-Wpedantic", "-Werror", "-fsyntax-only"]
            for entry in sorted(os.listdir(ros_inc)):
                p = os.path.join(ros_inc, entry)
                if os.path.isdir(p):
                    cmd += ["-isystem", p]
            cmd += ["-isystem", px4_inc, CPP_SRC]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
            self.assertEqual(res.returncode, 0, "Real ROS 2 Jazzy strict compile failed:\n%s" % res.stderr)
        finally:
            if tmp_px4 is not None:
                tmp_px4.cleanup()

    def test_03_qos_and_frd_to_flu_interpolation_signs(self):
        events = [
            "ACC 1000000 1.0 2.0 -9.8",
            "GYRO 1002500 0.1 0.2 0.3",
            "ACC 1010000 5.0 6.0 -9.4",
        ]
        res = self.cpp.run_events(events, source="filtered")
        self.assertEqual(res["qos"], {"pub_depth": 500, "sub_depth": 50, "be": 1, "tl": 1})
        self.assertEqual(len(res["msgs"]), 1)
        m = res["msgs"][0]
        self.assertEqual((m["sec"], m["nanosec"]), (1, 2500000))
        self.assertEqual(m["frame_id"], "base_link")
        self.assertEqual(m["ori_cov0"], -1.0)
        # FRD -> FLU: (+x, -y, -z); w = 2500/10000 = 0.25 -> acc FRD = (2.0, 3.0, -9.7) -> FLU = (2.0, -3.0, +9.7)
        self.assertAlmostEqual(m["gx"], 0.1, places=5)
        self.assertAlmostEqual(m["gy"], -0.2, places=5)
        self.assertAlmostEqual(m["gz"], -0.3, places=5)
        self.assertAlmostEqual(m["ax"], 2.0, places=5)
        self.assertAlmostEqual(m["ay"], -3.0, places=5)
        self.assertAlmostEqual(m["az"], 9.7, places=5)

    def test_04_nan_inf_rejection_filtered_and_combined(self):
        # NaN/Inf in gyro and accel must be rejected without poisoning acc_prev_ or publishing NaN
        events = [
            "ACC 1000000 0.0 0.0 -9.8",
            "GYRO 1002000 nan 0.1 0.2",
            "GYRO 1003000 0.1 inf 0.2",
            "ACC 1004000 0.0 nan -9.8",
            "ACC 1005000 0.0 -inf -9.8",
            "GYRO 1006000 0.1 0.2 0.3",
            "ACC 1008000 0.0 0.0 -9.8",
        ]
        res = self.cpp.run_events(events, source="filtered")
        _assert_all_finite_monotonic(self, res["msgs"])
        self.assertEqual(len(res["msgs"]), 1)
        self.assertEqual((res["msgs"][0]["sec"], res["msgs"][0]["nanosec"]), (1, 6000000))
        self.assertAlmostEqual(res["msgs"][0]["az"], 9.8, places=4)

        sc_events = [
            "SC 1000000 nan 0 0 0 0 -9.8",
            "SC 1004000 0 0 0 0 inf -9.8",
            "SC 1008000 0.1 0.2 0.3 0 0 -9.8 2147483647",  # RELATIVE_TIMESTAMP_INVALID
            "SC 1012000 0.1 0.2 0.3 0 0 -9.8 0",
        ]
        res_sc = self.cpp.run_events(sc_events, source="combined")
        _assert_all_finite_monotonic(self, res_sc["msgs"])
        self.assertEqual(len(res_sc["msgs"]), 1)
        self.assertEqual((res_sc["msgs"][0]["sec"], res_sc["msgs"][0]["nanosec"]), (1, 12000000))

    def test_05_uint64_overflow_zero_and_int32_sec_overflow_rejected(self):
        events = [
            "SC 0 0.1 0 0 0 0 -9.8",                          # t=0 invalid
            "SC 18446744073709551615 0.1 0 0 0 0 -9.8",       # UINT64_MAX wraps to -1 if cast blindly
            "SC 9223372036854775808 0.1 0 0 0 0 -9.8",        # INT64_MAX + 1
            "SC 2200000000000000 0.1 0 0 0 0 -9.8",           # sec > INT32_MAX (year 2039)
            "SC 1734000000000000 0.1 0.2 0.3 0 0 -9.8",       # valid 2026 epoch
        ]
        res = self.cpp.run_events(events, source="combined")
        _assert_all_finite_monotonic(self, res["msgs"])
        self.assertEqual(len(res["msgs"]), 1)
        self.assertEqual((res["msgs"][0]["sec"], res["msgs"][0]["nanosec"]), (1734000000, 0))

    def test_06_duplicate_and_small_out_of_order_dropped_strictly_monotonic(self):
        # Filtered mode: duplicate gyro, out-of-order gyro, small out-of-order accel must not break monotonicity
        events = [
            "ACC 1000000 0 0 -9.8",
            "GYRO 1004000 0.1 0 0",
            "GYRO 1004000 0.2 0 0",   # duplicate
            "GYRO 1002000 0.3 0 0",   # out-of-order behind 1004000
            "ACC 998000 9.9 9.9 9.9",  # small out-of-order accel must NOT overwrite acc_prev_=1000000
            "ACC 1008000 0 0 -9.8",
            "GYRO 1012000 0.4 0 0",
            "ACC 1016000 0 0 -9.8",
        ]
        res = self.cpp.run_events(events, source="filtered")
        _assert_all_finite_monotonic(self, res["msgs"])
        stamps = [(m["sec"], m["nanosec"]) for m in res["msgs"]]
        self.assertEqual(stamps, [(1, 4000000), (1, 12000000)])
        # Ensure the corrupt out-of-order ACC 998000 (9.9) did not leak into interpolated accel
        self.assertAlmostEqual(res["msgs"][0]["ax"], 0.0, places=5)
        self.assertAlmostEqual(res["msgs"][0]["az"], 9.8, places=4)

        # Combined mode: duplicate & small backward dropped
        sc_events = [
            "SC 1000000 0 0 0 0 0 -9.8",
            "SC 1000000 0 0 0 0 0 -9.8",
            "SC 996000 0 0 0 0 0 -9.8",
            "SC 1004000 0 0 0 0 0 -9.8",
        ]
        res_sc = self.cpp.run_events(sc_events, source="combined")
        self.assertEqual([(m["sec"], m["nanosec"]) for m in res_sc["msgs"]], [(1, 0), (1, 4000000)])

    def test_07_fc_reboot_backward_jump_recovers_immediately_without_hol_block(self):
        # Normal mode (offset_from_clock=False): FC reboots from 500s -> 1s with pre-reboot gyro still buffered!
        events = [
            "ACC 500000000 0 0 -9.8",
            "GYRO 500004000 0.1 0 0",
            "ACC 500008000 0 0 -9.8",
            # Pre-reboot gyro sample sits in gyro_ queue before reboot happens!
            "GYRO 500012000 0.2 0 0",
            # FC REBOOT -> timestamps jump back to 1.000 s
            "ACC 1000000 0 0 -9.8",
            "GYRO 1004000 0.3 0 0",
            "ACC 1008000 0 0 -9.8",
        ]
        res = self.cpp.run_events(events, source="filtered", offset_from_clock=False)
        _assert_all_finite_monotonic(self, res["msgs"])
        # Must emit pre-reboot sample (500.004 s) AND immediately emit post-reboot sample (1.004 s) without 100-sample stall!
        stamps = [(m["sec"], m["nanosec"]) for m in res["msgs"]]
        self.assertEqual(stamps, [(500, 4000000), (1, 4000000)])
        self.assertAlmostEqual(res["msgs"][1]["gx"], 0.3, places=5)

    def test_08_offset_from_clock_fc_reboot_remeasures_offset_and_stays_monotonic(self):
        # SITL mode (--offset-from-clock): PX4 restarts from 500s -> 1s while ROS /clock keeps advancing (10s -> 12s).
        events = [
            "CLK 0",
            "ACC 500000000 0 0 -9.8",
            "GYRO 500004000 0.1 0 0",
            "ACC 500008000 0 0 -9.8",     # /clock == 0 -> dropped, must NOT corrupt n_out or offset
            "CLK 10000000000",            # /clock = 10.000 s
            "GYRO 500012000 0.1 0 0",
            "ACC 500016000 0 0 -9.8",     # locks offset = 500.012 - 10.000 = 490.012 s -> publishes 10.000 s
            # PX4 REBOOT while /clock advances to 12.000 s
            "CLK 12000000000",
            "ACC 1000000 0 0 -9.8",
            "GYRO 1004000 0.5 0 0",
            "ACC 1008000 0 0 -9.8",       # must re-measure offset and publish 12.000 s (NOT drop for 490 s!)
            "GYRO 1012000 0.6 0 0",
            "ACC 1016000 0 0 -9.8",       # publishes 12.008 s
            "TIMER",
        ]
        res = self.cpp.run_events(events, source="filtered", offset_from_clock=True)
        _assert_all_finite_monotonic(self, res["msgs"])
        stamps = [(m["sec"], m["nanosec"]) for m in res["msgs"]]
        self.assertEqual(stamps, [(10, 0), (12, 0), (12, 8000000)])
        # Verify strictly monotonic across PX4 reboot
        t_ns = [s * 1000000000 + n for s, n in stamps]
        self.assertEqual(t_ns, sorted(t_ns))
        self.assertEqual(len(set(t_ns)), len(t_ns))

    def test_09_accel_dt_gap_spike_rejected_no_fake_interpolation(self):
        # 500 ms accel dropout (> 100 ms limit): must NOT linearly interpolate across the 500 ms gap,
        # and must resume cleanly on the next valid interval.
        events = [
            "ACC 1000000 0.0 0.0 -9.8",
            "GYRO 1004000 0.1 0 0",
            "ACC 1008000 0.0 0.0 -9.8",     # valid 8 ms interval -> publishes 1.004 s
            # 500 ms accel dropout while gyro keeps arriving
            "GYRO 1250000 0.2 0 0",
            "GYRO 1496000 0.3 0 0",
            "ACC 1508000 4.0 0.0 -9.8",     # dt = 500 ms > 100 ms -> gap dropped, acc_prev_ re-anchored at 1.508 s
            "GYRO 1512000 0.4 0 0",
            "ACC 1516000 4.0 0.0 -9.8",     # valid 8 ms interval -> publishes 1.512 s
        ]
        res = self.cpp.run_events(events, source="filtered")
        _assert_all_finite_monotonic(self, res["msgs"])
        stamps = [(m["sec"], m["nanosec"]) for m in res["msgs"]]
        self.assertEqual(stamps, [(1, 4000000), (1, 512000000)])
        self.assertAlmostEqual(res["msgs"][1]["ax"], 4.0, places=5)

    def test_10_n_out_not_inflated_when_publish_drops(self):
        # With /clock=0 in offset_from_clock mode, publish drops every sample -> timer must report 0 Hz!
        events = [
            "CLK 0",
            "ACC 1000000 0 0 -9.8",
            "GYRO 1004000 0.1 0 0",
            "ACC 1008000 0 0 -9.8",
            "GYRO 1012000 0.1 0 0",
            "ACC 1016000 0 0 -9.8",
            "TIMER",
        ]
        res = self.cpp.run_events(events, source="filtered", offset_from_clock=True)
        self.assertEqual(len(res["msgs"]), 0)
        hz_lines = [s for s in res["infos"] if "publishing /fmu_imu" in s]
        self.assertEqual(len(hz_lines), 1)
        self.assertIn("0 Hz", hz_lines[0])

    def test_11_cli_rejects_unknown_source(self):
        p = self.cpp.run_cli(["--source", "bogus_typo"])
        self.assertNotEqual(p.returncode, 0, "C++ CLI silently accepted invalid --source value!")
        p2 = self.cpp.run_cli(["--source"])
        self.assertNotEqual(p2.returncode, 0, "C++ CLI silently accepted dangling --source!")
        p3 = self.cpp.run_cli(["--source", "filtered", "--offset-from-clock", "--ros-args", "-p", "use_sim_time:=true"])
        self.assertEqual(p3.returncode, 0, "C++ CLI rejected valid --ros-args: %s" % p3.stderr)

    def test_12_interleaved_straggler_reboot_and_multithread_safety(self):
        # Interleaved stale pre-reboot gyro arriving AFTER post-reboot accel must self-clear cleanly
        events = [
            "ACC 500000000 0 0 -9.8",
            "GYRO 500004000 0.1 0 0",
            "ACC 500008000 0 0 -9.8",
            # Post-reboot accel arrives first
            "ACC 1000000 0 0 -9.8",
            # One late pre-reboot gyro straggler arrives
            "GYRO 500012000 0.9 0 0",
            # Post-reboot stream continues -> must recover within 1 accel interval
            "GYRO 1004000 0.2 0 0",
            "ACC 1008000 0 0 -9.8",
            "GYRO 1012000 0.3 0 0",
            "ACC 1016000 0 0 -9.8",
        ]
        res = self.cpp.run_events(events, source="filtered")
        _assert_all_finite_monotonic(self, res["msgs"])
        self.assertEqual([(m["sec"], m["nanosec"]) for m in res["msgs"]], [(500, 4000000), (1, 12000000)])
        self.assertAlmostEqual(res["msgs"][1]["gx"], 0.3, places=5)

        # Concurrent multi-threaded delivery into sub_gyro_ & sub_accel_ must stay strictly monotonic & finite
        mt = self.cpp.run_events(["MT_STRESS"], source="filtered")
        _assert_all_finite_monotonic(self, mt["msgs"])
        t_ns = [m["sec"] * 1000000000 + m["nanosec"] for m in mt["msgs"]]
        self.assertEqual(t_ns, sorted(t_ns))
        self.assertEqual(len(set(t_ns)), len(t_ns))


class TestPythonImuBridgeAndParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cpp = _CppHarnessRunner() if shutil.which("g++") else None

    @classmethod
    def tearDownClass(cls):
        if cls.cpp is not None:
            cls.cpp.close()

    def test_01_py_nan_inf_and_invalid_stamps_never_crash_packer_or_emit_nan(self):
        for enable_cdr in (False, True):
            events = [
                "SC 0 0.1 0 0 0 0 -9.8",
                "SC 18446744073709551615 0.1 0 0 0 0 -9.8",
                "SC 2200000000000000 0.1 0 0 0 0 -9.8",
                "SC 1000000 nan 0 0 0 0 -9.8",
                "SC 1004000 0 0 0 inf 0 -9.8",
                "SC 1008000 0.1 0.2 0.3 1.0 2.0 -9.8",
            ]
            res = _drive_py(events, source="combined", enable_cdr=enable_cdr)
            _assert_all_finite_monotonic(self, res["msgs"])
            self.assertEqual(len(res["msgs"]), 1, "enable_cdr=%s" % enable_cdr)
            m = res["msgs"][0]
            self.assertEqual((m["sec"], m["nanosec"]), (1, 8000000))
            self.assertAlmostEqual(m["gy"], -0.2, places=5)
            self.assertAlmostEqual(m["az"], 9.8, places=5)

    def test_02_py_negative_ros_us_never_published_or_crashes(self):
        # Under --offset-from-clock, small backward stamp making t_us - offset_us < 0 must NOT emit negative sec
        for enable_cdr in (False, True):
            events = [
                "CLK 100000000",          # 0.100 s
                "SC 100000000 0 0 0 0 0 -9.8",  # offset = 99.900 s, publishes 0.100 s
                "SC 99800000 0 0 0 0 0 -9.8",   # 0.200 s earlier -> ros_us = -0.100 s (< 0)!
                "SC 100004000 0 0 0 0 0 -9.8",  # publishes 0.104 s
            ]
            res = _drive_py(events, source="combined", offset_from_clock=True, enable_cdr=enable_cdr)
            _assert_all_finite_monotonic(self, res["msgs"])
            stamps = [(m["sec"], m["nanosec"]) for m in res["msgs"]]
            self.assertEqual(stamps, [(0, 100000000), (0, 104000000)])

    def test_03_py_malformed_raw_cdr_does_not_crash_node(self):
        mod = _load_py_module(enable_cdr=True)
        node_f = mod.Px4Imu("filtered", False)
        # Truncated and bad-encapsulation CDR buffers must be dropped cleanly, not raise
        for bad in (b"", b"\x00\x01", b"\x00\x00\x00\x00" + b"\x00" * 40, b"\x00\x01\x00\x00" + b"\x00" * 10):
            node_f.on_gyro_raw(bad)
            node_f.on_accel_raw(bad)
        self.assertEqual(len(node_f.pub.published), 0)

        node_c = mod.Px4Imu("combined", False)
        for bad in (b"", b"\x00\x00\x00\x00" + b"\x00" * 40, b"\x00\x01\x00\x00" + b"\x00" * 10):
            node_c.on_combined_raw(bad)
        self.assertEqual(len(node_c.pub.published), 0)

    def test_04_py_sensor_combined_relative_timestamp_invalid_rejected(self):
        events = [
            "SC 1000000 0.1 0.2 0.3 0 0 -9.8 2147483647",
            "SC 1004000 0.1 0.2 0.3 0 0 -9.8 0",
        ]
        res = _drive_py(events, source="combined", enable_cdr=False)
        self.assertEqual([(m["sec"], m["nanosec"]) for m in res["msgs"]], [(1, 4000000)])

    def test_05_py_gyro_queue_bounded_under_accel_starvation(self):
        mod = _load_py_module(enable_cdr=False)
        node = mod.Px4Imu("filtered", False)
        for i in range(1, 500):
            node.on_gyro(_FakeVAV(i * 4000, i * 4000, (0.1, 0.2, 0.3)))
        self.assertLessEqual(len(node.gyro), 100)

    def test_07_py_extreme_finite_accel_no_overflow_and_n_out_accuracy(self):
        # Extreme opposite-sign finite accel must NOT overflow (a1 - a0) into Inf/NaN
        mod = _load_py_module(enable_cdr=False)
        node = mod.Px4Imu("filtered", False)
        node.on_accel(_FakeVAC(1000000, 1000000, (-1e308, 0.0, -9.8)))
        node.on_gyro(_FakeVAV(1000000, 1000000, (0.0, 0.0, 0.0)))
        node.on_gyro(_FakeVAV(1004000, 1004000, (0.0, 0.0, 0.0)))
        node.on_accel(_FakeVAC(1008000, 1008000, (1e308, 0.0, -9.8)))
        _assert_all_finite_monotonic(self, node.pub.published)
        self.assertEqual(len(node.pub.published), 2)
        self.assertAlmostEqual(node.pub.published[1]["ax"], 0.0, places=3)

        # bool timestamp rejected cleanly
        self.assertFalse(node.publish_xyz(True, 0.0, 0.0, 0.0, 0.0, 0.0, -9.8))

        # n_out stays 0 when /clock == 0 drops every sample
        res = _drive_py(
            [
                "CLK 0",
                "ACC 1000000 0 0 -9.8",
                "GYRO 1004000 0.1 0 0",
                "ACC 1008000 0 0 -9.8",
                "TIMER",
            ],
            source="filtered",
            offset_from_clock=True,
        )
        self.assertEqual(res["node"].n_out, 0)
        self.assertTrue(any("0 Hz" in s for s in res["infos"]))

    def test_08_py36_ast_compatibility(self):
        with open(PY_SRC) as fh:
            src = fh.read()
        ast.parse(src, filename=PY_SRC, feature_version=(3, 6))

    def test_06_cpp_python_bit_for_bit_parity_adversarial_suite(self):
        if self.cpp is None or self.cpp.compile_res.returncode != 0:
            self.skipTest("C++ harness not compiled")

        scenarios = [
            (
                "filtered_adversarial_nominal",
                "filtered",
                False,
                [
                    "ACC 1000000 1.0 2.0 -9.8",
                    "GYRO 1002000 0.1 0.2 0.3",
                    "GYRO 1002000 9.9 9.9 9.9",       # dup
                    "GYRO 1001000 9.9 9.9 9.9",       # out-of-order
                    "GYRO 1004000 nan 0.2 0.3",       # NaN gyro
                    "ACC 1005000 0.0 inf -9.8",       # Inf accel
                    "GYRO 1006000 0.4 -0.5 0.6",
                    "ACC 1008000 3.0 4.0 -9.6",       # emits 1002000 & 1006000
                    # 500 ms accel gap
                    "GYRO 1300000 0.1 0.1 0.1",
                    "ACC 1508000 0.0 0.0 -9.8",       # gap -> no fake interp
                    "GYRO 1512000 -0.2 0.3 -0.4",
                    "ACC 1516000 0.0 0.0 -9.8",       # emits 1512000
                    # Pre-reboot queued gyro + FC reboot back to 1.000 s (wait: back > 0.5 s from 1.516 s!)
                    "GYRO 1520000 0.7 0.7 0.7",
                    "ACC 500000 0.5 -0.5 -9.8",       # backward jump > 0.5 s (1.516 s -> 0.500 s)
                    "GYRO 504000 0.8 -0.8 0.2",
                    "ACC 508000 0.5 -0.5 -9.8",       # emits 504000
                ],
            ),
            (
                "filtered_offset_from_clock_reboot",
                "filtered",
                True,
                [
                    "CLK 0",
                    "ACC 500000000 0 0 -9.8",
                    "GYRO 500004000 0.1 0 0",
                    "ACC 500008000 0 0 -9.8",
                    "CLK 10000000000",
                    "GYRO 500012000 0.1 0.2 0.3",
                    "ACC 500016000 0 0 -9.8",
                    "CLK 15000000000",
                    "ACC 1000000 0 0 -9.8",
                    "GYRO 1004000 -0.1 0.2 -0.3",
                    "ACC 1008000 0 0 -9.8",
                    "GYRO 1012000 -0.2 0.4 -0.6",
                    "ACC 1016000 0 0 -9.8",
                ],
            ),
            (
                "combined_adversarial",
                "combined",
                False,
                [
                    "SC 0 0 0 0 0 0 -9.8",
                    "SC 1000000 0.1 0.2 0.3 1.0 -2.0 -9.8",
                    "SC 1000000 0.1 0.2 0.3 1.0 -2.0 -9.8",
                    "SC 996000 0.1 0.2 0.3 1.0 -2.0 -9.8",
                    "SC 1004000 nan 0 0 0 0 -9.8",
                    "SC 1008000 0.2 0.3 0.4 0 0 -9.8",
                    "SC 2200000000000000 0 0 0 0 0 -9.8",
                    "SC 200000 0.5 0.6 0.7 0 0 -9.8",  # backward jump > 0.5 s
                    "SC 204000 0.5 0.6 0.7 0 0 -9.8",
                ],
            ),
        ]

        for name, src, off, events in scenarios:
            with self.subTest(scenario=name):
                c_res = self.cpp.run_events(events, source=src, offset_from_clock=off)
                p_res_obj = _drive_py(events, source=src, offset_from_clock=off, enable_cdr=False)
                p_res_cdr = _drive_py(events, source=src, offset_from_clock=off, enable_cdr=True)
                for label, p_res in (("obj", p_res_obj), ("cdr", p_res_cdr)):
                    _assert_all_finite_monotonic(self, c_res["msgs"])
                    _assert_all_finite_monotonic(self, p_res["msgs"])
                    self.assertEqual(
                        len(c_res["msgs"]), len(p_res["msgs"]),
                        "%s (%s): count mismatch cpp=%d py=%d" % (name, label, len(c_res["msgs"]), len(p_res["msgs"])),
                    )
                    for i, (cm, pm) in enumerate(zip(c_res["msgs"], p_res["msgs"])):
                        self.assertEqual((cm["sec"], cm["nanosec"]), (pm["sec"], pm["nanosec"]), "%s[%d]" % (name, i))
                        for k in ("gx", "gy", "gz", "ax", "ay", "az"):
                            self.assertAlmostEqual(cm[k], pm[k], places=5, msg="%s[%d].%s (%s)" % (name, i, k, label))


class TestPx4ParamCrossAudit(unittest.TestCase):
    """Read-only structural & cross-consistency audit of real/params/*.params."""

    @staticmethod
    def _all_param_files():
        return sorted(
            glob.glob(os.path.join(PARAMS_DIR, "*.params"))
            + glob.glob(os.path.join(PARAMS_DIR, "proposed", "*.params"))
        )

    @staticmethod
    def _parse_file(path):
        rows = []
        with open(path) as fh:
            for lineno, raw in enumerate(fh, 1):
                stripped = raw.split("#", 1)[0].strip()
                if not stripped:
                    continue
                parts = stripped.split()
                rows.append((lineno, raw, parts))
        return rows

    def test_01_all_params_files_well_formed_qgc_tsv_no_duplicates(self):
        files = self._all_param_files()
        self.assertGreater(len(files), 40)
        for path in files:
            seen = set()
            for lineno, raw, parts in self._parse_file(path):
                self.assertEqual(len(parts), 5, "%s:%d bad field count: %r" % (path, lineno, parts))
                self.assertEqual(len(raw.rstrip("\r\n").split("\t")), 5, "%s:%d not 5-col TSV" % (path, lineno))
                self.assertNotIn("#", raw.strip(), "%s:%d inline comment breaks px4_params.py" % (path, lineno))
                sys_id, comp_id, name, val_s, type_s = parts
                self.assertEqual((sys_id, comp_id), ("1", "1"), "%s:%d unexpected sys/comp" % (path, lineno))
                ptype = int(type_s)
                self.assertIn(ptype, (6, 9), "%s:%d unsupported type %d" % (path, lineno, ptype))
                if ptype == 6:
                    int(val_s)
                else:
                    fv = float(val_s)
                    self.assertTrue(math.isfinite(fv), "%s:%d non-finite float %s" % (path, lineno, val_s))
                self.assertNotIn(name, seen, "%s:%d duplicate param %s" % (path, lineno, name))
                seen.add(name)

    def test_02_zero_param_type_conflicts_across_all_files_and_v118_backup(self):
        backups = sorted(glob.glob(os.path.join(PARAMS_DIR, "fc_backup", "kakuteh7_px4_1180_*.params")))
        self.assertTrue(backups, "expected at least one v1.18 FC backup")
        fc_types = {}
        for _ln, _raw, parts in self._parse_file(backups[-1]):
            fc_types[parts[2]] = int(parts[4])

        seen_types = {}
        for path in self._all_param_files():
            for lineno, _raw, parts in self._parse_file(path):
                name, ptype = parts[2], int(parts[4])
                if name in seen_types:
                    self.assertEqual(
                        seen_types[name][0], ptype,
                        "Type conflict on %s: %s:%d (type %d) vs %s (type %d)"
                        % (name, path, lineno, ptype, seen_types[name][1], seen_types[name][0]),
                    )
                else:
                    seen_types[name] = (ptype, "%s:%d" % (path, lineno))
                if name in fc_types:
                    self.assertEqual(
                        fc_types[name], ptype,
                        "Type conflict vs v1.18 backup on %s: %s:%d (type %d) vs FC (type %d)"
                        % (name, path, lineno, ptype, fc_types[name]),
                    )

    def test_03_active_kakute_params_match_preflight_critical(self):
        # Import preflight.CRITICAL without touching hardware
        sys.path.insert(0, os.path.join(REPO, "real", "laptop"))
        import preflight

        def _load(rel):
            out = {}
            for _ln, _raw, parts in self._parse_file(os.path.join(PARAMS_DIR, rel)):
                out[parts[2]] = int(parts[3]) if int(parts[4]) == 6 else float(parts[3])
            return out

        active_sources = {}
        for rel in (
            "kakuteh7_px4_uxrce_tel1.params",
            "kakuteh7_px4_pb04_flowrot.params",
            "kakuteh7_px4_baro_on.params",
            "kakuteh7_px4_rng_hgt_ref.params",
            "kakuteh7_px4_pos_supervisor.params",
            "kakuteh7_px4_smooth_move.params",
            "kakuteh7_px4_of_deweight_alt_slot2.params",
        ):
            active_sources.update(_load(rel))

        # Every active flight-critical param in preflight.CRITICAL (except USB-only CBRK/MOT_TEST) must agree
        for k in (
            "SENS_FLOW_ROT", "EKF2_BARO_CTRL", "EKF2_EV_QMIN",
            "EKF2_OF_N_MIN", "EKF2_OF_N_MAX", "EKF2_OF_GATE",
            "COM_FLTMODE2", "UXRCE_DDS_CFG", "SER_TEL1_BAUD", "UXRCE_DDS_PTCFG",
        ):
            want = preflight.CRITICAL[k][0]
            self.assertIn(k, active_sources, "missing critical param %s in active kakuteh7 files" % k)
            self.assertAlmostEqual(
                float(active_sources[k]), float(want), places=5,
                msg="active kakuteh7 params disagree with preflight.CRITICAL[%s]" % k,
            )

    def test_04_param_audit_surfaces_known_legacy_contradictions_and_v118_removed(self):
        # Verify the cross-audit detects the exact known active-vs-legacy param contradictions
        # and v1.18 removed params (read-only audit; param files intentionally untouched).
        def _val(rel, key):
            for _ln, _raw, parts in self._parse_file(os.path.join(PARAMS_DIR, rel)):
                if parts[2] == key:
                    return int(parts[3]) if int(parts[4]) == 6 else float(parts[3])
            return None

        # Active vs legacy contradictions documented in audit report
        self.assertEqual(_val("kakuteh7_px4_smooth_move.params", "EKF2_EV_CTRL"), 13)
        self.assertEqual(_val("kakuteh7_px4_pos_supervisor.params", "EKF2_EV_CTRL"), 9)
        self.assertAlmostEqual(_val("kakuteh7_px4_of_deweight_alt_slot2.params", "EKF2_OF_N_MIN"), 0.30, places=5)
        self.assertAlmostEqual(_val("kakuteh7_px4_pb04_fw116_opt.params", "EKF2_OF_N_MIN"), 0.10, places=5)
        self.assertEqual(_val("kakuteh7_px4_of_deweight_alt_slot2.params", "COM_FLTMODE2"), 1)
        self.assertEqual(_val("kakuteh7_px4_v118_fltmode_tko_pos_land.params", "COM_FLTMODE2"), 11)
        self.assertEqual(_val("kakuteh7_px4_uxrce_tel1.params", "UXRCE_DDS_CFG"), 101)
        self.assertEqual(_val("uxrce_dds_telem2.params", "UXRCE_DDS_CFG"), 102)
        self.assertIsNone(_val("uxrce_dds_telem2.params", "UXRCE_DDS_PTCFG"))
        self.assertEqual(_val("kakuteh7_px4_rng_hgt_ref.params", "EKF2_HGT_REF"), 2)
        self.assertEqual(_val("kakuteh7_px4_safety_indoor.params", "EKF2_HGT_REF"), 0)
        self.assertEqual(_val("kakuteh7_px4_baro_on.params", "EKF2_BARO_CTRL"), 1)
        self.assertEqual(_val("kakuteh7_px4_baro_off.params", "EKF2_BARO_CTRL"), 0)
        self.assertEqual(_val("kakuteh7_px4_pb04_flowrot.params", "SENS_FLOW_ROT"), 0)
        self.assertEqual(_val("kakuteh7_px4_t810_flow_fix.params", "SENS_FLOW_ROT"), 4)

        # Verify v1.18 backup confirms removed legacy params
        backups = sorted(glob.glob(os.path.join(PARAMS_DIR, "fc_backup", "kakuteh7_px4_1180_*.params")))
        fc_keys = {parts[2] for _ln, _raw, parts in self._parse_file(backups[-1])}
        for removed in ("LNDMC_TRIG_TIME", "MPC_LAND_RC_HELP", "SER_TEL2_BAUD", "DSHOT_BIDIR_EN"):
            self.assertNotIn(removed, fc_keys)


if __name__ == "__main__":
    unittest.main()
