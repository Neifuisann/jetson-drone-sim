// Fast C++ replacement for scripts/px4_imu_to_ros.py on the Jetson Nano (docs/vio-px4.md).
// Why: in Python 3.6 rclpy, handling ~245 Hz VehicleAngularVelocity + ~100-250 Hz VehicleAcceleration
// and publishing 245 Hz sensor_msgs/Imu burned 68 % of a Nano core (35 % even with raw CDR) due to
// rclpy's per-wakeup WaitSet rebuild. This single-file C++ node uses < 2 % of a core.
//
// Behaviour matches scripts/px4_imu_to_ros.py identically:
//   --source filtered (default): /fmu/out/vehicle_angular_velocity + /fmu/out/vehicle_acceleration
//                                -> linear accel interpolation at each gyro timestamp_sample, FRD -> FLU
//   --source combined:           /fmu/out/sensor_combined -> FRD -> FLU
//   --offset-from-clock:         SITL mode: measure PX4-to-ROS /clock offset once and remove it
//   --no-clock-trim:             publish PX4's stamps as they come (see ClockTrim; the Python version has no trim)
//
// Built in Dockerfile.vio (and testable locally on Jazzy):
//   g++ -O3 -std=c++17 real/jetson/px4_imu_to_ros.cpp -o px4_imu_to_ros ...
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <px4_msgs/msg/sensor_combined.hpp>
#include <px4_msgs/msg/vehicle_acceleration.hpp>
#include <px4_msgs/msg/vehicle_angular_velocity.hpp>

// Takes the slow error of PX4's clock sync out of the IMU stamps.
// Why: PX4 v1.18 takes one time-sync sample per second, but its filter (Timesync.cpp, gains 0.003) was made for about ten.
// The FC's crystal runs 40-60 ppm off the Jetson's, so the offset falls behind: right at start-up, 7-11 ms too late after
// 3-7 min, right again after 20 min. All 43 recordings of 2026-12-16..24 show it: IMU data "arrives" up to 9 ms before it was
// measured. OpenVINS then has 20-24 ms between camera and gyro where Kalibr found 9.8 (docs/calibration.md).
// How: a message cannot arrive sooner than its transport takes. The smallest (arrival - stamp) of the last 10 s is
// that transport time (kTransportUs) plus the clock error, and load on the Jetson only delays messages, it does not lower
// the smallest one much. The trim follows with at most 2 ms/s so that the stamps never step.
// An error over 50 ms is no drift (a clock was set): no trim then.
class ClockTrim {
public:
  static constexpr int64_t kTransportUs = 3000;  // bags right after start-up: 3.4-4.6 ms, less the hop to the recorder
  static constexpr int64_t kMaxUs = 50000;
  static constexpr int64_t kSlewUsPerS = 2000;
  static constexpr size_t kSeconds = 10;

  // arrival and stamp of one message, us on the same clock -> what to add to the stamp, us
  int64_t update(int64_t arrival_us, int64_t stamp_us) {
    const int64_t lat = arrival_us - stamp_us;
    const int64_t sec = arrival_us / 1000000;
    if (!has_sec_ || sec < sec_ || sec > sec_ + 5) {  // first message, a pause, or a clock that was set
      mins_.clear();
      has_sec_ = true;
      sec_ = sec;
      cur_ = lat;
      last_us_ = arrival_us;
    } else if (sec != sec_) {
      mins_.push_back(cur_);
      while (mins_.size() > kSeconds) {
        mins_.pop_front();
      }
      sec_ = sec;
      cur_ = lat;
    } else if (lat < cur_) {
      cur_ = lat;
    }
    int64_t goal = 0;
    if (mins_.size() >= 3) {
      int64_t lo = mins_.front();
      for (const int64_t m : mins_) {
        lo = m < lo ? m : lo;
      }
      goal = lo - kTransportUs;
      if (goal > kMaxUs || goal < -kMaxUs) {
        goal = 0;
      }
    } else {
      goal = trim_us();
    }
    const int64_t dt = arrival_us > last_us_ ? arrival_us - last_us_ : 0;
    last_us_ = arrival_us;
    const double step = static_cast<double>(kSlewUsPerS) * 1e-6 * static_cast<double>(dt < 100000 ? dt : 100000);
    const double err = static_cast<double>(goal) - trim_;
    trim_ += err > step ? step : (err < -step ? -step : err);
    return trim_us();
  }
  int64_t trim_us() const { return static_cast<int64_t>(trim_); }

private:
  std::deque<int64_t> mins_;
  bool has_sec_ = false;
  int64_t sec_ = 0, cur_ = 0, last_us_ = 0;
  double trim_ = 0.0;
};

struct Sample3 {
  uint64_t t_us;
  double x, y, z;
};

namespace {

constexpr size_t kMaxGyroQueue = 100;
constexpr uint64_t kMaxAccelDtUs = 100000ULL;    // 100 ms max accel interpolation span
constexpr uint64_t kBackwardJumpUs = 500000ULL;  // > 0.5 s backward step = FC reboot / clock reset
constexpr uint64_t kMaxValidUs = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
constexpr int64_t kMaxStampSec = static_cast<int64_t>(std::numeric_limits<int32_t>::max());

inline bool finite3(double x, double y, double z) {
  return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
}

inline bool valid_raw_us(uint64_t t_us) {
  return t_us > 0ULL && t_us <= kMaxValidUs;
}

}  // namespace

class Px4ImuNode : public rclcpp::Node {
public:
  Px4ImuNode(const std::string &source, bool offset_from_clock, bool clock_trim = true)
      : Node("px4_imu_to_ros"),
        offset_from_clock_(offset_from_clock),
        clock_trim_(clock_trim && !offset_from_clock),
        has_offset_(!offset_from_clock) {
    rclcpp::QoS qos(rclcpp::KeepLast(50));
    qos.best_effort();
    qos.transient_local();

    pub_ = create_publisher<sensor_msgs::msg::Imu>("/fmu_imu", rclcpp::QoS(500));
    msg_.header.frame_id = "base_link";
    msg_.orientation_covariance[0] = -1.0;

    if (source == "combined") {
      sub_combined_ = create_subscription<px4_msgs::msg::SensorCombined>(
          "/fmu/out/sensor_combined", qos,
          [this](const px4_msgs::msg::SensorCombined::SharedPtr s) {
            std::lock_guard<std::mutex> lock(mtx_);
            if (s->accelerometer_timestamp_relative ==
                px4_msgs::msg::SensorCombined::RELATIVE_TIMESTAMP_INVALID) {
              n_drop_nan_++;
              if (should_warn_locked()) {
                RCLCPP_WARN(get_logger(), "dropping sensor_combined with RELATIVE_TIMESTAMP_INVALID (total=%zu)",
                            n_drop_nan_);
              }
              return;
            }
            if (publish_flu_locked(s->timestamp, s->gyro_rad[0], s->gyro_rad[1], s->gyro_rad[2],
                                   s->accelerometer_m_s2[0], s->accelerometer_m_s2[1],
                                   s->accelerometer_m_s2[2])) {
              n_out_++;
            }
          });
      // sensor_combined stays untrimmed: it is not used on the drone
    } else {
      sub_gyro_ = create_subscription<px4_msgs::msg::VehicleAngularVelocity>(
          "/fmu/out/vehicle_angular_velocity", qos,
          [this](const px4_msgs::msg::VehicleAngularVelocity::SharedPtr s) {
            std::lock_guard<std::mutex> lock(mtx_);
            n_gyro_++;
            const uint64_t t = s->timestamp_sample;
            const double gx = static_cast<double>(s->xyz[0]);
            const double gy = static_cast<double>(s->xyz[1]);
            const double gz = static_cast<double>(s->xyz[2]);
            if (!valid_raw_us(t)) {
              n_drop_stamp_++;
              if (should_warn_locked()) {
                RCLCPP_WARN(get_logger(), "dropping gyro with invalid timestamp_sample=%llu (total=%zu)",
                            static_cast<unsigned long long>(t), n_drop_stamp_);
              }
              return;
            }
            if (!finite3(gx, gy, gz)) {
              n_drop_nan_++;
              if (should_warn_locked()) {
                RCLCPP_WARN(get_logger(), "dropping non-finite gyro sample (total=%zu)", n_drop_nan_);
              }
              return;
            }
            if (has_last_gyro_ && t <= last_gyro_t_us_) {
              const uint64_t back_us = last_gyro_t_us_ - t;
              if (back_us > kBackwardJumpUs) {
                reset_stream_state_locked("gyro", back_us);
              } else {
                n_drop_nonmono_++;
                return;
              }
            }
            last_gyro_t_us_ = t;
            has_last_gyro_ = true;
            trim_clock_locked(t);
            gyro_.push_back({t, gx, gy, gz});
            while (gyro_.size() > kMaxGyroQueue) {
              gyro_.pop_front();
            }
          });
      sub_accel_ = create_subscription<px4_msgs::msg::VehicleAcceleration>(
          "/fmu/out/vehicle_acceleration", qos,
          [this](const px4_msgs::msg::VehicleAcceleration::SharedPtr s) {
            std::lock_guard<std::mutex> lock(mtx_);
            n_acc_++;
            const uint64_t t = s->timestamp_sample;
            const double ax = static_cast<double>(s->xyz[0]);
            const double ay = static_cast<double>(s->xyz[1]);
            const double az = static_cast<double>(s->xyz[2]);
            if (!valid_raw_us(t)) {
              n_drop_stamp_++;
              if (should_warn_locked()) {
                RCLCPP_WARN(get_logger(), "dropping accel with invalid timestamp_sample=%llu (total=%zu)",
                            static_cast<unsigned long long>(t), n_drop_stamp_);
              }
              return;
            }
            if (!finite3(ax, ay, az)) {
              n_drop_nan_++;
              if (should_warn_locked()) {
                RCLCPP_WARN(get_logger(), "dropping non-finite accel sample (total=%zu)", n_drop_nan_);
              }
              return;
            }
            const Sample3 curr{t, ax, ay, az};
            if (!has_acc_prev_) {
              acc_prev_ = curr;
              has_acc_prev_ = true;
              return;
            }
            if (curr.t_us <= acc_prev_.t_us) {
              const uint64_t back_us = acc_prev_.t_us - curr.t_us;
              if (back_us > kBackwardJumpUs) {
                reset_stream_state_locked("accel", back_us);
                acc_prev_ = curr;
                has_acc_prev_ = true;
              } else {
                n_drop_nonmono_++;
              }
              return;
            }
            const uint64_t dt_us = curr.t_us - acc_prev_.t_us;
            if (dt_us > kMaxAccelDtUs) {
              n_drop_gap_++;
              if (should_warn_locked()) {
                RCLCPP_WARN(get_logger(), "accel gap %.3f s (> %.3f s), skipping interpolation (total=%zu)",
                            static_cast<double>(dt_us) / 1e6, static_cast<double>(kMaxAccelDtUs) / 1e6,
                            n_drop_gap_);
              }
              while (!gyro_.empty() && gyro_.front().t_us < curr.t_us) {
                gyro_.pop_front();
              }
              acc_prev_ = curr;
              return;
            }
            const Sample3 prev = acc_prev_;
            acc_prev_ = curr;
            const double inv_dt = 1.0 / static_cast<double>(dt_us);
            while (!gyro_.empty() && gyro_.front().t_us <= curr.t_us) {
              const Sample3 g = gyro_.front();
              gyro_.pop_front();
              if (g.t_us < prev.t_us) {
                continue;
              }
              const double w = static_cast<double>(g.t_us - prev.t_us) * inv_dt;
              const double omw = 1.0 - w;
              const double iax = omw * prev.x + w * curr.x;
              const double iay = omw * prev.y + w * curr.y;
              const double iaz = omw * prev.z + w * curr.z;
              if (publish_flu_locked(g.t_us, g.x, g.y, g.z, iax, iay, iaz)) {
                n_out_++;
              }
            }
          });
      flow_timer_ = create_wall_timer(std::chrono::seconds(10), [this]() {
        std::lock_guard<std::mutex> lock(mtx_);
        flow_timer_->cancel();
        if (n_gyro_ == 0 || n_acc_ == 0) {
          RCLCPP_WARN(get_logger(),
                      "received %zu vehicle_angular_velocity / %zu vehicle_acceleration "
                      "messages in 10 s: are both in PX4's DDS topic list?",
                      n_gyro_, n_acc_);
        } else {
          RCLCPP_INFO(get_logger(), "publishing /fmu_imu, %.0f Hz (C++)",
                      static_cast<double>(n_out_) / 10.0);
        }
      });
    }
    RCLCPP_INFO(get_logger(), "source: %s (C++)", source.c_str());
  }

private:
  bool should_warn_locked() {
    const auto now = std::chrono::steady_clock::now();
    if (!has_warn_ || (now - last_warn_) >= std::chrono::seconds(2)) {
      has_warn_ = true;
      last_warn_ = now;
      return true;
    }
    return false;
  }

  void trim_clock_locked(uint64_t t_us) {
    if (!clock_trim_) {
      return;
    }
    const int64_t now_us = std::chrono::duration_cast<std::chrono::microseconds>(
                               std::chrono::system_clock::now().time_since_epoch()).count();
    trim_us_ = trim_.update(now_us, static_cast<int64_t>(t_us));
    const auto now = std::chrono::steady_clock::now();
    if (now - last_trim_log_ >= std::chrono::seconds(60)) {
      last_trim_log_ = now;
      RCLCPP_INFO(get_logger(), "FC clock error taken out of the IMU stamps: %.1f ms", static_cast<double>(-trim_us_) / 1e3);
    }
  }

  void reset_stream_state_locked(const char *tag, uint64_t back_us) {
    gyro_.clear();
    has_last_gyro_ = false;
    last_gyro_t_us_ = 0;
    has_acc_prev_ = false;
    has_last_raw_ = false;
    last_raw_t_us_ = 0;
    if (offset_from_clock_) {
      has_offset_ = false;
      offset_us_ = 0;
    } else {
      has_last_pub_ = false;
      last_pub_us_ = 0;
    }
    n_resets_++;
    if (should_warn_locked()) {
      RCLCPP_WARN(get_logger(), "%s backward timestamp jump %.3f s (reset #%zu): clearing IMU buffers",
                  tag, static_cast<double>(back_us) / 1e6, n_resets_);
    }
  }

  bool publish_flu_locked(uint64_t t_us, double gx, double gy, double gz, double ax, double ay, double az) {
    if (!valid_raw_us(t_us)) {
      n_drop_stamp_++;
      if (should_warn_locked()) {
        RCLCPP_WARN(get_logger(), "dropping sample with invalid timestamp=%llu (total=%zu)",
                    static_cast<unsigned long long>(t_us), n_drop_stamp_);
      }
      return false;
    }
    if (!finite3(gx, gy, gz) || !finite3(ax, ay, az)) {
      n_drop_nan_++;
      if (should_warn_locked()) {
        RCLCPP_WARN(get_logger(), "dropping non-finite IMU sample (total=%zu)", n_drop_nan_);
      }
      return false;
    }
    if (has_last_raw_ && t_us <= last_raw_t_us_) {
      const uint64_t back_us = last_raw_t_us_ - t_us;
      if (back_us > kBackwardJumpUs) {
        n_resets_++;
        if (offset_from_clock_) {
          has_offset_ = false;
          offset_us_ = 0;
        } else {
          has_last_pub_ = false;
          last_pub_us_ = 0;
        }
        if (should_warn_locked()) {
          RCLCPP_WARN(get_logger(), "stream backward timestamp jump %.3f s (reset #%zu)",
                      static_cast<double>(back_us) / 1e6, n_resets_);
        }
      } else {
        n_drop_nonmono_++;
        return false;
      }
    }

    const int64_t t_i64 = static_cast<int64_t>(t_us);
    if (!has_offset_) {
      const int64_t now_us = get_clock()->now().nanoseconds() / 1000;
      if (now_us <= 0) {
        return false;
      }
      offset_us_ = t_i64 - now_us;
      has_offset_ = true;
      RCLCPP_INFO(get_logger(), "PX4 time - ROS time = %.4f s (removed from stamps)",
                  static_cast<double>(offset_us_) / 1e6);
    }

    if (offset_us_ < 0 && t_i64 > std::numeric_limits<int64_t>::max() + offset_us_) {
      n_drop_stamp_++;
      if (should_warn_locked()) {
        RCLCPP_WARN(get_logger(), "dropping IMU sample: timestamp overflow after offset (total=%zu)",
                    n_drop_stamp_);
      }
      return false;
    }
    const int64_t ros_us = t_i64 - offset_us_ + trim_us_;
    if (ros_us < 0) {
      n_drop_stamp_++;
      if (should_warn_locked()) {
        RCLCPP_WARN(get_logger(), "dropping IMU sample: negative ROS stamp %lld us (total=%zu)",
                    static_cast<long long>(ros_us), n_drop_stamp_);
      }
      return false;
    }
    const int64_t sec64 = ros_us / 1000000;
    if (sec64 > kMaxStampSec) {
      n_drop_stamp_++;
      if (should_warn_locked()) {
        RCLCPP_WARN(get_logger(), "dropping IMU sample: stamp sec %lld exceeds int32 max (total=%zu)",
                    static_cast<long long>(sec64), n_drop_stamp_);
      }
      return false;
    }

    if (has_last_pub_ && ros_us <= last_pub_us_) {
      const uint64_t pub_back_us = static_cast<uint64_t>(last_pub_us_ - ros_us);
      if (pub_back_us > kBackwardJumpUs) {
        n_resets_++;
        if (should_warn_locked()) {
          RCLCPP_WARN(get_logger(), "ROS clock backward jump %.3f s (reset #%zu)",
                      static_cast<double>(pub_back_us) / 1e6, n_resets_);
        }
      } else {
        n_drop_nonmono_++;
        return false;
      }
    }

    last_raw_t_us_ = t_us;
    has_last_raw_ = true;
    last_pub_us_ = ros_us;
    has_last_pub_ = true;

    msg_.header.stamp.sec = static_cast<int32_t>(sec64);
    msg_.header.stamp.nanosec = static_cast<uint32_t>((ros_us % 1000000) * 1000);
    // FRD -> FLU
    msg_.angular_velocity.x = gx;
    msg_.angular_velocity.y = -gy;
    msg_.angular_velocity.z = -gz;
    msg_.linear_acceleration.x = ax;
    msg_.linear_acceleration.y = -ay;
    msg_.linear_acceleration.z = -az;
    pub_->publish(msg_);
    return true;
  }

  std::mutex mtx_;
  bool offset_from_clock_ = false;
  bool clock_trim_ = true;
  ClockTrim trim_;
  int64_t trim_us_ = 0;
  std::chrono::steady_clock::time_point last_trim_log_{};
  bool has_offset_ = true;
  int64_t offset_us_ = 0;
  bool has_acc_prev_ = false;
  Sample3 acc_prev_{0, 0.0, 0.0, 0.0};
  bool has_last_gyro_ = false;
  uint64_t last_gyro_t_us_ = 0;
  bool has_last_raw_ = false;
  uint64_t last_raw_t_us_ = 0;
  bool has_last_pub_ = false;
  int64_t last_pub_us_ = 0;
  std::deque<Sample3> gyro_;
  size_t n_gyro_ = 0, n_acc_ = 0, n_out_ = 0;
  size_t n_drop_nan_ = 0, n_drop_stamp_ = 0, n_drop_nonmono_ = 0, n_drop_gap_ = 0, n_resets_ = 0;
  bool has_warn_ = false;
  std::chrono::steady_clock::time_point last_warn_{};

  sensor_msgs::msg::Imu msg_;
  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr pub_;
  rclcpp::Subscription<px4_msgs::msg::SensorCombined>::SharedPtr sub_combined_;
  rclcpp::Subscription<px4_msgs::msg::VehicleAngularVelocity>::SharedPtr sub_gyro_;
  rclcpp::Subscription<px4_msgs::msg::VehicleAcceleration>::SharedPtr sub_accel_;
  rclcpp::TimerBase::SharedPtr flow_timer_;
};

int main(int argc, char **argv) {
  std::string source = "filtered";
  bool offset_from_clock = false;
  bool clock_trim = true;
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--ros-args") {
      break;
    }
    if (arg == "--source") {
      if (i + 1 >= argc) {
        std::cerr << "px4_imu_to_ros: --source requires an argument ('filtered' or 'combined')\n";
        return 2;
      }
      source = argv[++i];
    } else if (arg == "--offset-from-clock") {
      offset_from_clock = true;
    } else if (arg == "--no-clock-trim") {
      clock_trim = false;
    }
  }
  if (source != "filtered" && source != "combined") {
    std::cerr << "px4_imu_to_ros: invalid --source '" << source
              << "' (expected 'filtered' or 'combined')\n";
    return 2;
  }
  rclcpp::init(argc, argv);
  auto node = std::make_shared<Px4ImuNode>(source, offset_from_clock, clock_trim);
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
