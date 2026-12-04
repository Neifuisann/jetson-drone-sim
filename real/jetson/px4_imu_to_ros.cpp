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
//
// Built in Dockerfile.vio (and testable locally on Jazzy):
//   g++ -O3 -std=c++17 real/jetson/px4_imu_to_ros.cpp -o px4_imu_to_ros ...
#include <cmath>
#include <cstdint>
#include <deque>
#include <iostream>
#include <memory>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <px4_msgs/msg/sensor_combined.hpp>
#include <px4_msgs/msg/vehicle_acceleration.hpp>
#include <px4_msgs/msg/vehicle_angular_velocity.hpp>

struct Sample3 {
  uint64_t t_us;
  double x, y, z;
};

class Px4ImuNode : public rclcpp::Node {
public:
  Px4ImuNode(const std::string &source, bool offset_from_clock)
      : Node("px4_imu_to_ros"), has_offset_(!offset_from_clock) {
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
            publish_flu(s->timestamp, s->gyro_rad[0], s->gyro_rad[1], s->gyro_rad[2],
                        s->accelerometer_m_s2[0], s->accelerometer_m_s2[1], s->accelerometer_m_s2[2]);
          });
    } else {
      sub_gyro_ = create_subscription<px4_msgs::msg::VehicleAngularVelocity>(
          "/fmu/out/vehicle_angular_velocity", qos,
          [this](const px4_msgs::msg::VehicleAngularVelocity::SharedPtr s) {
            n_gyro_++;
            gyro_.push_back({s->timestamp_sample, s->xyz[0], s->xyz[1], s->xyz[2]});
            while (gyro_.size() > 100) {
              gyro_.pop_front();
            }
          });
      sub_accel_ = create_subscription<px4_msgs::msg::VehicleAcceleration>(
          "/fmu/out/vehicle_acceleration", qos,
          [this](const px4_msgs::msg::VehicleAcceleration::SharedPtr s) {
            n_acc_++;
            Sample3 curr{s->timestamp_sample, s->xyz[0], s->xyz[1], s->xyz[2]};
            if (!has_acc_prev_) {
              acc_prev_ = curr;
              has_acc_prev_ = true;
              return;
            }
            if (curr.t_us <= acc_prev_.t_us) {
              acc_prev_ = curr;
              return;
            }
            const Sample3 prev = acc_prev_;
            acc_prev_ = curr;
            const double inv_dt = 1.0 / static_cast<double>(curr.t_us - prev.t_us);
            const double dax = curr.x - prev.x;
            const double day = curr.y - prev.y;
            const double daz = curr.z - prev.z;
            while (!gyro_.empty() && gyro_.front().t_us <= curr.t_us) {
              const Sample3 g = gyro_.front();
              gyro_.pop_front();
              if (g.t_us < prev.t_us) {
                continue;
              }
              const double w = static_cast<double>(g.t_us - prev.t_us) * inv_dt;
              publish_flu(g.t_us, g.x, g.y, g.z, prev.x + w * dax, prev.y + w * day, prev.z + w * daz);
              n_out_++;
            }
          });
      flow_timer_ = create_wall_timer(std::chrono::seconds(10), [this]() {
        flow_timer_->cancel();
        if (n_gyro_ == 0 || n_acc_ == 0) {
          RCLCPP_WARN(get_logger(),
                      "received %zu vehicle_angular_velocity / %zu vehicle_acceleration "
                      "messages in 10 s: are both in PX4's DDS topic list?",
                      n_gyro_, n_acc_);
        } else {
          RCLCPP_INFO(get_logger(), "publishing /fmu_imu, %.0f Hz (C++)", n_out_ / 10.0);
        }
      });
    }
    RCLCPP_INFO(get_logger(), "source: %s (C++)", source.c_str());
  }

private:
  void publish_flu(uint64_t t_us, double gx, double gy, double gz, double ax, double ay, double az) {
    int64_t ros_us = 0;
    if (!has_offset_) {
      int64_t now_us = get_clock()->now().nanoseconds() / 1000;
      if (now_us == 0) {
        return;
      }
      offset_us_ = static_cast<int64_t>(t_us) - now_us;
      has_offset_ = true;
      RCLCPP_INFO(get_logger(), "PX4 time - ROS time = %.4f s (removed from stamps)", offset_us_ / 1e6);
    }
    ros_us = static_cast<int64_t>(t_us) - offset_us_;
    if (ros_us < 0) {
      return;
    }
    msg_.header.stamp.sec = static_cast<int32_t>(ros_us / 1000000);
    msg_.header.stamp.nanosec = static_cast<uint32_t>((ros_us % 1000000) * 1000);
    // FRD -> FLU
    msg_.angular_velocity.x = gx;
    msg_.angular_velocity.y = -gy;
    msg_.angular_velocity.z = -gz;
    msg_.linear_acceleration.x = ax;
    msg_.linear_acceleration.y = -ay;
    msg_.linear_acceleration.z = -az;
    pub_->publish(msg_);
  }

  bool has_offset_ = true;
  int64_t offset_us_ = 0;
  bool has_acc_prev_ = false;
  Sample3 acc_prev_{0, 0.0, 0.0, 0.0};
  std::deque<Sample3> gyro_;
  size_t n_gyro_ = 0, n_acc_ = 0, n_out_ = 0;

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
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--source" && i + 1 < argc) {
      source = argv[++i];
    } else if (arg == "--offset-from-clock") {
      offset_from_clock = true;
    }
  }
  rclcpp::init(argc, argv);
  auto node = std::make_shared<Px4ImuNode>(source, offset_from_clock);
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
