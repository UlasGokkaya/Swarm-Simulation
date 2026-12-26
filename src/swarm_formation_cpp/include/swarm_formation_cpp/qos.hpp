#pragma once

#include <array>
#include <cmath>
#include <cstdint>

#include <rclcpp/rclcpp.hpp>

namespace swarm::qos {

inline rclcpp::QoS telemetry_qos() {
  return rclcpp::QoS(rclcpp::KeepLast(1)).best_effort().durability_volatile();
}

inline rclcpp::QoS formation_cmd_qos() {
  return rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local();
}

inline rclcpp::QoS status_qos() {
  return rclcpp::QoS(rclcpp::KeepLast(10)).reliable().durability_volatile();
}

inline rclcpp::QoS marker_qos() {
  return rclcpp::QoS(rclcpp::KeepLast(10)).reliable().durability_volatile();
}

inline std::array<double, 4> quat_from_yaw(double yaw) {
  const double half = yaw * 0.5;
  return {0.0, 0.0, std::sin(half), std::cos(half)};
}

inline double yaw_from_quat(double x, double y, double z, double w) {
  return std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

inline int64_t stamp_to_ns(int64_t sec, int64_t nanosec) {
  return sec * 1000000000LL + nanosec;
}

inline double ros_time_to_s(int64_t sec, int64_t nanosec) {
  return static_cast<double>(sec) + static_cast<double>(nanosec) * 1e-9;
}

template <typename Stamp>
inline int64_t stamp_to_ns(const Stamp& stamp) {
  return stamp_to_ns(static_cast<int64_t>(stamp.sec),
                     static_cast<int64_t>(stamp.nanosec));
}

template <typename Stamp>
inline double ros_time_to_s(const Stamp& stamp) {
  return ros_time_to_s(static_cast<int64_t>(stamp.sec),
                       static_cast<int64_t>(stamp.nanosec));
}

}  // namespace swarm::qos
