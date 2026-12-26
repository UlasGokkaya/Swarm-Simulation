#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <tuple>
#include <vector>

#include "swarm_formation_cpp/formation.hpp"

namespace swarm::kinematics {

using Vec2 = swarm::formation::Vec2;

inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kTwoPi = 2.0 * kPi;

inline double wrap_angle(double angle) {
  double wrapped = std::fmod(angle + kPi, kTwoPi);
  if (wrapped < 0.0) {
    wrapped += kTwoPi;
  }
  return wrapped - kPi;
}

inline Vec2 body_to_world_vel(const Vec2& vel_body, double yaw) {
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  return {
      c * vel_body.x - s * vel_body.y,
      s * vel_body.x + c * vel_body.y,
  };
}

inline Vec2 world_to_body_vel(const Vec2& vel_world, double yaw) {
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  return {
      c * vel_world.x + s * vel_world.y,
      -s * vel_world.x + c * vel_world.y,
  };
}

inline Vec2 saturate_velocity(const Vec2& vel, double v_max) {
  const double limit = std::max(v_max, 0.0);
  const double n = std::sqrt(vel.x * vel.x + vel.y * vel.y);
  if (n <= limit || n == 0.0) {
    return vel;
  }
  return vel * (limit / n);
}

inline Vec2 saturate_acceleration(
    const Vec2& vel_cmd,
    const Vec2& vel_prev,
    double a_max,
    double dt) {
  const Vec2 delta = vel_cmd - vel_prev;
  const double max_delta = std::max(a_max, 0.0) * std::max(dt, 0.0);
  const double n = std::sqrt(delta.x * delta.x + delta.y * delta.y);
  if (n <= max_delta || n == 0.0) {
    return vel_cmd;
  }
  return vel_prev + delta * (max_delta / n);
}

inline std::tuple<Vec2, Vec2, double, double> step_first_order_plant(
    const Vec2& pos,
    const Vec2& vel_world,
    double yaw,
    double yaw_rate,
    const Vec2& cmd_vel_world,
    double cmd_yaw_rate,
    double dt,
    double tau_v = 0.25,
    double tau_yaw = 0.15,
    double v_max = 3.0,
    double a_max = 4.0,
    double yaw_rate_max = 1.5) {
  Vec2 accel;
  if (tau_v > 0.0) {
    accel = (cmd_vel_world - vel_world) / tau_v;
  } else {
    accel = (cmd_vel_world - vel_world) / std::max(dt, 1e-9);
  }
  accel = saturate_velocity(accel, a_max);
  const Vec2 vel_new = saturate_velocity(vel_world + accel * dt, v_max);
  const Vec2 pos_new = pos + vel_new * dt;

  double yr_accel = 0.0;
  if (tau_yaw > 0.0) {
    yr_accel = (cmd_yaw_rate - yaw_rate) / tau_yaw;
  } else {
    yr_accel = (cmd_yaw_rate - yaw_rate) / std::max(dt, 1e-9);
  }
  const double yr_raw = yaw_rate + yr_accel * dt;
  const double yr_new = std::min(
      std::max(yr_raw, -yaw_rate_max), yaw_rate_max);
  const double yaw_new = wrap_angle(yaw + yr_new * dt);

  return {pos_new, vel_new, yaw_new, yr_new};
}

inline std::tuple<Vec2, double, int, bool> compute_leader_waypoint_cmd(
    const Vec2& pos_xy,
    double yaw,
    double yaw_rate,
    const std::vector<Vec2>& waypoints,
    int wp_index,
    double speed = 1.0,
    double yaw_rate_max = 0.2,
    double yaw_accel_max = 0.3,
    double acceptance_radius = 1.5,
    bool loop = true,
    double dt = 0.02,
    double k_yaw = 1.5) {
  const int n = static_cast<int>(waypoints.size());
  if (n == 0) {
    return {Vec2{0.0, 0.0}, 0.0, wp_index, true};
  }

  int idx = 0;
  if (loop) {
    idx = ((wp_index % n) + n) % n;
  } else {
    idx = std::max(0, std::min(wp_index, n - 1));
  }

  bool finished = false;
  int advances = 0;
  while (swarm::formation::norm(waypoints[static_cast<std::size_t>(idx)] -
                                pos_xy) < acceptance_radius) {
    if (loop) {
      idx = (idx + 1) % n;
      ++advances;
      if (advances >= n) {
        break;
      }
    } else {
      if (idx >= n - 1) {
        finished = true;
        break;
      }
      ++idx;
      ++advances;
    }
  }

  const double max_step = std::max(yaw_accel_max, 0.0) * std::max(dt, 0.0);
  if (finished) {
    const double raw_delta = 0.0 - yaw_rate;
    const double delta =
        std::min(std::max(raw_delta, -max_step), max_step);
    const double cmd_yaw_rate_raw = yaw_rate + delta;
    const double cmd_yaw_rate = std::min(
        std::max(cmd_yaw_rate_raw, -yaw_rate_max), yaw_rate_max);
    return {Vec2{0.0, 0.0}, cmd_yaw_rate, idx, true};
  }

  const Vec2 to_wp = waypoints[static_cast<std::size_t>(idx)] - pos_xy;
  const double desired_yaw = std::atan2(to_wp.y, to_wp.x);
  const double yaw_err = wrap_angle(desired_yaw - yaw);
  const double raw_yaw_rate = k_yaw * yaw_err;
  const double limited = std::min(
      std::max(raw_yaw_rate, -yaw_rate_max), yaw_rate_max);
  const double delta_raw = limited - yaw_rate;
  const double delta = std::min(std::max(delta_raw, -max_step), max_step);
  const double cmd_yaw_rate_raw = yaw_rate + delta;
  const double cmd_yaw_rate = std::min(
      std::max(cmd_yaw_rate_raw, -yaw_rate_max), yaw_rate_max);

  const Vec2 cmd_vel_xy = speed * Vec2{std::cos(yaw), std::sin(yaw)};
  return {cmd_vel_xy, cmd_yaw_rate, idx, false};
}

}  // namespace swarm::kinematics
