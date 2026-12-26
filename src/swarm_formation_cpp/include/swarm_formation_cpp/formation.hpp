#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace swarm::formation {

inline constexpr double kPi = 3.14159265358979323846;

struct Vec2 {
  double x = 0.0;
  double y = 0.0;

  Vec2() = default;
  Vec2(double x_in, double y_in) : x(x_in), y(y_in) {}

  Vec2 operator+(const Vec2& other) const { return {x + other.x, y + other.y}; }
  Vec2 operator-(const Vec2& other) const { return {x - other.x, y - other.y}; }
  Vec2 operator-() const { return {-x, -y}; }
  Vec2 operator*(double scalar) const { return {x * scalar, y * scalar}; }
  Vec2 operator/(double scalar) const { return {x / scalar, y / scalar}; }

  Vec2& operator+=(const Vec2& other) {
    x += other.x;
    y += other.y;
    return *this;
  }
};

inline Vec2 operator*(double scalar, const Vec2& v) {
  return {scalar * v.x, scalar * v.y};
}

inline double dot(const Vec2& a, const Vec2& b) {
  return a.x * b.x + a.y * b.y;
}

inline double norm(const Vec2& v) {
  return std::sqrt(v.x * v.x + v.y * v.y);
}

struct Mat2 {
  double m[2][2] = {{1.0, 0.0}, {0.0, 1.0}};

  Vec2 operator*(const Vec2& v) const {
    return {
        m[0][0] * v.x + m[0][1] * v.y,
        m[1][0] * v.x + m[1][1] * v.y,
    };
  }

  Mat2 operator*(const Mat2& other) const {
    Mat2 out;
    out.m[0][0] = m[0][0] * other.m[0][0] + m[0][1] * other.m[1][0];
    out.m[0][1] = m[0][0] * other.m[0][1] + m[0][1] * other.m[1][1];
    out.m[1][0] = m[1][0] * other.m[0][0] + m[1][1] * other.m[1][0];
    out.m[1][1] = m[1][0] * other.m[0][1] + m[1][1] * other.m[1][1];
    return out;
  }
};

inline Mat2 rotation_matrix_2d(double yaw) {
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  Mat2 r;
  r.m[0][0] = c;
  r.m[0][1] = -s;
  r.m[1][0] = s;
  r.m[1][1] = c;
  return r;
}

inline std::vector<Vec2> compute_local_offsets(
    const std::string& formation_type,
    int num_followers,
    double spacing = 2.0,
    double v_angle_deg = 60.0) {
  if (formation_type != "v" && formation_type != "line" &&
      formation_type != "diamond") {
    throw std::invalid_argument(
        "formation_type must be one of ('v', 'line', 'diamond'), got '" +
        formation_type + "'");
  }
  if (num_followers < 0) {
    throw std::invalid_argument("num_followers must be a non-negative integer");
  }
  if (!std::isfinite(spacing) || spacing <= 0.0) {
    throw std::invalid_argument("spacing must be a finite positive number");
  }
  if (!(0.0 < v_angle_deg && v_angle_deg < 180.0)) {
    throw std::invalid_argument("v_angle_deg must be in (0, 180)");
  }

  const int n = num_followers;
  std::vector<Vec2> offsets(static_cast<std::size_t>(n), Vec2{0.0, 0.0});

  if (formation_type == "v") {
    const double tan_half =
        std::tan((v_angle_deg * kPi / 180.0) / 2.0);
    for (int i = 0; i < n; ++i) {
      const int rank = (i / 2) + 1;
      const double side = (i % 2 == 0) ? -1.0 : 1.0;
      offsets[static_cast<std::size_t>(i)].x = -rank * spacing;
      offsets[static_cast<std::size_t>(i)].y =
          side * rank * spacing * tan_half;
    }
  } else if (formation_type == "line") {
    for (int i = 0; i < n; ++i) {
      offsets[static_cast<std::size_t>(i)].x = -(i + 1) * spacing;
      offsets[static_cast<std::size_t>(i)].y = 0.0;
    }
  } else {
    int row = 1;
    int index = 0;
    while (index < n) {
      const double x = -row * spacing;
      if (row % 2 == 1) {
        offsets[static_cast<std::size_t>(index)].x = x;
        offsets[static_cast<std::size_t>(index)].y = -spacing;
        ++index;
        if (index < n) {
          offsets[static_cast<std::size_t>(index)].x = x;
          offsets[static_cast<std::size_t>(index)].y = spacing;
          ++index;
        }
      } else {
        offsets[static_cast<std::size_t>(index)].x = x;
        offsets[static_cast<std::size_t>(index)].y = 0.0;
        ++index;
      }
      ++row;
    }
  }

  return offsets;
}

inline std::vector<Vec2> compute_slot_positions(
    const Vec2& leader_pos,
    double leader_yaw,
    const std::vector<Vec2>& local_offsets) {
  const Mat2 rot = rotation_matrix_2d(leader_yaw);
  std::vector<Vec2> positions;
  positions.reserve(local_offsets.size());
  for (const Vec2& offset : local_offsets) {
    const Vec2 rotated = rot * offset;
    positions.push_back(leader_pos + rotated);
  }
  return positions;
}

inline std::vector<Vec2> compute_slot_velocities(
    const Vec2& leader_vel_xy,
    double leader_yaw,
    double leader_yaw_rate,
    const std::vector<Vec2>& local_offsets,
    const std::vector<Vec2>& local_offset_rates = {}) {
  std::vector<Vec2> rates;
  if (local_offset_rates.empty()) {
    rates.assign(local_offsets.size(), Vec2{0.0, 0.0});
  } else {
    if (local_offset_rates.size() != local_offsets.size()) {
      throw std::invalid_argument(
          "local_offset_rates must match local_offsets shape");
    }
    rates = local_offset_rates;
  }

  const Mat2 rot = rotation_matrix_2d(leader_yaw);
  const double omega = leader_yaw_rate;
  std::vector<Vec2> velocities;
  velocities.reserve(local_offsets.size());
  for (std::size_t i = 0; i < local_offsets.size(); ++i) {
    const Vec2 rotated = rot * local_offsets[i];
    const Vec2 rotated_rate = rot * rates[i];
    const Vec2 tangential =
        omega * Vec2{-rotated.y, rotated.x};
    velocities.push_back(
        leader_vel_xy + tangential + rotated_rate);
  }
  return velocities;
}

inline std::vector<Vec2> compute_slot_accelerations(
    const Vec2& leader_accel_xy,
    double leader_yaw,
    double leader_yaw_rate,
    double leader_yaw_accel,
    const std::vector<Vec2>& local_offsets,
    const std::vector<Vec2>& local_offset_rates = {},
    const std::vector<Vec2>& local_offset_accels = {}) {
  std::vector<Vec2> rates;
  if (local_offset_rates.empty()) {
    rates.assign(local_offsets.size(), Vec2{0.0, 0.0});
  } else {
    if (local_offset_rates.size() != local_offsets.size()) {
      throw std::invalid_argument(
          "local_offset_rates must match local_offsets shape");
    }
    rates = local_offset_rates;
  }

  std::vector<Vec2> accels;
  if (local_offset_accels.empty()) {
    accels.assign(local_offsets.size(), Vec2{0.0, 0.0});
  } else {
    if (local_offset_accels.size() != local_offsets.size()) {
      throw std::invalid_argument(
          "local_offset_accels must match local_offsets shape");
    }
    accels = local_offset_accels;
  }

  const Mat2 rot = rotation_matrix_2d(leader_yaw);
  const double omega = leader_yaw_rate;
  const double alpha = leader_yaw_accel;
  std::vector<Vec2> accelerations;
  accelerations.reserve(local_offsets.size());
  for (std::size_t i = 0; i < local_offsets.size(); ++i) {
    const Vec2 rotated = rot * local_offsets[i];
    const Vec2 rotated_rate = rot * rates[i];
    const Vec2 rotated_accel = rot * accels[i];

    const Vec2 tangential_accel =
        alpha * Vec2{-rotated.y, rotated.x};
    const Vec2 centripetal = -(omega * omega) * rotated;
    const Vec2 coriolis =
        2.0 * omega * Vec2{-rotated_rate.y, rotated_rate.x};
    accelerations.push_back(
        leader_accel_xy + tangential_accel + centripetal + coriolis +
        rotated_accel);
  }
  return accelerations;
}

inline std::tuple<double, double, double> quintic_blend(double u) {
  if (u <= 0.0) {
    u = 0.0;
  } else if (u >= 1.0) {
    u = 1.0;
  }
  const double u2 = u * u;
  const double u3 = u2 * u;
  const double u4 = u3 * u;
  const double u5 = u4 * u;
  const double sigma = 10.0 * u3 - 15.0 * u4 + 6.0 * u5;
  const double dsigma = 30.0 * u2 - 60.0 * u3 + 30.0 * u4;
  const double d2sigma = 60.0 * u - 180.0 * u2 + 120.0 * u3;
  return {sigma, dsigma, d2sigma};
}

inline std::tuple<std::vector<Vec2>, std::vector<Vec2>, std::vector<Vec2>, bool>
evaluate_transition_offsets(
    const std::vector<Vec2>& start_offsets,
    const std::vector<Vec2>& goal_offsets,
    double elapsed,
    double duration) {
  if (start_offsets.size() != goal_offsets.size()) {
    throw std::invalid_argument(
        "start_offsets and goal_offsets must have matching shapes");
  }

  const std::size_t n = goal_offsets.size();
  if (duration <= 0.0 || elapsed >= duration) {
    return {goal_offsets, std::vector<Vec2>(n, Vec2{0.0, 0.0}),
            std::vector<Vec2>(n, Vec2{0.0, 0.0}), false};
  }
  if (elapsed <= 0.0) {
    return {start_offsets, std::vector<Vec2>(n, Vec2{0.0, 0.0}),
            std::vector<Vec2>(n, Vec2{0.0, 0.0}), true};
  }

  const auto [sigma, dsigma, d2sigma] =
      quintic_blend(elapsed / duration);
  const double rate_scale = dsigma / duration;
  const double accel_scale = d2sigma / (duration * duration);

  std::vector<Vec2> offsets;
  std::vector<Vec2> rates;
  std::vector<Vec2> accels;
  offsets.reserve(n);
  rates.reserve(n);
  accels.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const Vec2 delta = goal_offsets[i] - start_offsets[i];
    offsets.push_back(start_offsets[i] + sigma * delta);
    rates.push_back(rate_scale * delta);
    accels.push_back(accel_scale * delta);
  }
  return {offsets, rates, accels, true};
}

inline std::vector<int> assign_slots_min_sq_dist(
    const std::vector<Vec2>& current_offsets,
    const std::vector<Vec2>& goal_offsets) {
  if (current_offsets.size() != goal_offsets.size()) {
    throw std::invalid_argument(
        "current_offsets and goal_offsets must have matching shapes");
  }
  const int n = static_cast<int>(current_offsets.size());
  if (n == 0) {
    return {};
  }

  std::vector<double> cost(static_cast<std::size_t>(n) * n, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const double dx =
          current_offsets[static_cast<std::size_t>(i)].x -
          goal_offsets[static_cast<std::size_t>(j)].x;
      const double dy =
          current_offsets[static_cast<std::size_t>(i)].y -
          goal_offsets[static_cast<std::size_t>(j)].y;
      cost[static_cast<std::size_t>(i) * n + j] = dx * dx + dy * dy;
    }
  }

  std::vector<int> perm(static_cast<std::size_t>(n));
  std::iota(perm.begin(), perm.end(), 0);
  std::vector<int> best_perm;
  double best_cost = std::numeric_limits<double>::infinity();

  do {
    double total = 0.0;
    for (int i = 0; i < n; ++i) {
      total += cost[static_cast<std::size_t>(i) * n +
                    static_cast<std::size_t>(perm[static_cast<std::size_t>(i)])];
    }
    if (total < best_cost) {
      best_cost = total;
      best_perm = perm;
    }
  } while (std::next_permutation(perm.begin(), perm.end()));
  return best_perm;
}

inline double compute_transition_duration(
    const std::vector<Vec2>& start_offsets,
    const std::vector<Vec2>& goal_offsets,
    double max_speed = 1.0,
    double min_duration = 3.0,
    double max_duration = 12.0) {
  if (start_offsets.size() != goal_offsets.size()) {
    throw std::invalid_argument(
        "start_offsets and goal_offsets must have matching shapes");
  }
  if (!std::isfinite(max_speed) || max_speed <= 0.0) {
    throw std::invalid_argument("max_speed must be a finite positive number");
  }
  if (!std::isfinite(min_duration) || min_duration < 0.0) {
    throw std::invalid_argument(
        "min_duration must be finite and non-negative");
  }
  if (!std::isfinite(max_duration) || max_duration < min_duration) {
    throw std::invalid_argument(
        "max_duration must be finite and >= min_duration");
  }

  double d_max = 0.0;
  if (!start_offsets.empty()) {
    for (std::size_t i = 0; i < start_offsets.size(); ++i) {
      const double dx = goal_offsets[i].x - start_offsets[i].x;
      const double dy = goal_offsets[i].y - start_offsets[i].y;
      d_max = std::max(d_max, std::sqrt(dx * dx + dy * dy));
    }
  }
  const double raw_duration = 1.875 * d_max / max_speed;
  return std::min(std::max(raw_duration, min_duration), max_duration);
}

inline bool check_transition_leader_clearance(
    const std::vector<Vec2>& start_offsets,
    const std::vector<Vec2>& goal_offsets,
    double min_clearance = 1.4,
    int samples = 50) {
  if (start_offsets.size() != goal_offsets.size()) {
    throw std::invalid_argument(
        "start_offsets and goal_offsets must have matching shapes");
  }
  if (!std::isfinite(min_clearance) || min_clearance < 0.0) {
    throw std::invalid_argument(
        "min_clearance must be finite and non-negative");
  }
  if (samples < 2) {
    throw std::invalid_argument("samples must be an integer >= 2");
  }

  const double step = 1.0 / static_cast<double>(samples - 1);
  for (int s = 0; s < samples; ++s) {
    const double u =
        (s == samples - 1) ? 1.0 : static_cast<double>(s) * step;
    const auto [sigma, dsigma, d2sigma] = quintic_blend(u);
    (void)dsigma;
    (void)d2sigma;
    for (std::size_t i = 0; i < start_offsets.size(); ++i) {
      const double px = start_offsets[i].x +
                        sigma * (goal_offsets[i].x - start_offsets[i].x);
      const double py = start_offsets[i].y +
                        sigma * (goal_offsets[i].y - start_offsets[i].y);
      if (std::hypot(px, py) < min_clearance) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace swarm::formation
