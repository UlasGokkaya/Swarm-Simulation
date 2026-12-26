#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

#include "swarm_formation_cpp/kinematics.hpp"

namespace swarm::apf {

using Vec2 = swarm::formation::Vec2;

inline constexpr double kPi = 3.14159265358979323846;

struct Threat {
  int id = 0;
  Vec2 position{0.0, 0.0};
  Vec2 velocity{0.0, 0.0};
  double radius = 0.0;
  bool is_obstacle = false;
};

struct APFParams {
  // Attractive / tracking terms
  double k_att = 1.0;
  double k_ff = 1.0;
  double tau = 0.25;
  double k_yaw = 1.5;

  // Obstacle repulsion
  double obs_d0 = 3.0;
  double obs_k_rep = 1.5;
  double obs_barrier_margin = 0.8;
  double obs_safety_radius = 0.5;

  // Inter-UAV repulsion
  double uav_d0 = 1.8;
  double uav_k_rep = 1.0;
  double uav_barrier_margin = 1.3;

  // Force shaping / saturation
  double rep_cap = 2.0;
  double tan_cap = 1.0;
  double dist_floor = 0.1;

  // Closing-speed barrier
  double barrier_range = 3.0;
  double barrier_alpha = 1.0;
  int barrier_iters = 10;

  // Plant / integration limits
  double v_max = 3.0;
  double a_max = 4.0;
  double dt = 0.02;
  double max_extrap_dt = 0.1;
};

inline Vec2 deterministic_unit_normal(int id_a, int id_b) {
  const int a = id_a;
  const int b = id_b;
  if (a == b) {
    return {1.0, 0.0};
  }
  const int lo_i = (a < b) ? a : b;
  const int hi_i = (a < b) ? b : a;

  const uint64_t lo = static_cast<uint64_t>(static_cast<int64_t>(lo_i));
  const uint64_t hi = static_cast<uint64_t>(static_cast<int64_t>(hi_i));
  uint64_t h =
      (lo * 73856093ULL) ^
      (hi * 19349663ULL) ^
      ((lo + 31ULL) * 83492791ULL) ^
      ((hi + 17ULL) * 2654435761ULL);
  h ^= h >> 33;
  h = (h * 0xFF51AFD7ED558CCDULL);
  h ^= h >> 33;
  h = (h * 0xC4CEB9FE1A85EC53ULL);
  h ^= h >> 33;
  const double theta =
      2.0 * kPi *
      (static_cast<double>(h & 0xFFFFFFFFULL) / 4294967296.0);
  const Vec2 vec{std::cos(theta), std::sin(theta)};
  return (a < b) ? vec : -vec;
}

inline Threat extrapolate_threat(
    const Threat& threat,
    double age_s,
    double max_extrap_dt = 0.1) {
  const double age = age_s;
  const double dt_ext =
      std::min(std::max(age, 0.0), std::max(max_extrap_dt, 0.0));
  const Vec2 new_pos = threat.position + threat.velocity * dt_ext;
  Vec2 new_vel = threat.velocity;
  if (age > max_extrap_dt && !threat.is_obstacle) {
    new_vel = Vec2{0.0, 0.0};
  }
  return Threat{
      threat.id,
      new_pos,
      new_vel,
      threat.radius,
      threat.is_obstacle,
  };
}

inline Vec2 compute_attractive_force(
    const Vec2& pos,
    const Vec2& slot_pos,
    const Vec2& slot_vel,
    const Vec2& slot_accel,
    const APFParams& params) {
  return params.k_ff * slot_vel +
         params.k_att * (slot_pos - pos) +
         params.tau * slot_accel;
}

inline std::tuple<Vec2, Vec2, std::map<int, double>> compute_repulsive_force(
    int self_id,
    const Vec2& pos,
    const Vec2& goal_dir,
    const std::vector<Threat>& threats,
    const APFParams& params,
    const std::map<int, double>& tangent_sides = {}) {
  const Vec2& p = pos;
  const double g_norm = swarm::formation::norm(goal_dir);
  const Vec2 g_unit =
      (g_norm > 1e-12) ? (goal_dir / g_norm) : Vec2{0.0, 0.0};

  std::map<int, double> sides = tangent_sides;
  Vec2 rep_total{0.0, 0.0};
  Vec2 tan_total{0.0, 0.0};
  const double d_floor = std::max(params.dist_floor, 1e-9);

  for (const Threat& threat : threats) {
    const Vec2 delta = p - threat.position;
    const double dist_center = swarm::formation::norm(delta);

    double d = 0.0;
    double d0 = 0.0;
    double k_rep = 0.0;
    if (threat.is_obstacle) {
      d = std::max(dist_center - threat.radius, d_floor);
      d0 = params.obs_d0;
      k_rep = params.obs_k_rep;
    } else {
      d = std::max(dist_center, d_floor);
      d0 = params.uav_d0;
      k_rep = params.uav_k_rep;
    }

    if (d >= d0) {
      sides.erase(threat.id);
      continue;
    }

    Vec2 n;
    if (dist_center > 1e-9) {
      n = delta / dist_center;
    } else {
      n = deterministic_unit_normal(self_id, threat.id);
    }

    const double mag = k_rep * (1.0 / d - 1.0 / d0) * (1.0 / (d * d));
    rep_total = rep_total + mag * n;

    if (swarm::formation::dot(g_unit, -n) > 0.2) {
      double side = 1.0;
      if (threat.is_obstacle) {
        const auto it = sides.find(threat.id);
        if (it == sides.end()) {
          const double cross =
              g_unit.x * (-n.y) - g_unit.y * (-n.x);
          if (std::abs(cross) < 1e-12) {
            side = 1.0;
          } else {
            side = (cross > 0.0) ? 1.0 : -1.0;
          }
          sides[threat.id] = side;
        } else {
          side = it->second;
        }
      } else {
        side = 1.0;
      }
      const double tan_mag =
          std::min(1.0, mag / std::max(k_rep, 1e-6));
      const Vec2 perp{-n.y, n.x};
      tan_total = tan_total + (side * tan_mag) * perp;
    }
  }

  const double rep_norm = swarm::formation::norm(rep_total);
  if (rep_norm > params.rep_cap && rep_norm > 0.0) {
    rep_total = rep_total * (params.rep_cap / rep_norm);
  }
  const double tan_norm = swarm::formation::norm(tan_total);
  if (tan_norm > params.tan_cap && tan_norm > 0.0) {
    tan_total = tan_total * (params.tan_cap / tan_norm);
  }

  return {rep_total, tan_total, sides};
}

inline Vec2 apply_closing_speed_barrier(
    int self_id,
    const Vec2& pos,
    const Vec2& vel_cmd,
    const std::vector<Threat>& threats,
    const APFParams& params) {
  const Vec2& p = pos;
  Vec2 v = vel_cmd;
  const double alpha = params.barrier_alpha;
  const int iters = std::max(params.barrier_iters, 1);

  struct ActiveThreat {
    double d;
    const Threat* threat;
    Vec2 delta;
    double dist_center;
    double margin;
  };

  for (int iter = 0; iter < iters; ++iter) {
    std::vector<ActiveThreat> active;
    active.reserve(threats.size());
    for (const Threat& threat : threats) {
      const Vec2 delta = p - threat.position;
      const double dist_center = swarm::formation::norm(delta);
      double d = 0.0;
      double margin = 0.0;
      if (threat.is_obstacle) {
        const double d_surf = dist_center - threat.radius;
        d = std::max(d_surf, std::max(params.dist_floor, 1e-9));
        margin = params.obs_barrier_margin;
      } else {
        d = std::max(dist_center, std::max(params.dist_floor, 1e-9));
        margin = params.uav_barrier_margin;
      }
      if (d < params.barrier_range) {
        active.push_back({d, &threat, delta, dist_center, margin});
      }
    }
    if (active.empty()) {
      break;
    }
    std::stable_sort(
        active.begin(), active.end(),
        [](const ActiveThreat& lhs, const ActiveThreat& rhs) {
          return lhs.d < rhs.d;
        });

    bool violated = false;
    for (const ActiveThreat& item : active) {
      const Threat& threat = *item.threat;
      Vec2 n;
      if (item.dist_center > 1e-9) {
        n = item.delta / item.dist_center;
      } else {
        n = deterministic_unit_normal(self_id, threat.id);
      }
      const Vec2& v_threat = threat.velocity;
      const double rel_n =
          swarm::formation::dot(n, v - v_threat);
      const double lower = -alpha * (item.d - item.margin);
      if (rel_n < lower) {
        v = v + (lower - rel_n) * n;
        v = swarm::kinematics::saturate_velocity(v, params.v_max);
        violated = true;
      }
    }
    if (!violated) {
      break;
    }
  }
  return v;
}

struct APFDebug {
  Vec2 attractive{0.0, 0.0};
  Vec2 repulsive{0.0, 0.0};
  Vec2 tangential{0.0, 0.0};
  Vec2 total{0.0, 0.0};
};

inline std::tuple<Vec2, double, std::map<int, double>, APFDebug>
compute_follower_command(
    int self_id,
    const Vec2& pos,
    double yaw,
    const Vec2& prev_vel_cmd,
    const Vec2& slot_pos,
    const Vec2& slot_vel,
    const Vec2& slot_accel,
    double leader_yaw,
    const std::vector<Threat>& threats,
    const APFParams& params,
    const std::map<int, double>& tangent_sides = {}) {
  const Vec2& p = pos;
  const Vec2& previous = prev_vel_cmd;

  const Vec2 attractive =
      compute_attractive_force(p, slot_pos, slot_vel, slot_accel, params);
  const Vec2 to_slot = slot_pos - p;
  const double to_slot_norm = swarm::formation::norm(to_slot);
  Vec2 goal_dir;
  if (to_slot_norm > 1e-9) {
    goal_dir = to_slot / to_slot_norm;
  } else {
    goal_dir = Vec2{std::cos(yaw), std::sin(yaw)};
  }

  const auto [repulsive, tangential, sides] = compute_repulsive_force(
      self_id, p, goal_dir, threats, params, tangent_sides);
  const Vec2 total = attractive + repulsive + tangential;

  Vec2 vel_cmd = swarm::kinematics::saturate_velocity(total, params.v_max);
  vel_cmd = swarm::kinematics::saturate_acceleration(
      vel_cmd, previous, params.a_max, params.dt);
  double yaw_rate_cmd =
      params.k_yaw *
      swarm::kinematics::wrap_angle(leader_yaw - yaw);

  vel_cmd = apply_closing_speed_barrier(self_id, p, vel_cmd, threats, params);

  if (!(std::isfinite(vel_cmd.x) && std::isfinite(vel_cmd.y) &&
        std::isfinite(yaw_rate_cmd))) {
    vel_cmd = Vec2{0.0, 0.0};
    yaw_rate_cmd = 0.0;
  }

  const APFDebug debug{
      attractive,
      repulsive,
      tangential,
      total,
  };
  return {vel_cmd, yaw_rate_cmd, sides, debug};
}

}  // namespace swarm::apf
