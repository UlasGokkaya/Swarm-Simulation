#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <builtin_interfaces/msg/time.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "swarm_formation_cpp/apf.hpp"
#include "swarm_formation_cpp/formation.hpp"
#include "swarm_formation_cpp/kinematics.hpp"
#include "swarm_formation_cpp/qos.hpp"
#include "swarm_interfaces/msg/formation_command.hpp"
#include "swarm_interfaces/msg/leader_status.hpp"
#include "swarm_interfaces/msg/obstacle_array.hpp"

namespace {

using Vec2 = swarm::formation::Vec2;
using SteadyClock = std::chrono::steady_clock;

enum class State { TRACKING, LOST, LEADING };

struct OdomRecord {
  Vec2 pos{0.0, 0.0};
  double yaw = 0.0;
  Vec2 vel_world{0.0, 0.0};
  double yaw_rate = 0.0;
  SteadyClock::time_point stamp{};
};

struct ObstacleRecord {
  int id = 0;
  Vec2 pos{0.0, 0.0};
  Vec2 vel{0.0, 0.0};
  double radius = 0.0;
};

double steady_age_s(const SteadyClock::time_point& stamp,
                    const SteadyClock::time_point& now) {
  const double age =
      std::chrono::duration<double>(now - stamp).count();
  return std::max(age, 0.0);
}

Vec2 point_to_vec(const geometry_msgs::msg::Point& p) {
  return Vec2{p.x, p.y};
}

}  // namespace

class FollowerNode : public rclcpp::Node {
 public:
  FollowerNode() : rclcpp::Node("follower_node") {
    uav_id_ = declare_parameter<int>("uav_id", 1);
    formation_index_ = declare_parameter<int>("formation_index", 0);
    num_followers_ = declare_parameter<int>("num_followers", 4);
    formation_type_ = declare_parameter<std::string>("formation_type", "v");
    spacing_ = declare_parameter<double>("spacing", 2.0);
    v_angle_deg_ = declare_parameter<double>("v_angle_deg", 60.0);
    dt_ = declare_parameter<double>("dt", 0.02);
    k_att_ = declare_parameter<double>("k_att", 1.0);
    k_ff_ = declare_parameter<double>("k_ff", 1.0);
    k_yaw_ = declare_parameter<double>("k_yaw", 1.5);
    tau_ = declare_parameter<double>("tau", 0.25);
    obs_d0_ = declare_parameter<double>("obs_d0", 3.0);
    obs_k_rep_ = declare_parameter<double>("obs_k_rep", 1.5);
    obs_barrier_margin_ = declare_parameter<double>("obs_barrier_margin", 0.8);
    obs_safety_radius_ = declare_parameter<double>("obs_safety_radius", 0.5);
    uav_d0_ = declare_parameter<double>("uav_d0", 1.8);
    uav_k_rep_ = declare_parameter<double>("uav_k_rep", 1.0);
    uav_barrier_margin_ = declare_parameter<double>("uav_barrier_margin", 1.3);
    rep_cap_ = declare_parameter<double>("rep_cap", 2.0);
    tan_cap_ = declare_parameter<double>("tan_cap", 1.0);
    dist_floor_ = declare_parameter<double>("dist_floor", 0.1);
    barrier_range_ = declare_parameter<double>("barrier_range", 3.0);
    barrier_alpha_ = declare_parameter<double>("barrier_alpha", 1.0);
    v_max_ = declare_parameter<double>("v_max", 3.0);
    a_max_ = declare_parameter<double>("a_max", 4.0);
    leader_speed_ = declare_parameter<double>("leader_speed", 1.0);
    yaw_rate_max_ = declare_parameter<double>("yaw_rate_max", 0.2);
    yaw_accel_max_ = declare_parameter<double>("yaw_accel_max", 0.3);
    acceptance_radius_ = declare_parameter<double>("acceptance_radius", 1.5);
    loop_ = declare_parameter<bool>("loop", true);
    waypoints_flat_ = declare_parameter<std::vector<double>>(
        "waypoints_flat",
        std::vector<double>{0.0, 0.0, 25.0, 0.0, 45.0, 12.0,
                            45.0, 32.0, 20.0, 35.0, 0.0, 18.0});
    leader_timeout_s_ = declare_parameter<double>("leader_timeout_s", 0.5);
    dead_reckon_s_ = declare_parameter<double>("dead_reckon_s", 2.0);
    candidate_max_age_s_ =
        declare_parameter<double>("candidate_max_age_s", 0.3);
    publish_markers_ = declare_parameter<bool>("publish_markers", true);

    apf_params_.k_att = k_att_;
    apf_params_.k_ff = k_ff_;
    apf_params_.k_yaw = k_yaw_;
    apf_params_.tau = tau_;
    apf_params_.obs_d0 = obs_d0_;
    apf_params_.obs_k_rep = obs_k_rep_;
    apf_params_.obs_barrier_margin = obs_barrier_margin_;
    apf_params_.obs_safety_radius = obs_safety_radius_;
    apf_params_.uav_d0 = uav_d0_;
    apf_params_.uav_k_rep = uav_k_rep_;
    apf_params_.uav_barrier_margin = uav_barrier_margin_;
    apf_params_.rep_cap = rep_cap_;
    apf_params_.tan_cap = tan_cap_;
    apf_params_.dist_floor = dist_floor_;
    apf_params_.barrier_range = barrier_range_;
    apf_params_.barrier_alpha = barrier_alpha_;
    apf_params_.v_max = v_max_;
    apf_params_.a_max = a_max_;
    apf_params_.dt = dt_;

    for (std::size_t i = 0; i + 1 < waypoints_flat_.size(); i += 2) {
      waypoints_.emplace_back(waypoints_flat_[i], waypoints_flat_[i + 1]);
    }

    local_offsets_ = swarm::formation::compute_local_offsets(
        formation_type_, num_followers_, spacing_, v_angle_deg_);
    slot_index_ = formation_index_;

    cmd_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>(
        "/uav" + std::to_string(uav_id_) + "/cmd_vel",
        swarm::qos::telemetry_qos());
    leader_status_pub_ = create_publisher<swarm_interfaces::msg::LeaderStatus>(
        "/swarm/leader_status", swarm::qos::status_qos());
    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
        "/uav" + std::to_string(uav_id_) + "/markers",
        swarm::qos::marker_qos());

    leader_odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        "/leader/odom", swarm::qos::telemetry_qos(),
        [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
          odom_callback(0, msg);
        });
    neighbor_subs_.reserve(static_cast<std::size_t>(std::max(num_followers_, 0)));
    for (int k = 1; k <= num_followers_; ++k) {
      neighbor_subs_.push_back(create_subscription<nav_msgs::msg::Odometry>(
          "/uav" + std::to_string(k) + "/odom",
          swarm::qos::telemetry_qos(),
          [this, k](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
            odom_callback(k, msg);
          }));
    }

    obstacle_sub_ = create_subscription<swarm_interfaces::msg::ObstacleArray>(
        "/obstacles", swarm::qos::telemetry_qos(),
        [this](swarm_interfaces::msg::ObstacleArray::ConstSharedPtr msg) {
          obstacle_callback(msg);
        });
    formation_cmd_sub_ =
        create_subscription<swarm_interfaces::msg::FormationCommand>(
            "/swarm/formation_cmd", swarm::qos::formation_cmd_qos(),
            [this](swarm_interfaces::msg::FormationCommand::ConstSharedPtr msg) {
              formation_cmd_callback(msg);
            });
    leader_status_sub_ =
        create_subscription<swarm_interfaces::msg::LeaderStatus>(
            "/swarm/leader_status", swarm::qos::status_qos(),
            [this](swarm_interfaces::msg::LeaderStatus::ConstSharedPtr msg) {
              leader_status_callback(msg);
            });

    last_leader_odom_ = SteadyClock::now();
    watchdog_timer_ = create_wall_timer(
        std::chrono::milliseconds(50),
        std::bind(&FollowerNode::watchdog_callback, this));
    status_timer_ = create_wall_timer(
        std::chrono::milliseconds(100),
        std::bind(&FollowerNode::status_callback, this));
    marker_timer_ = create_wall_timer(
        std::chrono::milliseconds(200),
        std::bind(&FollowerNode::marker_callback, this));
  }

 private:
  void odom_callback(int vehicle_id,
                     const nav_msgs::msg::Odometry::ConstSharedPtr& msg) {
    const auto now = SteadyClock::now();
    OdomRecord record;
    record.pos = Vec2{msg->pose.pose.position.x, msg->pose.pose.position.y};
    record.yaw = swarm::qos::yaw_from_quat(
        msg->pose.pose.orientation.x, msg->pose.pose.orientation.y,
        msg->pose.pose.orientation.z, msg->pose.pose.orientation.w);
    record.vel_world = swarm::kinematics::body_to_world_vel(
        Vec2{msg->twist.twist.linear.x, msg->twist.twist.linear.y},
        record.yaw);
    record.yaw_rate = msg->twist.twist.angular.z;
    record.stamp = now;

    odom_records_[vehicle_id] = record;

    if (vehicle_id != active_leader_id_) {
      return;
    }

    last_leader_odom_ = now;
    leader_odom_ = record;
    have_leader_odom_ = true;

    if (state_ != State::TRACKING) {
      return;
    }

    const auto [vel, yaw_rate] = compute_tracking_cmd(now);
    publish_cmd(msg->header.stamp, vel, yaw_rate);
  }

  void obstacle_callback(
      const swarm_interfaces::msg::ObstacleArray::ConstSharedPtr& msg) {
    obstacles_.clear();
    obstacles_.reserve(msg->obstacles.size());
    for (const auto& obs : msg->obstacles) {
      ObstacleRecord rec;
      rec.id = static_cast<int>(obs.id);
      rec.pos = Vec2{obs.position.x, obs.position.y};
      rec.vel = Vec2{obs.velocity.x, obs.velocity.y};
      rec.radius = obs.radius;
      obstacles_.push_back(rec);
    }
    last_obstacle_stamp_ = SteadyClock::now();
  }

  void formation_cmd_callback(
      const swarm_interfaces::msg::FormationCommand::ConstSharedPtr& msg) {
    const int64_t term = static_cast<int64_t>(msg->term);
    const int64_t epoch = static_cast<int64_t>(msg->epoch);
    if (term < current_term_ ||
        (term == current_term_ && epoch <= current_epoch_)) {
      return;
    }

    if (msg->start_offsets.size() != msg->goal_offsets.size() ||
        msg->start_offsets.empty()) {
      return;
    }

    int idx = formation_index_;
    for (std::size_t i = 0; i < msg->uav_ids.size(); ++i) {
      if (static_cast<int>(msg->uav_ids[i]) == uav_id_) {
        idx = static_cast<int>(i);
        break;
      }
    }
    const int n = static_cast<int>(msg->start_offsets.size());
    if (idx < 0 || idx >= n) {
      return;
    }

    std::vector<Vec2> start;
    std::vector<Vec2> goal;
    start.reserve(msg->start_offsets.size());
    goal.reserve(msg->start_offsets.size());
    for (std::size_t i = 0; i < msg->start_offsets.size(); ++i) {
      start.push_back(point_to_vec(msg->start_offsets[i]));
      goal.push_back(point_to_vec(msg->goal_offsets[i]));
    }

    const double now_s = now().seconds();
    double start_s = swarm::qos::ros_time_to_s(msg->start_time);
    if (swarm::qos::stamp_to_ns(msg->start_time) == 0) {
      start_s = now_s;
    }

    current_term_ = term;
    current_epoch_ = epoch;
    slot_index_ = idx;
    transition_start_ = std::move(start);
    transition_goal_ = std::move(goal);
    transition_start_s_ = start_s;
    transition_duration_ = msg->duration;
    transition_active_ = true;
    transition_index_ = idx;

    update_transition(now_s);
  }

  void leader_status_callback(
      const swarm_interfaces::msg::LeaderStatus::ConstSharedPtr& msg) {
    const int64_t term = static_cast<int64_t>(msg->term);
    const int leader_id = static_cast<int>(msg->leader_id);
    if (std::make_tuple(term, -leader_id) >
        std::make_tuple(current_term_, -active_leader_id_)) {
      current_term_ = term;
      active_leader_id_ = leader_id;
      last_leader_odom_ = SteadyClock::now();
      if (leader_id != uav_id_) {
        state_ = State::TRACKING;
        const auto it = odom_records_.find(active_leader_id_);
        if (it != odom_records_.end()) {
          leader_odom_ = it->second;
          have_leader_odom_ = true;
        }
      }
    }
  }

  void update_transition(double now_s) {
    if (!transition_active_) {
      return;
    }
    const double elapsed = now_s - transition_start_s_;
    try {
      auto [offsets, rates, accels, active] =
          swarm::formation::evaluate_transition_offsets(
              transition_start_, transition_goal_, elapsed,
              transition_duration_);
      transition_offsets_ = std::move(offsets);
      transition_rates_ = std::move(rates);
      transition_accels_ = std::move(accels);
      if (!active) {
        local_offsets_ = transition_goal_;
        transition_active_ = false;
      }
    } catch (const std::exception&) {
      transition_active_ = false;
    }
  }

  std::pair<Vec2, double> compute_tracking_cmd(
      const SteadyClock::time_point& now) {
    update_transition(this->now().seconds());

    const std::vector<Vec2>& offsets =
        transition_active_ ? transition_offsets_ : local_offsets_;
    std::vector<Vec2> rates;
    std::vector<Vec2> accels;
    if (transition_active_) {
      rates = transition_rates_;
      accels = transition_accels_;
    } else {
      rates.assign(offsets.size(), Vec2{0.0, 0.0});
      accels.assign(offsets.size(), Vec2{0.0, 0.0});
    }

    const auto slot_positions = swarm::formation::compute_slot_positions(
        leader_odom_.pos, leader_odom_.yaw, offsets);
    const auto slot_velocities = swarm::formation::compute_slot_velocities(
        leader_odom_.vel_world, leader_odom_.yaw, leader_odom_.yaw_rate,
        offsets, rates);
    const auto slot_accels = swarm::formation::compute_slot_accelerations(
        Vec2{0.0, 0.0}, leader_odom_.yaw, leader_odom_.yaw_rate, 0.0,
        offsets, rates, accels);

    int idx = transition_active_ ? transition_index_ : slot_index_;
    if (idx < 0 || static_cast<std::size_t>(idx) >= offsets.size()) {
      idx = 0;
    }
    if (offsets.empty()) {
      return {Vec2{0.0, 0.0}, 0.0};
    }

    const Vec2 slot_pos = slot_positions[static_cast<std::size_t>(idx)];
    const Vec2 slot_vel = slot_velocities[static_cast<std::size_t>(idx)];
    const Vec2 slot_accel = slot_accels[static_cast<std::size_t>(idx)];

    const auto it_self = odom_records_.find(uav_id_);
    Vec2 self_pos = slot_pos;
    double self_yaw = leader_odom_.yaw;
    if (it_self != odom_records_.end()) {
      self_pos = it_self->second.pos;
      self_yaw = it_self->second.yaw;
    }

    const std::vector<swarm::apf::Threat> threats = build_threats(now);
    const auto [vel_cmd, yaw_rate_cmd, sides, debug] =
        swarm::apf::compute_follower_command(
            uav_id_, self_pos, self_yaw, prev_cmd_vel_, slot_pos, slot_vel,
            slot_accel, leader_odom_.yaw, threats, apf_params_,
            tangent_sides_);
    (void)debug;
    tangent_sides_ = sides;
    prev_cmd_vel_ = vel_cmd;

    last_slot_pos_ = slot_pos;
    last_force_ = debug.total;
    return {vel_cmd, yaw_rate_cmd};
  }

  std::vector<swarm::apf::Threat> build_threats(
      const SteadyClock::time_point& now) const {
    std::vector<swarm::apf::Threat> threats;

    for (const auto& [id, rec] : odom_records_) {
      if (id == uav_id_ || id == 0) {
        continue;
      }
      const double age = steady_age_s(rec.stamp, now);
      swarm::apf::Threat threat;
      threat.id = id;
      threat.position = rec.pos;
      threat.velocity = rec.vel_world;
      threat.radius = 0.0;
      threat.is_obstacle = false;
      threats.push_back(
          swarm::apf::extrapolate_threat(threat, age, 0.1));
    }

    if (last_obstacle_stamp_.time_since_epoch().count() != 0) {
      const double age = steady_age_s(last_obstacle_stamp_, now);
      for (const auto& obs : obstacles_) {
        swarm::apf::Threat threat;
        threat.id = 1000000 + obs.id;
        threat.position = obs.pos;
        threat.velocity = obs.vel;
        threat.radius = obs.radius;
        threat.is_obstacle = true;
        threats.push_back(
            swarm::apf::extrapolate_threat(threat, age, 0.1));
      }
    }

    return threats;
  }

  std::vector<swarm::apf::Threat> build_obstacle_threats(
      const SteadyClock::time_point& now) const {
    std::vector<swarm::apf::Threat> threats;
    if (last_obstacle_stamp_.time_since_epoch().count() == 0) {
      return threats;
    }
    const double age = steady_age_s(last_obstacle_stamp_, now);
    for (const auto& obs : obstacles_) {
      swarm::apf::Threat threat;
      threat.id = 1000000 + obs.id;
      threat.position = obs.pos;
      threat.velocity = obs.vel;
      threat.radius = obs.radius;
      threat.is_obstacle = true;
      threats.push_back(swarm::apf::extrapolate_threat(threat, age, 0.1));
    }
    return threats;
  }

  std::pair<Vec2, double> compute_lost_cmd(
      const SteadyClock::time_point& now) {
    const auto it_self = odom_records_.find(uav_id_);
    Vec2 self_pos{0.0, 0.0};
    double self_yaw = leader_odom_.yaw;
    if (it_self != odom_records_.end()) {
      self_pos = it_self->second.pos;
      self_yaw = it_self->second.yaw;
    }
    const std::vector<swarm::apf::Threat> threats = build_threats(now);
    const double since = steady_age_s(last_leader_odom_, now);

    if (!have_leader_odom_ || since > dead_reckon_s_) {
      Vec2 hover{0.0, 0.0};
      hover = swarm::apf::apply_closing_speed_barrier(
          uav_id_, self_pos, hover, threats, apf_params_);
      prev_cmd_vel_ = hover;
      return {hover, 0.0};
    }

    update_transition(this->now().seconds());
    const std::vector<Vec2>& offsets =
        transition_active_ ? transition_offsets_ : local_offsets_;
    std::vector<Vec2> rates;
    std::vector<Vec2> accels;
    if (transition_active_) {
      rates = transition_rates_;
      accels = transition_accels_;
    } else {
      rates.assign(offsets.size(), Vec2{0.0, 0.0});
      accels.assign(offsets.size(), Vec2{0.0, 0.0});
    }
    if (offsets.empty()) {
      return {Vec2{0.0, 0.0}, 0.0};
    }

    const Vec2 leader_pos =
        leader_odom_.pos + leader_odom_.vel_world * since;
    const double leader_yaw =
        leader_odom_.yaw + leader_odom_.yaw_rate * since;
    const auto slot_positions = swarm::formation::compute_slot_positions(
        leader_pos, leader_yaw, offsets);
    const auto slot_velocities = swarm::formation::compute_slot_velocities(
        leader_odom_.vel_world, leader_yaw, leader_odom_.yaw_rate,
        offsets, rates);
    const auto slot_accels = swarm::formation::compute_slot_accelerations(
        Vec2{0.0, 0.0}, leader_yaw, leader_odom_.yaw_rate, 0.0,
        offsets, rates, accels);

    int idx = transition_active_ ? transition_index_ : slot_index_;
    if (idx < 0 || static_cast<std::size_t>(idx) >= offsets.size()) {
      idx = 0;
    }
    const Vec2 slot_pos = slot_positions[static_cast<std::size_t>(idx)];
    const Vec2 slot_vel = slot_velocities[static_cast<std::size_t>(idx)];
    const Vec2 slot_accel = slot_accels[static_cast<std::size_t>(idx)];

    const auto [vel_cmd, yaw_rate_cmd, sides, debug] =
        swarm::apf::compute_follower_command(
            uav_id_, self_pos, self_yaw, prev_cmd_vel_, slot_pos, slot_vel,
            slot_accel, leader_yaw, threats, apf_params_, tangent_sides_);
    (void)debug;
    tangent_sides_ = sides;
    prev_cmd_vel_ = vel_cmd;
    last_slot_pos_ = slot_pos;
    return {vel_cmd, yaw_rate_cmd};
  }

  std::pair<Vec2, double> compute_leading_cmd() {
    const auto it_self = odom_records_.find(uav_id_);
    Vec2 self_pos{0.0, 0.0};
    double self_yaw = 0.0;
    double self_yaw_rate = 0.0;
    if (it_self != odom_records_.end()) {
      self_pos = it_self->second.pos;
      self_yaw = it_self->second.yaw;
      self_yaw_rate = it_self->second.yaw_rate;
    }

    auto [cmd_vel, cmd_yaw_rate, new_index, finished] =
        swarm::kinematics::compute_leader_waypoint_cmd(
            self_pos, self_yaw, self_yaw_rate, waypoints_, last_wp_index_,
            leader_speed_, yaw_rate_max_, yaw_accel_max_,
            acceptance_radius_, loop_, dt_, k_yaw_);
    (void)finished;
    last_wp_index_ = new_index;

    const auto now = SteadyClock::now();
    const std::vector<swarm::apf::Threat> threats =
        build_obstacle_threats(now);
    cmd_vel = swarm::apf::apply_closing_speed_barrier(
        uav_id_, self_pos, cmd_vel, threats, apf_params_);
    prev_cmd_vel_ = cmd_vel;
    last_force_ = cmd_vel;
    last_slot_pos_ =
        waypoints_.empty()
            ? self_pos
            : waypoints_[static_cast<std::size_t>(
                  std::max(0, std::min(
                      last_wp_index_,
                      static_cast<int>(waypoints_.size()) - 1)))];
    return {cmd_vel, cmd_yaw_rate};
  }

  std::vector<int> ranked_candidates(
      const SteadyClock::time_point& now) const {
    std::vector<int> candidates;
    for (int k = 1; k <= num_followers_; ++k) {
      const auto it = odom_records_.find(k);
      if (it == odom_records_.end()) {
        continue;
      }
      if (steady_age_s(it->second.stamp, now) < candidate_max_age_s_) {
        candidates.push_back(k);
      }
    }
    std::sort(candidates.begin(), candidates.end());
    return candidates;
  }

  void watchdog_callback() {
    const auto now = SteadyClock::now();

    if (state_ == State::TRACKING) {
      if (!have_leader_odom_) {
        // Wait for the first leader odometry during startup before arming failover.
        return;
      }
      if (steady_age_s(last_leader_odom_, now) >= leader_timeout_s_) {
        state_ = State::LOST;
        lost_since_ = now;
      } else {
        update_transition(this->now().seconds());
        return;
      }
    }

    if (state_ == State::LOST) {
      const auto cands = ranked_candidates(now);
      const auto it = std::find(cands.begin(), cands.end(), uav_id_);
      if (it != cands.end()) {
        const int rank = static_cast<int>(it - cands.begin());
        const double lost_elapsed = steady_age_s(lost_since_, now);
        if (lost_elapsed >= static_cast<double>(rank) * 0.2) {
          state_ = State::LEADING;
          ++current_term_;
          active_leader_id_ = uav_id_;
          last_wp_index_ = 0;
          publish_leader_status();
          return;
        }
      }
      const auto [cmd, yaw_rate] = compute_lost_cmd(now);
      publish_cmd_zero_stamp(cmd, yaw_rate);
      return;
    }

    if (state_ == State::LEADING) {
      const auto [cmd, yaw_rate] = compute_leading_cmd();
      publish_cmd_zero_stamp(cmd, yaw_rate);
    }
  }

  void status_callback() {
    if (state_ == State::LEADING) {
      publish_leader_status();
    }
  }

  void marker_callback() {
    if (!publish_markers_) {
      return;
    }
    const auto stamp = now_stamp();
    visualization_msgs::msg::MarkerArray arr;

    visualization_msgs::msg::Marker slot;
    slot.header.frame_id = "map";
    slot.header.stamp = stamp;
    slot.ns = "slot";
    slot.id = uav_id_;
    slot.type = visualization_msgs::msg::Marker::SPHERE;
    slot.action = visualization_msgs::msg::Marker::ADD;
    slot.pose.position.x = last_slot_pos_.x;
    slot.pose.position.y = last_slot_pos_.y;
    slot.pose.position.z = 0.0;
    slot.pose.orientation.w = 1.0;
    slot.scale.x = 0.4;
    slot.scale.y = 0.4;
    slot.scale.z = 0.4;
    slot.color.r = 0.1f;
    slot.color.g = 0.6f;
    slot.color.b = 1.0f;
    slot.color.a = 0.8f;
    arr.markers.push_back(slot);

    const auto it_self = odom_records_.find(uav_id_);
    Vec2 self_pos = it_self != odom_records_.end()
                        ? it_self->second.pos
                        : Vec2{0.0, 0.0};

    visualization_msgs::msg::Marker arrow;
    arrow.header.frame_id = "map";
    arrow.header.stamp = stamp;
    arrow.ns = "force";
    arrow.id = uav_id_;
    arrow.type = visualization_msgs::msg::Marker::ARROW;
    arrow.action = visualization_msgs::msg::Marker::ADD;
    arrow.pose.position.x = self_pos.x;
    arrow.pose.position.y = self_pos.y;
    arrow.pose.position.z = 0.0;
    const Vec2 force = last_force_;
    arrow.pose.orientation.x = 0.0;
    arrow.pose.orientation.y = 0.0;
    arrow.pose.orientation.z =
        std::sin(0.5 * std::atan2(force.y, force.x));
    arrow.pose.orientation.w =
        std::cos(0.5 * std::atan2(force.y, force.x));
    const double len = std::max(swarm::formation::norm(force), 0.1);
    arrow.scale.x = len;
    arrow.scale.y = 0.08;
    arrow.scale.z = 0.08;
    arrow.color.r = 1.0f;
    arrow.color.g = 0.3f;
    arrow.color.b = 0.1f;
    arrow.color.a = 0.9f;
    arr.markers.push_back(arrow);

    marker_pub_->publish(arr);
  }

  void publish_cmd(const builtin_interfaces::msg::Time& stamp,
                   const Vec2& vel, double yaw_rate) {
    geometry_msgs::msg::TwistStamped msg;
    msg.header.stamp = stamp;
    msg.header.frame_id = "map";
    msg.twist.linear.x = vel.x;
    msg.twist.linear.y = vel.y;
    msg.twist.linear.z = 0.0;
    msg.twist.angular.x = 0.0;
    msg.twist.angular.y = 0.0;
    msg.twist.angular.z = yaw_rate;
    cmd_pub_->publish(msg);
  }

  void publish_cmd_zero_stamp(const Vec2& vel, double yaw_rate) {
    builtin_interfaces::msg::Time zero;
    zero.sec = 0;
    zero.nanosec = 0;
    publish_cmd(zero, vel, yaw_rate);
  }

  void publish_leader_status() {
    swarm_interfaces::msg::LeaderStatus msg;
    msg.header.stamp = now();
    msg.header.frame_id = "map";
    msg.term = static_cast<uint32_t>(current_term_);
    msg.leader_id = static_cast<uint8_t>(active_leader_id_);
    msg.waypoint_index = static_cast<uint32_t>(std::max(last_wp_index_, 0));
    leader_status_pub_->publish(msg);
  }

  builtin_interfaces::msg::Time now_stamp() const {
    return now();
  }

  // Parameters.
  int uav_id_{1};
  int formation_index_{0};
  int num_followers_{4};
  std::string formation_type_{"v"};
  double spacing_{2.0};
  double v_angle_deg_{60.0};
  double dt_{0.02};
  double k_att_{1.0};
  double k_ff_{1.0};
  double k_yaw_{1.5};
  double tau_{0.25};
  double obs_d0_{3.0};
  double obs_k_rep_{1.5};
  double obs_barrier_margin_{0.8};
  double obs_safety_radius_{0.5};
  double uav_d0_{1.8};
  double uav_k_rep_{1.0};
  double uav_barrier_margin_{1.3};
  double rep_cap_{2.0};
  double tan_cap_{1.0};
  double dist_floor_{0.1};
  double barrier_range_{3.0};
  double barrier_alpha_{1.0};
  double v_max_{3.0};
  double a_max_{4.0};
  double leader_speed_{1.0};
  double yaw_rate_max_{0.2};
  double yaw_accel_max_{0.3};
  double acceptance_radius_{1.5};
  bool loop_{true};
  std::vector<double> waypoints_flat_;
  double leader_timeout_s_{0.5};
  double dead_reckon_s_{2.0};
  double candidate_max_age_s_{0.3};
  bool publish_markers_{true};

  swarm::apf::APFParams apf_params_;
  std::vector<Vec2> waypoints_;
  std::vector<Vec2> local_offsets_;

  State state_{State::TRACKING};
  int64_t current_term_{0};
  int64_t current_epoch_{-1};
  int active_leader_id_{0};

  std::map<int, OdomRecord> odom_records_;
  std::map<int, double> tangent_sides_;
  std::vector<ObstacleRecord> obstacles_;
  SteadyClock::time_point last_obstacle_stamp_{};

  OdomRecord leader_odom_;
  bool have_leader_odom_{false};
  SteadyClock::time_point last_leader_odom_{};
  SteadyClock::time_point lost_since_{};

  bool transition_active_{false};
  int transition_index_{0};
  double transition_start_s_{0.0};
  double transition_duration_{0.0};
  std::vector<Vec2> transition_start_;
  std::vector<Vec2> transition_goal_;
  std::vector<Vec2> transition_offsets_;
  std::vector<Vec2> transition_rates_;
  std::vector<Vec2> transition_accels_;

  Vec2 prev_cmd_vel_{0.0, 0.0};
  Vec2 last_slot_pos_{0.0, 0.0};
  int last_wp_index_{0};
  int slot_index_{0};
  Vec2 last_force_{0.0, 0.0};

  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_pub_;
  rclcpp::Publisher<swarm_interfaces::msg::LeaderStatus>::SharedPtr
      leader_status_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr
      marker_pub_;

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr leader_odom_sub_;
  std::vector<rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr>
      neighbor_subs_;
  rclcpp::Subscription<swarm_interfaces::msg::ObstacleArray>::SharedPtr
      obstacle_sub_;
  rclcpp::Subscription<swarm_interfaces::msg::FormationCommand>::SharedPtr
      formation_cmd_sub_;
  rclcpp::Subscription<swarm_interfaces::msg::LeaderStatus>::SharedPtr
      leader_status_sub_;

  rclcpp::TimerBase::SharedPtr watchdog_timer_;
  rclcpp::TimerBase::SharedPtr status_timer_;
  rclcpp::TimerBase::SharedPtr marker_timer_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<FollowerNode>());
  rclcpp::shutdown();
  return 0;
}
