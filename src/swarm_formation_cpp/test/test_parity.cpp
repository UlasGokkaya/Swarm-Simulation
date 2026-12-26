// Golden parity tests: C++ port (swarm_formation_cpp) vs. Python reference
// (swarm_formation.core).  Every expected value comes from the auto-generated
// golden_vectors.hpp and is asserted at 1e-9 tolerance.
#include <gtest/gtest.h>

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "golden_vectors.hpp"
#include "swarm_formation_cpp/apf.hpp"
#include "swarm_formation_cpp/formation.hpp"
#include "swarm_formation_cpp/kinematics.hpp"

namespace {

using swarm::apf::APFParams;
using swarm::apf::Threat;
using swarm::formation::Vec2;

constexpr double kTol = 1e-9;

template <typename T, std::size_t N>
constexpr std::size_t Len(const T (&)[N]) {
  return N;
}

void ExpectVec2Near(const Vec2& actual, const Vec2& expected) {
  EXPECT_NEAR(actual.x, expected.x, kTol);
  EXPECT_NEAR(actual.y, expected.y, kTol);
}

void ExpectVec2ArrayNear(const std::vector<Vec2>& actual,
                         const Vec2* expected, std::size_t expected_len) {
  ASSERT_EQ(actual.size(), expected_len);
  for (std::size_t k = 0; k < expected_len; ++k) {
    SCOPED_TRACE(testing::Message() << "element " << k);
    ExpectVec2Near(actual[k], expected[k]);
  }
}

void ExpectSidesEq(const std::map<int, double>& actual, int count,
                   const int* keys, const double* vals) {
  if (count == 0) {
    EXPECT_TRUE(actual.empty());
    return;
  }
  ASSERT_EQ(static_cast<std::size_t>(count), actual.size());
  for (int k = 0; k < count; ++k) {
    const auto it = actual.find(keys[k]);
    ASSERT_NE(it, actual.end()) << "missing side key " << keys[k];
    EXPECT_NEAR(it->second, vals[k], kTol);
  }
}

Threat MakeThreat(int id, bool is_obstacle, double radius, const Vec2& pos,
                  const Vec2& vel) {
  return Threat{id, pos, vel, radius, is_obstacle};
}

std::vector<Vec2> ToVec2Vector(const Vec2* arr, std::size_t len) {
  return std::vector<Vec2>(arr, arr + len);
}

// ---- Local offsets golden array lookup -------------------------------
const Vec2* GoldenOffsets(const std::string& formation_type, int n,
                          std::size_t* len) {
  if (formation_type == "v") {
    switch (n) {
      case 1: *len = Len(golden::kLocalOffsets_v_N1); return golden::kLocalOffsets_v_N1;
      case 2: *len = Len(golden::kLocalOffsets_v_N2); return golden::kLocalOffsets_v_N2;
      case 3: *len = Len(golden::kLocalOffsets_v_N3); return golden::kLocalOffsets_v_N3;
      case 4: *len = Len(golden::kLocalOffsets_v_N4); return golden::kLocalOffsets_v_N4;
      case 5: *len = Len(golden::kLocalOffsets_v_N5); return golden::kLocalOffsets_v_N5;
      case 6: *len = Len(golden::kLocalOffsets_v_N6); return golden::kLocalOffsets_v_N6;
    }
  } else if (formation_type == "line") {
    switch (n) {
      case 1: *len = Len(golden::kLocalOffsets_line_N1); return golden::kLocalOffsets_line_N1;
      case 2: *len = Len(golden::kLocalOffsets_line_N2); return golden::kLocalOffsets_line_N2;
      case 3: *len = Len(golden::kLocalOffsets_line_N3); return golden::kLocalOffsets_line_N3;
      case 4: *len = Len(golden::kLocalOffsets_line_N4); return golden::kLocalOffsets_line_N4;
      case 5: *len = Len(golden::kLocalOffsets_line_N5); return golden::kLocalOffsets_line_N5;
      case 6: *len = Len(golden::kLocalOffsets_line_N6); return golden::kLocalOffsets_line_N6;
    }
  } else if (formation_type == "diamond") {
    switch (n) {
      case 1: *len = Len(golden::kLocalOffsets_diamond_N1); return golden::kLocalOffsets_diamond_N1;
      case 2: *len = Len(golden::kLocalOffsets_diamond_N2); return golden::kLocalOffsets_diamond_N2;
      case 3: *len = Len(golden::kLocalOffsets_diamond_N3); return golden::kLocalOffsets_diamond_N3;
      case 4: *len = Len(golden::kLocalOffsets_diamond_N4); return golden::kLocalOffsets_diamond_N4;
      case 5: *len = Len(golden::kLocalOffsets_diamond_N5); return golden::kLocalOffsets_diamond_N5;
      case 6: *len = Len(golden::kLocalOffsets_diamond_N6); return golden::kLocalOffsets_diamond_N6;
    }
  }
  ADD_FAILURE() << "no golden offsets for " << formation_type << " N=" << n;
  *len = 0;
  return nullptr;
}

// ---- APF params rebuilt from golden constants ------------------------
#define GOLDEN_PARAMS(var, tag)                                              \
  APFParams var;                                                             \
  do {                                                                       \
    var.k_att = golden::tag##_p_k_att;                                       \
    var.k_ff = golden::tag##_p_k_ff;                                         \
    var.tau = golden::tag##_p_tau;                                           \
    var.k_yaw = golden::tag##_p_k_yaw;                                       \
    var.obs_d0 = golden::tag##_p_obs_d0;                                     \
    var.obs_k_rep = golden::tag##_p_obs_k_rep;                               \
    var.obs_barrier_margin = golden::tag##_p_obs_barrier_margin;             \
    var.obs_safety_radius = golden::tag##_p_obs_safety_radius;              \
    var.uav_d0 = golden::tag##_p_uav_d0;                                     \
    var.uav_k_rep = golden::tag##_p_uav_k_rep;                               \
    var.uav_barrier_margin = golden::tag##_p_uav_barrier_margin;            \
    var.rep_cap = golden::tag##_p_rep_cap;                                   \
    var.tan_cap = golden::tag##_p_tan_cap;                                   \
    var.dist_floor = golden::tag##_p_dist_floor;                             \
    var.barrier_range = golden::tag##_p_barrier_range;                       \
    var.barrier_alpha = golden::tag##_p_barrier_alpha;                       \
    var.barrier_iters = golden::tag##_p_barrier_iters;                       \
    var.v_max = golden::tag##_p_v_max;                                       \
    var.a_max = golden::tag##_p_a_max;                                       \
    var.dt = golden::tag##_p_dt;                                             \
  } while (false)

APFParams ParamsForFollowerCase(int c) {
  switch (c) {
    case 0: {
      GOLDEN_PARAMS(p, kFollow0);
      return p;
    }
    case 1: {
      GOLDEN_PARAMS(p, kFollow1);
      return p;
    }
    case 2: {
      GOLDEN_PARAMS(p, kFollow2);
      return p;
    }
    default:
      return APFParams{};
  }
}

}  // namespace

// ======================================================================
// formation.hpp
// ======================================================================

TEST(GoldenParity, ComputeLocalOffsets) {
  const std::string types[3] = {"v", "line", "diamond"};
  for (const std::string& fmt : types) {
    for (int n = 1; n <= 6; ++n) {
      SCOPED_TRACE(testing::Message() << fmt << " N=" << n);
      std::size_t expected_len = 0;
      const Vec2* expected =
          GoldenOffsets(fmt, n, &expected_len);
      ASSERT_NE(expected, nullptr);
      const std::vector<Vec2> actual =
          swarm::formation::compute_local_offsets(fmt, n, 2.0, 60.0);
      ExpectVec2ArrayNear(actual, expected, expected_len);
    }
  }
}

TEST(GoldenParity, ComputeSlotPositionsV4) {
  const std::vector<Vec2> v4 = swarm::formation::compute_local_offsets("v", 4);
  const Vec2 leader = golden::kLeaderPos[0];
  const Vec2* expected_by_yaw[Len(golden::kSlotYaws)] = {
      golden::kSlotPositions_v4_yaw0, golden::kSlotPositions_v4_yaw1,
      golden::kSlotPositions_v4_yaw2, golden::kSlotPositions_v4_yaw3};
  for (std::size_t k = 0; k < Len(golden::kSlotYaws); ++k) {
    SCOPED_TRACE(testing::Message() << "v4 yaw index " << k);
    ExpectVec2ArrayNear(
        swarm::formation::compute_slot_positions(leader, golden::kSlotYaws[k], v4),
        expected_by_yaw[k], Len(golden::kSlotPositions_v4_yaw0));
  }
}

TEST(GoldenParity, ComputeSlotPositionsLine3) {
  const std::vector<Vec2> line3 =
      swarm::formation::compute_local_offsets("line", 3);
  const Vec2 leader{-0.5, 2.4};
  const Vec2* expected_by_yaw[Len(golden::kSlotYaws)] = {
      golden::kSlotPositions_line3_yaw0, golden::kSlotPositions_line3_yaw1,
      golden::kSlotPositions_line3_yaw2, golden::kSlotPositions_line3_yaw3};
  for (std::size_t k = 0; k < Len(golden::kSlotYaws); ++k) {
    SCOPED_TRACE(testing::Message() << "line3 yaw index " << k);
    ExpectVec2ArrayNear(
        swarm::formation::compute_slot_positions(leader, golden::kSlotYaws[k], line3),
        expected_by_yaw[k], Len(golden::kSlotPositions_line3_yaw0));
  }
}

TEST(GoldenParity, ComputeSlotPositionsDiamond6) {
  const std::vector<Vec2> diamond6 =
      swarm::formation::compute_local_offsets("diamond", 6);
  const Vec2 leader{0.0, 0.0};
  const Vec2* expected_by_yaw[Len(golden::kSlotYaws)] = {
      golden::kSlotPositions_diamond6_yaw0, golden::kSlotPositions_diamond6_yaw1,
      golden::kSlotPositions_diamond6_yaw2, golden::kSlotPositions_diamond6_yaw3};
  for (std::size_t k = 0; k < Len(golden::kSlotYaws); ++k) {
    SCOPED_TRACE(testing::Message() << "diamond6 yaw index " << k);
    ExpectVec2ArrayNear(
        swarm::formation::compute_slot_positions(leader, golden::kSlotYaws[k], diamond6),
        expected_by_yaw[k], Len(golden::kSlotPositions_diamond6_yaw0));
  }
}

TEST(GoldenParity, ComputeSlotVelocities) {
  const std::vector<Vec2> v4 = swarm::formation::compute_local_offsets("v", 4);
  const std::vector<Vec2> rates = ToVec2Vector(
      golden::kOffsetRates, Len(golden::kOffsetRates));
  const Vec2 leader_vel{0.8, 0.3};

  SCOPED_TRACE("v4 with rates, yaw=0.7");
  ExpectVec2ArrayNear(
      swarm::formation::compute_slot_velocities(
          leader_vel, 0.7, 0.5, v4, rates),
      golden::kSlotVelocities_v4_rates_yaw07,
      Len(golden::kSlotVelocities_v4_rates_yaw07));

  SCOPED_TRACE("v4 without rates, yaw=pi/3");
  ExpectVec2ArrayNear(
      swarm::formation::compute_slot_velocities(
          leader_vel, swarm::formation::kPi / 3.0, -0.4, v4),
      golden::kSlotVelocities_v4_norates_yawPi3,
      Len(golden::kSlotVelocities_v4_norates_yawPi3));
}

TEST(GoldenParity, ComputeSlotAccelerations) {
  const std::vector<Vec2> v4 = swarm::formation::compute_local_offsets("v", 4);
  const std::vector<Vec2> rates = ToVec2Vector(
      golden::kOffsetRates, Len(golden::kOffsetRates));
  const std::vector<Vec2> accels = ToVec2Vector(
      golden::kOffsetAccels, Len(golden::kOffsetAccels));
  const Vec2 leader_accel{0.2, -0.1};

  SCOPED_TRACE("v4 full, yaw=1.1");
  ExpectVec2ArrayNear(
      swarm::formation::compute_slot_accelerations(
          leader_accel, 1.1, 0.5, 0.3, v4, rates, accels),
      golden::kSlotAccelerations_v4_full_yaw11,
      Len(golden::kSlotAccelerations_v4_full_yaw11));

  SCOPED_TRACE("v4 no rates/accels, yaw=1.1");
  ExpectVec2ArrayNear(
      swarm::formation::compute_slot_accelerations(
          leader_accel, 1.1, 0.5, 0.3, v4),
      golden::kSlotAccelerations_v4_norates_yaw11,
      Len(golden::kSlotAccelerations_v4_norates_yaw11));
}

TEST(GoldenParity, QuinticBlend) {
  for (std::size_t k = 0; k < Len(golden::kQuinticU); ++k) {
    SCOPED_TRACE(testing::Message() << "u index " << k);
    const auto [sigma, dsigma, d2sigma] =
        swarm::formation::quintic_blend(golden::kQuinticU[k]);
    EXPECT_NEAR(sigma, golden::kQuinticSigma[k], kTol);
    EXPECT_NEAR(dsigma, golden::kQuinticDSigma[k], kTol);
    EXPECT_NEAR(d2sigma, golden::kQuinticD2Sigma[k], kTol);
  }
}

TEST(GoldenParity, AssignSlotsMinSqDist) {
  for (int c = 0; c < 3; ++c) {
    SCOPED_TRACE(testing::Message() << "assign case " << c);
    const Vec2* current = nullptr;
    const Vec2* goal = nullptr;
    std::size_t cur_len = 0;
    std::size_t goal_len = 0;
    int expected_n = 0;
    const int* expected = nullptr;
    switch (c) {
      case 0:
        current = golden::kAssign0_current; goal = golden::kAssign0_goal;
        cur_len = Len(golden::kAssign0_current);
        goal_len = Len(golden::kAssign0_goal);
        expected_n = golden::kAssign0_n; expected = golden::kAssign0_result;
        break;
      case 1:
        current = golden::kAssign1_current; goal = golden::kAssign1_goal;
        cur_len = Len(golden::kAssign1_current);
        goal_len = Len(golden::kAssign1_goal);
        expected_n = golden::kAssign1_n; expected = golden::kAssign1_result;
        break;
      case 2:
        current = golden::kAssign2_current; goal = golden::kAssign2_goal;
        cur_len = Len(golden::kAssign2_current);
        goal_len = Len(golden::kAssign2_goal);
        expected_n = golden::kAssign2_n; expected = golden::kAssign2_result;
        break;
    }
    ASSERT_EQ(cur_len, goal_len);
    const std::vector<int> actual = swarm::formation::assign_slots_min_sq_dist(
        ToVec2Vector(current, cur_len), ToVec2Vector(goal, goal_len));
    ASSERT_EQ(actual.size(), static_cast<std::size_t>(expected_n));
    for (int k = 0; k < expected_n; ++k) {
      EXPECT_EQ(actual[static_cast<std::size_t>(k)], expected[k]);
    }
  }
}

// ======================================================================
// kinematics.hpp
// ======================================================================

TEST(GoldenParity, WrapAngle) {
  for (std::size_t k = 0; k < Len(golden::kWrapInputs); ++k) {
    SCOPED_TRACE(testing::Message() << "wrap index " << k);
    EXPECT_NEAR(swarm::kinematics::wrap_angle(golden::kWrapInputs[k]),
                golden::kWrapOutputs[k], kTol);
  }
}

TEST(GoldenParity, BodyAndWorldFrameVelocity) {
  for (std::size_t c = 0; c < Len(golden::kFrameYaws); ++c) {
    const Vec2 vel{golden::kFrameVels[2 * c], golden::kFrameVels[2 * c + 1]};
    const double yaw = golden::kFrameYaws[c];
    SCOPED_TRACE(testing::Message() << "frame case " << c);
    ExpectVec2Near(swarm::kinematics::body_to_world_vel(vel, yaw),
                   golden::kBodyToWorldOut[c]);
    ExpectVec2Near(swarm::kinematics::world_to_body_vel(vel, yaw),
                   golden::kWorldToBodyOut[c]);
  }
}

TEST(GoldenParity, SaturateVelocity) {
  for (std::size_t c = 0; c < Len(golden::kSatVelMaxes); ++c) {
    const Vec2 vel{golden::kSatVelVels[2 * c], golden::kSatVelVels[2 * c + 1]};
    SCOPED_TRACE(testing::Message() << "saturate_velocity case " << c);
    ExpectVec2Near(
        swarm::kinematics::saturate_velocity(vel, golden::kSatVelMaxes[c]),
        golden::kSatVelOut[c]);
  }
}

TEST(GoldenParity, SaturateAcceleration) {
  for (std::size_t c = 0; c < Len(golden::kSatAccMax); ++c) {
    const Vec2 cmd{golden::kSatAccCmd[2 * c], golden::kSatAccCmd[2 * c + 1]};
    const Vec2 prev{golden::kSatAccPrev[2 * c], golden::kSatAccPrev[2 * c + 1]};
    SCOPED_TRACE(testing::Message() << "saturate_acceleration case " << c);
    ExpectVec2Near(
        swarm::kinematics::saturate_acceleration(
            cmd, prev, golden::kSatAccMax[c], golden::kSatAccDt[c]),
        golden::kSatAccOut[c]);
  }
}

TEST(GoldenParity, StepFirstOrderPlantSingleStep) {
  const Vec2 pos{golden::kPlantInitPosX, golden::kPlantInitPosY};
  const Vec2 vel{golden::kPlantInitVelX, golden::kPlantInitVelY};
  const Vec2 cmd{golden::kPlantSeq5CmdVel[0], golden::kPlantSeq5CmdVel[1]};
  const auto [pos1, vel1, yaw1, yr1] = swarm::kinematics::step_first_order_plant(
      pos, vel, golden::kPlantInitYaw, golden::kPlantInitYawRate, cmd,
      golden::kPlantSeq5CmdYawRate, golden::kPlantDt);
  ExpectVec2Near(pos1, golden::kPlantSinglePos[0]);
  ExpectVec2Near(vel1, golden::kPlantSingleVel[0]);
  EXPECT_NEAR(yaw1, golden::kPlantSingleYaw, kTol);
  EXPECT_NEAR(yr1, golden::kPlantSingleYawRate, kTol);
}

TEST(GoldenParity, StepFirstOrderPlantFiveStepSequence) {
  Vec2 pos{golden::kPlantInitPosX, golden::kPlantInitPosY};
  Vec2 vel{golden::kPlantInitVelX, golden::kPlantInitVelY};
  const Vec2 cmd{golden::kPlantSeq5CmdVel[0], golden::kPlantSeq5CmdVel[1]};
  double yaw = golden::kPlantInitYaw;
  double yaw_rate = golden::kPlantInitYawRate;
  for (int step = 0; step < golden::kPlantSeq5Steps; ++step) {
    SCOPED_TRACE(testing::Message() << "plant step " << step);
    auto [pos_new, vel_new, yaw_new, yr_new] =
        swarm::kinematics::step_first_order_plant(
            pos, vel, yaw, yaw_rate, cmd, golden::kPlantSeq5CmdYawRate,
            golden::kPlantDt);
    pos = pos_new;
    vel = vel_new;
    yaw = yaw_new;
    yaw_rate = yr_new;
    ExpectVec2Near(pos, golden::kPlantSeq5Pos[step]);
    ExpectVec2Near(vel, golden::kPlantSeq5Vel[step]);
    EXPECT_NEAR(yaw, golden::kPlantSeq5Yaw[step], kTol);
    EXPECT_NEAR(yaw_rate, golden::kPlantSeq5YawRate[step], kTol);
  }
}

TEST(GoldenParity, ComputeLeaderWaypointCmd) {
  std::vector<Vec2> waypoints;
  waypoints.reserve(golden::kWaypointCount);
  for (int k = 0; k < golden::kWaypointCount; ++k) {
    waypoints.push_back(
        {golden::kWaypoints[2 * k], golden::kWaypoints[2 * k + 1]});
  }
  for (int c = 0; c < 4; ++c) {
    SCOPED_TRACE(testing::Message() << "leader case " << c);
    const Vec2* pos_arr = nullptr;
    double yaw = 0.0;
    double yaw_rate = 0.0;
    int wp_index = 0;
    bool loop = false;
    const Vec2* exp_vel = nullptr;
    double exp_yaw_rate = 0.0;
    int exp_index = 0;
    bool exp_finished = false;
    switch (c) {
      case 0:
        pos_arr = golden::kLeader0_pos; yaw = golden::kLeader0_yaw;
        yaw_rate = golden::kLeader0_yawRate; wp_index = golden::kLeader0_wpIndex;
        loop = golden::kLeader0_loop; exp_vel = golden::kLeader0_vel;
        exp_yaw_rate = golden::kLeader0_cmdYawRate;
        exp_index = golden::kLeader0_outIndex;
        exp_finished = golden::kLeader0_finished;
        break;
      case 1:
        pos_arr = golden::kLeader1_pos; yaw = golden::kLeader1_yaw;
        yaw_rate = golden::kLeader1_yawRate; wp_index = golden::kLeader1_wpIndex;
        loop = golden::kLeader1_loop; exp_vel = golden::kLeader1_vel;
        exp_yaw_rate = golden::kLeader1_cmdYawRate;
        exp_index = golden::kLeader1_outIndex;
        exp_finished = golden::kLeader1_finished;
        break;
      case 2:
        pos_arr = golden::kLeader2_pos; yaw = golden::kLeader2_yaw;
        yaw_rate = golden::kLeader2_yawRate; wp_index = golden::kLeader2_wpIndex;
        loop = golden::kLeader2_loop; exp_vel = golden::kLeader2_vel;
        exp_yaw_rate = golden::kLeader2_cmdYawRate;
        exp_index = golden::kLeader2_outIndex;
        exp_finished = golden::kLeader2_finished;
        break;
      case 3:
        pos_arr = golden::kLeader3_pos; yaw = golden::kLeader3_yaw;
        yaw_rate = golden::kLeader3_yawRate; wp_index = golden::kLeader3_wpIndex;
        loop = golden::kLeader3_loop; exp_vel = golden::kLeader3_vel;
        exp_yaw_rate = golden::kLeader3_cmdYawRate;
        exp_index = golden::kLeader3_outIndex;
        exp_finished = golden::kLeader3_finished;
        break;
    }
    const auto [cmd_vel, cmd_yaw_rate, new_index, finished] =
        swarm::kinematics::compute_leader_waypoint_cmd(
            *pos_arr, yaw, yaw_rate, waypoints, wp_index,
            1.0, 0.2, 0.3, 1.5, loop, 0.02, 1.5);
    ExpectVec2Near(cmd_vel, *exp_vel);
    EXPECT_NEAR(cmd_yaw_rate, exp_yaw_rate, kTol);
    EXPECT_EQ(new_index, exp_index);
    EXPECT_EQ(finished, exp_finished);
  }
}

// ======================================================================
// apf.hpp
// ======================================================================

TEST(GoldenParity, DeterministicUnitNormal) {
  for (std::size_t k = 0; k < Len(golden::kDetNormalA); ++k) {
    SCOPED_TRACE(testing::Message() << "det-normal pair " << k);
    ExpectVec2Near(
        swarm::apf::deterministic_unit_normal(golden::kDetNormalA[k],
                                              golden::kDetNormalB[k]),
        golden::kDetNormalOut[k]);
  }
}

TEST(GoldenParity, ComputeAttractiveForce) {
  const APFParams defaults;
  ExpectVec2Near(
      swarm::apf::compute_attractive_force(
          golden::kAttr0Pos[0], golden::kAttr0SlotPos[0],
          golden::kAttr0SlotVel[0], golden::kAttr0SlotAccel[0], defaults),
      golden::kAttr0Out[0]);

  APFParams tuned;
  tuned.k_att = golden::kAttr1_k_att;
  tuned.k_ff = golden::kAttr1_k_ff;
  tuned.tau = golden::kAttr1_tau;
  ExpectVec2Near(
      swarm::apf::compute_attractive_force(
          golden::kAttr1Pos[0], golden::kAttr1SlotPos[0],
          golden::kAttr1SlotVel[0], golden::kAttr1SlotAccel[0], tuned),
      golden::kAttr1Out[0]);
}

TEST(GoldenParity, ComputeRepulsiveForce) {
  const Vec2 goal_dir{golden::kRepGoalX, golden::kRepGoalY};
  const Vec2 pos{0.0, 0.0};
  const APFParams params;

  // Case 0: obstacle far outside rho_0 -> no force, sides cleared.
  {
    std::vector<Threat> threats;
    threats.push_back(MakeThreat(
        golden::kRep0_t0_id, golden::kRep0_t0_is_obstacle,
        golden::kRep0_t0_radius, golden::kRep0_t0_pos[0],
        golden::kRep0_t0_vel[0]));
    const auto [rep, tan_, sides] = swarm::apf::compute_repulsive_force(
        0, pos, goal_dir, threats, params);
    ExpectVec2Near(rep, golden::kRep0_rep[0]);
    ExpectVec2Near(tan_, golden::kRep0_tan[0]);
    ExpectSidesEq(sides, golden::kRep0_side_count, nullptr, nullptr);
  }
  // Case 1: obstacle inside rho_0 (head-on).
  {
    std::vector<Threat> threats;
    threats.push_back(MakeThreat(
        golden::kRep1_t0_id, golden::kRep1_t0_is_obstacle,
        golden::kRep1_t0_radius, golden::kRep1_t0_pos[0],
        golden::kRep1_t0_vel[0]));
    const auto [rep, tan_, sides] = swarm::apf::compute_repulsive_force(
        0, pos, goal_dir, threats, params);
    ExpectVec2Near(rep, golden::kRep1_rep[0]);
    ExpectVec2Near(tan_, golden::kRep1_tan[0]);
    ExpectSidesEq(sides, golden::kRep1_side_count,
                  golden::kRep1_side_keys, golden::kRep1_side_vals);
  }
  // Case 2: symmetric head-on obstacle pair -> opposite tangential sides.
  {
    std::vector<Threat> threats;
    threats.push_back(MakeThreat(
        golden::kRep2_t0_id, golden::kRep2_t0_is_obstacle,
        golden::kRep2_t0_radius, golden::kRep2_t0_pos[0],
        golden::kRep2_t0_vel[0]));
    threats.push_back(MakeThreat(
        golden::kRep2_t1_id, golden::kRep2_t1_is_obstacle,
        golden::kRep2_t1_radius, golden::kRep2_t1_pos[0],
        golden::kRep2_t1_vel[0]));
    const auto [rep, tan_, sides] = swarm::apf::compute_repulsive_force(
        0, pos, goal_dir, threats, params);
    ExpectVec2Near(rep, golden::kRep2_rep[0]);
    ExpectVec2Near(tan_, golden::kRep2_tan[0]);
    ExpectSidesEq(sides, golden::kRep2_side_count,
                  golden::kRep2_side_keys, golden::kRep2_side_vals);
  }
  // Case 3: neighbour UAV pair inside uav_d0.
  {
    std::vector<Threat> threats;
    threats.push_back(MakeThreat(
        golden::kRep3_t0_id, golden::kRep3_t0_is_obstacle,
        golden::kRep3_t0_radius, golden::kRep3_t0_pos[0],
        golden::kRep3_t0_vel[0]));
    const auto [rep, tan_, sides] = swarm::apf::compute_repulsive_force(
        0, pos, goal_dir, threats, params);
    ExpectVec2Near(rep, golden::kRep3_rep[0]);
    ExpectVec2Near(tan_, golden::kRep3_tan[0]);
    ExpectSidesEq(sides, golden::kRep3_side_count, nullptr, nullptr);
  }
  // Case 4: pre-seeded tangent side must persist.
  {
    std::vector<Threat> threats;
    threats.push_back(MakeThreat(
        golden::kRep4_t0_id, golden::kRep4_t0_is_obstacle,
        golden::kRep4_t0_radius, golden::kRep4_t0_pos[0],
        golden::kRep4_t0_vel[0]));
    std::map<int, double> preset;
    preset[golden::kRep4_presetSideKeys[0]] = golden::kRep4_presetSideVals[0];
    const auto [rep, tan_, sides] = swarm::apf::compute_repulsive_force(
        0, pos, goal_dir, threats, params, preset);
    ExpectVec2Near(rep, golden::kRep4_rep[0]);
    ExpectVec2Near(tan_, golden::kRep4_tan[0]);
    ExpectSidesEq(sides, golden::kRep4_side_count,
                  golden::kRep4_side_keys, golden::kRep4_side_vals);
  }
}

TEST(GoldenParity, ApplyClosingSpeedBarrier) {
  const Vec2 pos{0.0, 0.0};
  const APFParams params;

  // Case 0: obstacle threat (no violation for this geometry).
  {
    std::vector<Threat> threats;
    threats.push_back(MakeThreat(
        golden::kBarrier0_t0_id, golden::kBarrier0_t0_is_obstacle,
        golden::kBarrier0_t0_radius, golden::kBarrier0_t0_pos[0],
        golden::kBarrier0_t0_vel[0]));
    ExpectVec2Near(
        swarm::apf::apply_closing_speed_barrier(
            0, pos, golden::kBarrier0_velIn[0], threats, params),
        golden::kBarrier0_velOut[0]);
  }
  // Case 1: neighbour UAV closing-speed violation -> projected.
  {
    std::vector<Threat> threats;
    threats.push_back(MakeThreat(
        golden::kBarrier1_t0_id, golden::kBarrier1_t0_is_obstacle,
        golden::kBarrier1_t0_radius, golden::kBarrier1_t0_pos[0],
        golden::kBarrier1_t0_vel[0]));
    ExpectVec2Near(
        swarm::apf::apply_closing_speed_barrier(
            0, pos, golden::kBarrier1_velIn[0], threats, params),
        golden::kBarrier1_velOut[0]);
  }
  // Case 2: no threats -> passthrough.
  {
    ExpectVec2Near(
        swarm::apf::apply_closing_speed_barrier(
            0, pos, golden::kBarrier2_velIn[0], {}, params),
        golden::kBarrier2_velOut[0]);
  }
}

namespace {

void RunFollowerCase(int c) {
  SCOPED_TRACE(testing::Message() << "follower case " << c);
  const Vec2* pos = nullptr;
  double yaw = 0.0;
  const Vec2* prev_vel = nullptr;
  const Vec2* slot_pos = nullptr;
  const Vec2* slot_vel = nullptr;
  const Vec2* slot_accel = nullptr;
  double leader_yaw = 0.0;
  int self_id = 0;
  int threat_count = 0;
  int preset_side_count = 0;
  const int* preset_side_keys = nullptr;
  const double* preset_side_vals = nullptr;
  const Vec2* exp_vel = nullptr;
  double exp_yaw_rate = 0.0;
  int side_count = 0;
  const int* side_keys = nullptr;
  const double* side_vals = nullptr;
  const Vec2* dbg_attractive = nullptr;
  const Vec2* dbg_repulsive = nullptr;
  const Vec2* dbg_tangential = nullptr;
  const Vec2* dbg_total = nullptr;

  switch (c) {
    case 0:
      self_id = golden::kFollow0_self_id;
      pos = golden::kFollow0_pos; yaw = golden::kFollow0_yaw;
      prev_vel = golden::kFollow0_prev_vel;
      slot_pos = golden::kFollow0_slot_pos;
      slot_vel = golden::kFollow0_slot_vel;
      slot_accel = golden::kFollow0_slot_accel;
      leader_yaw = golden::kFollow0_leader_yaw;
      threat_count = golden::kFollow0_threat_count;
      preset_side_count = golden::kFollow0_preset_side_count;
      exp_vel = golden::kFollow0_vel;
      exp_yaw_rate = golden::kFollow0_yaw_rate;
      side_count = golden::kFollow0_side_count;
      dbg_attractive = golden::kFollow0_dbg_attractive;
      dbg_repulsive = golden::kFollow0_dbg_repulsive;
      dbg_tangential = golden::kFollow0_dbg_tangential;
      dbg_total = golden::kFollow0_dbg_total;
      break;
    case 1:
      self_id = golden::kFollow1_self_id;
      pos = golden::kFollow1_pos; yaw = golden::kFollow1_yaw;
      prev_vel = golden::kFollow1_prev_vel;
      slot_pos = golden::kFollow1_slot_pos;
      slot_vel = golden::kFollow1_slot_vel;
      slot_accel = golden::kFollow1_slot_accel;
      leader_yaw = golden::kFollow1_leader_yaw;
      threat_count = golden::kFollow1_threat_count;
      preset_side_count = golden::kFollow1_preset_side_count;
      exp_vel = golden::kFollow1_vel;
      exp_yaw_rate = golden::kFollow1_yaw_rate;
      side_count = golden::kFollow1_side_count;
      side_keys = golden::kFollow1_side_keys;
      side_vals = golden::kFollow1_side_vals;
      dbg_attractive = golden::kFollow1_dbg_attractive;
      dbg_repulsive = golden::kFollow1_dbg_repulsive;
      dbg_tangential = golden::kFollow1_dbg_tangential;
      dbg_total = golden::kFollow1_dbg_total;
      break;
    case 2:
      self_id = golden::kFollow2_self_id;
      pos = golden::kFollow2_pos; yaw = golden::kFollow2_yaw;
      prev_vel = golden::kFollow2_prev_vel;
      slot_pos = golden::kFollow2_slot_pos;
      slot_vel = golden::kFollow2_slot_vel;
      slot_accel = golden::kFollow2_slot_accel;
      leader_yaw = golden::kFollow2_leader_yaw;
      threat_count = golden::kFollow2_threat_count;
      preset_side_count = golden::kFollow2_preset_side_count;
      preset_side_keys = golden::kFollow2_preset_side_keys;
      preset_side_vals = golden::kFollow2_preset_side_vals;
      exp_vel = golden::kFollow2_vel;
      exp_yaw_rate = golden::kFollow2_yaw_rate;
      side_count = golden::kFollow2_side_count;
      side_keys = golden::kFollow2_side_keys;
      side_vals = golden::kFollow2_side_vals;
      dbg_attractive = golden::kFollow2_dbg_attractive;
      dbg_repulsive = golden::kFollow2_dbg_repulsive;
      dbg_tangential = golden::kFollow2_dbg_tangential;
      dbg_total = golden::kFollow2_dbg_total;
      break;
    default:
      FAIL() << "unknown follower case";
      return;
  }

  std::vector<Threat> threats;
  threats.reserve(static_cast<std::size_t>(threat_count));
  if (c == 1) {
    threats.push_back(MakeThreat(
        golden::kFollow1_t0_id, golden::kFollow1_t0_is_obstacle,
        golden::kFollow1_t0_radius, golden::kFollow1_t0_pos[0],
        golden::kFollow1_t0_vel[0]));
  } else if (c == 2) {
    threats.push_back(MakeThreat(
        golden::kFollow2_t0_id, golden::kFollow2_t0_is_obstacle,
        golden::kFollow2_t0_radius, golden::kFollow2_t0_pos[0],
        golden::kFollow2_t0_vel[0]));
  }

  std::map<int, double> tangent_sides;
  for (int k = 0; k < preset_side_count; ++k) {
    tangent_sides[preset_side_keys[k]] = preset_side_vals[k];
  }

  const APFParams params = ParamsForFollowerCase(c);

  const auto [vel_cmd, yaw_rate_cmd, sides, debug] =
      swarm::apf::compute_follower_command(
          self_id, *pos, yaw, *prev_vel, *slot_pos, *slot_vel, *slot_accel,
          leader_yaw, threats, params, tangent_sides);

  ExpectVec2Near(vel_cmd, *exp_vel);
  EXPECT_NEAR(yaw_rate_cmd, exp_yaw_rate, kTol);
  ExpectSidesEq(sides, side_count, side_keys, side_vals);
  ExpectVec2Near(debug.attractive, *dbg_attractive);
  ExpectVec2Near(debug.repulsive, *dbg_repulsive);
  ExpectVec2Near(debug.tangential, *dbg_tangential);
  ExpectVec2Near(debug.total, *dbg_total);
}

}  // namespace

TEST(GoldenParity, ComputeFollowerCommand) {
  RunFollowerCase(0);
  RunFollowerCase(1);
  RunFollowerCase(2);
}

// ======================================================================
// Cross-checks tying the golden constants to their documented cases
// ======================================================================

TEST(GoldenParity, GoldenAssignmentCase1IsATie) {
  // The generator documented case 1 as an exact tie where lexicographic
  // (identity) assignment must win; verify the tie exists in the cost matrix.
  const std::size_t n = Len(golden::kAssign1_current);
  ASSERT_EQ(n, static_cast<std::size_t>(2));
  const Vec2 c0 = golden::kAssign1_current[0];
  const Vec2 c1 = golden::kAssign1_current[1];
  const Vec2 g0 = golden::kAssign1_goal[0];
  const Vec2 g1 = golden::kAssign1_goal[1];
  const double identity = swarm::formation::norm(c0 - g0) *
                              swarm::formation::norm(c0 - g0) +
                          swarm::formation::norm(c1 - g1) *
                              swarm::formation::norm(c1 - g1);
  const double swapped = swarm::formation::norm(c0 - g1) *
                             swarm::formation::norm(c0 - g1) +
                         swarm::formation::norm(c1 - g0) *
                             swarm::formation::norm(c1 - g0);
  EXPECT_NEAR(identity, swapped, kTol);
  ASSERT_EQ(Len(golden::kAssign1_result), n);
  EXPECT_EQ(golden::kAssign1_result[0], 0);
  EXPECT_EQ(golden::kAssign1_result[1], 1);
}

TEST(GoldenParity, DeterministicUnitNormalIsAntisymmetric) {
  for (std::size_t k = 0; k < Len(golden::kDetNormalA); ++k) {
    const int a = golden::kDetNormalA[k];
    const int b = golden::kDetNormalB[k];
    if (a == b) {
      continue;
    }
    const Vec2 forward =
        swarm::apf::deterministic_unit_normal(a, b);
    const Vec2 backward =
        swarm::apf::deterministic_unit_normal(b, a);
    EXPECT_NEAR(forward.x, -backward.x, kTol);
    EXPECT_NEAR(forward.y, -backward.y, kTol);
    EXPECT_NEAR(swarm::formation::norm(forward), 1.0, kTol);
  }
}
