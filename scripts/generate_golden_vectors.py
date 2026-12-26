#!/usr/bin/env python3
"""Generate golden parity vectors for the C++ port of swarm_formation.core.

Runs the pure-Python reference implementations in
``swarm_formation.core.{formation,kinematics,apf}`` and emits
``src/swarm_formation_cpp/test/golden_vectors.hpp`` with C++17 ``inline const``
arrays.  Every expected value is written with Python ``repr()`` (shortest
round-trip decimal), so the C++ golden constants are bit-exact to the Python
reference and the parity test can verify them at 1e-9 tolerance.

Usage:
    python3 scripts/generate_golden_vectors.py
"""
from __future__ import annotations

import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.abspath(os.path.join(_HERE, "..", "src", "swarm_formation"))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

import numpy as np  # noqa: E402

from swarm_formation.core import apf as A  # noqa: E402
from swarm_formation.core import formation as F  # noqa: E402
from swarm_formation.core import kinematics as K  # noqa: E402

OUT_PATH = os.path.abspath(
    os.path.join(_HERE, "..", "src", "swarm_formation_cpp", "test", "golden_vectors.hpp")
)

_LINES: list[str] = []


def w(line: str = "") -> None:
    _LINES.append(line)


def d(x) -> str:
    """Round-trip-exact decimal literal for a double."""
    return repr(float(x))


def i(x) -> str:
    return str(int(x))


def b(x) -> str:
    return "true" if bool(x) else "false"


def xy(x, y) -> str:
    return "{%s, %s}" % (d(x), d(y))


def vec_array(name: str, rows) -> None:
    rows = [(float(r[0]), float(r[1])) for r in rows]
    assert rows, f"refusing to emit empty Vec2 array {name}"
    w(f"inline const swarm::formation::Vec2 {name}[] = {{")
    for x, y in rows:
        w(f"    {xy(x, y)},")
    w("};")


def double_array(name: str, vals) -> None:
    vals = [float(v) for v in vals]
    assert vals, f"refusing to emit empty double array {name}"
    w(f"inline const double {name}[] = {{")
    for v in vals:
        w(f"    {d(v)},")
    w("};")


def int_array(name: str, vals) -> None:
    vals = [int(v) for v in vals]
    assert vals, f"refusing to emit empty int array {name}"
    w(f"inline const int {name}[] = {{")
    for v in vals:
        w(f"    {i(v)},")
    w("};")


def bool_array(name: str, vals) -> None:
    vals = [bool(v) for v in vals]
    assert vals, f"refusing to emit empty bool array {name}"
    w(f"inline const bool {name}[] = {{")
    for v in vals:
        w(f"    {b(v)},")
    w("};")


def ds(name: str, val) -> None:
    w(f"inline const double {name} = {d(val)};")


def is_(name: str, val) -> None:
    w(f"inline const int {name} = {i(val)};")


def bs(name: str, val) -> None:
    w(f"inline const bool {name} = {b(val)};")


def emit_threat(prefix: str, t: "A.Threat") -> None:
    is_(f"{prefix}_id", t.id)
    bs(f"{prefix}_is_obstacle", t.is_obstacle)
    ds(f"{prefix}_radius", t.radius)
    vec_array(f"{prefix}_pos", [t.position])
    vec_array(f"{prefix}_vel", [t.velocity])


def emit_sides(prefix: str, sides: "dict[int, float]") -> None:
    """Emit a tangent-sides map as count + sorted key/value arrays."""
    keys = sorted(sides)
    is_(f"{prefix}_side_count", len(keys))
    if keys:
        int_array(f"{prefix}_side_keys", keys)
        double_array(f"{prefix}_side_vals", [sides[k] for k in keys])


def emit_follower_case(tag: str, case: dict) -> None:
    """Emit inputs + golden outputs of one compute_follower_command case."""
    is_(f"{tag}_self_id", case["self_id"])
    vec_array(f"{tag}_pos", [case["pos"]])
    ds(f"{tag}_yaw", case["yaw"])
    vec_array(f"{tag}_prev_vel", [case["prev_vel"]])
    vec_array(f"{tag}_slot_pos", [case["slot_pos"]])
    vec_array(f"{tag}_slot_vel", [case["slot_vel"]])
    vec_array(f"{tag}_slot_accel", [case["slot_accel"]])
    ds(f"{tag}_leader_yaw", case["leader_yaw"])
    is_(f"{tag}_threat_count", len(case["threats"]))
    for k, t in enumerate(case["threats"]):
        emit_threat(f"{tag}_t{k}", t)
    for key in ("k_att", "k_ff", "tau", "k_yaw", "obs_d0", "obs_k_rep",
                "obs_barrier_margin", "obs_safety_radius", "uav_d0",
                "uav_k_rep", "uav_barrier_margin", "rep_cap", "tan_cap",
                "dist_floor", "barrier_range", "barrier_alpha", "v_max",
                "a_max", "dt"):
        ds(f"{tag}_p_{key}", getattr(case["params"], key))
    is_(f"{tag}_p_barrier_iters", case["params"].barrier_iters)
    is_(f"{tag}_preset_side_count", len(case["tangent_sides"]))
    if case["tangent_sides"]:
        int_array(f"{tag}_preset_side_keys", sorted(case["tangent_sides"]))
        double_array(
            f"{tag}_preset_side_vals",
            [case["tangent_sides"][k] for k in sorted(case["tangent_sides"])],
        )

    vel, yaw_rate, sides, dbg = A.compute_follower_command(
        case["self_id"], case["pos"], case["yaw"], case["prev_vel"],
        case["slot_pos"], case["slot_vel"], case["slot_accel"],
        case["leader_yaw"], case["threats"], case["params"],
        case["tangent_sides"],
    )
    vec_array(f"{tag}_vel", [vel])
    ds(f"{tag}_yaw_rate", yaw_rate)
    emit_sides(f"{tag}", sides)
    vec_array(f"{tag}_dbg_attractive", [dbg["attractive"]])
    vec_array(f"{tag}_dbg_repulsive", [dbg["repulsive"]])
    vec_array(f"{tag}_dbg_tangential", [dbg["tangential"]])
    vec_array(f"{tag}_dbg_total", [dbg["total"]])


def main() -> None:
    w("// Auto-generated by scripts/generate_golden_vectors.py -- DO NOT EDIT.")
    w("// Golden parity vectors: Python reference (swarm_formation.core)")
    w("// vs. C++ port (swarm_formation_cpp).  All values are shortest")
    w("// round-trip repr() of the Python doubles, i.e. bit-exact inputs for")
    w("// the 1e-9 tolerance parity test in test_parity.cpp.")
    w("#pragma once")
    w()
    w("#include \"swarm_formation_cpp/formation.hpp\"")
    w()
    w("namespace golden {")
    w()

    # ------------------------------------------------------------------
    # compute_local_offsets: ("v", "line", "diamond") x N = 1..6
    # ------------------------------------------------------------------
    w("// ---- compute_local_offsets ----")
    for fmt in ("v", "line", "diamond"):
        for n in range(1, 7):
            offs = F.compute_local_offsets(fmt, n, spacing=2.0, v_angle_deg=60.0)
            vec_array(f"kLocalOffsets_{fmt}_N{n}", offs)
    w()

    # Shared inputs for the slot transforms below.
    w("// ---- shared slot-transform inputs ----")
    vec_array("kLeaderPos", [(1.2, -0.7)])
    double_array("kSlotYaws", [0.0, math.pi / 2.0, math.pi, 0.7])
    is_("kSlotYawCount", 4)
    vec_array("kLeaderVel", [(0.8, 0.3)])
    vec_array("kLeaderAccel", [(0.2, -0.1)])
    w()

    # ------------------------------------------------------------------
    # compute_slot_positions: yaw = 0, pi/2, pi, 0.7
    # ------------------------------------------------------------------
    w("// ---- compute_slot_positions ----")
    offs_v4 = F.compute_local_offsets("v", 4)
    offs_l3 = F.compute_local_offsets("line", 3)
    offs_d6 = F.compute_local_offsets("diamond", 6)
    leader_pos = np.array([1.2, -0.7])
    for k, yaw in enumerate((0.0, math.pi / 2.0, math.pi, 0.7)):
        pos = F.compute_slot_positions(leader_pos, yaw, offs_v4)
        vec_array(f"kSlotPositions_v4_yaw{k}", pos)
    leader_l3 = np.array([-0.5, 2.4])
    for k, yaw in enumerate((0.0, math.pi / 2.0, math.pi, 0.7)):
        pos = F.compute_slot_positions(leader_l3, yaw, offs_l3)
        vec_array(f"kSlotPositions_line3_yaw{k}", pos)
    leader_d6 = np.array([0.0, 0.0])
    for k, yaw in enumerate((0.0, math.pi / 2.0, math.pi, 0.7)):
        pos = F.compute_slot_positions(leader_d6, yaw, offs_d6)
        vec_array(f"kSlotPositions_diamond6_yaw{k}", pos)
    w()

    # ------------------------------------------------------------------
    # compute_slot_velocities / compute_slot_accelerations
    # ------------------------------------------------------------------
    w("// ---- compute_slot_velocities / compute_slot_accelerations ----")
    rates = np.array([[0.05, -0.1], [0.1, 0.2], [-0.15, 0.05], [0.2, -0.25]])
    accels = np.array([[0.01, -0.02], [0.02, 0.01], [-0.01, 0.03], [0.0, 0.02]])
    vec_array("kOffsetRates", rates)
    vec_array("kOffsetAccels", accels)

    vel = F.compute_slot_velocities(
        np.array([0.8, 0.3]), 0.7, 0.5, offs_v4, rates)
    vec_array("kSlotVelocities_v4_rates_yaw07", vel)
    vel_norates = F.compute_slot_velocities(
        np.array([0.8, 0.3]), math.pi / 3.0, -0.4, offs_v4)
    vec_array("kSlotVelocities_v4_norates_yawPi3", vel_norates)

    acc = F.compute_slot_accelerations(
        np.array([0.2, -0.1]), 1.1, 0.5, 0.3, offs_v4, rates, accels)
    vec_array("kSlotAccelerations_v4_full_yaw11", acc)
    acc_norates = F.compute_slot_accelerations(
        np.array([0.2, -0.1]), 1.1, 0.5, 0.3, offs_v4)
    vec_array("kSlotAccelerations_v4_norates_yaw11", acc_norates)
    w()

    # ------------------------------------------------------------------
    # quintic_blend
    # ------------------------------------------------------------------
    w("// ---- quintic_blend ----")
    us = [-0.2, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
    sig, dsig, d2sig = [], [], []
    for u in us:
        s, ds_, d2_ = F.quintic_blend(u)
        sig.append(s)
        dsig.append(ds_)
        d2sig.append(d2_)
    double_array("kQuinticU", us)
    double_array("kQuinticSigma", sig)
    double_array("kQuinticDSigma", dsig)
    double_array("kQuinticD2Sigma", d2sig)
    is_("kQuinticCount", len(us))
    w()

    # ------------------------------------------------------------------
    # assign_slots_min_sq_dist (including tie-break)
    # ------------------------------------------------------------------
    w("// ---- assign_slots_min_sq_dist ----")
    assign_cases = [
        # 0: v(3) -> line(3), distinct optimum
        (F.compute_local_offsets("v", 3), F.compute_local_offsets("line", 3)),
        # 1: exact tie, lexicographic (identity) must win
        (np.array([[0.0, 0.0], [2.0, 0.0]]), np.array([[0.0, 1.0], [0.0, -1.0]])),
        # 2: current == goal, identity assignment
        (F.compute_local_offsets("diamond", 6), F.compute_local_offsets("diamond", 6)),
    ]
    for c, (cur, goal) in enumerate(assign_cases):
        perm = F.assign_slots_min_sq_dist(cur, goal)
        vec_array(f"kAssign{c}_current", cur)
        vec_array(f"kAssign{c}_goal", goal)
        int_array(f"kAssign{c}_result", perm)
        is_(f"kAssign{c}_n", len(perm))
    w()

    # ------------------------------------------------------------------
    # wrap_angle
    # ------------------------------------------------------------------
    w("// ---- wrap_angle ----")
    wrap_in = [0.0, math.pi, -math.pi, 3.0 * math.pi, -3.0 * math.pi,
               math.pi / 2.0, -math.pi / 2.0, 2.0 * math.pi, -2.0 * math.pi,
               0.7, -7.7, 100.25]
    wrap_out = [K.wrap_angle(a) for a in wrap_in]
    double_array("kWrapInputs", wrap_in)
    double_array("kWrapOutputs", wrap_out)
    is_("kWrapCount", len(wrap_in))
    w()

    # ------------------------------------------------------------------
    # body_to_world_vel / world_to_body_vel
    # ------------------------------------------------------------------
    w("// ---- body_to_world_vel / world_to_body_vel ----")
    frame_cases = [((1.0, 0.0), 0.7), ((0.0, 1.0), 0.7), ((2.0, -1.0), math.pi / 2.0),
                   ((3.0, 4.0), -0.35), ((0.0, 0.0), 1.23), ((-0.5, 0.5), math.pi)]
    b2w = [K.body_to_world_vel(np.array(v), yaw) for v, yaw in frame_cases]
    w2b = [K.world_to_body_vel(np.array(v), yaw) for v, yaw in frame_cases]
    double_array("kFrameVels", [c for v, _ in frame_cases for c in v])
    double_array("kFrameYaws", [yaw for _, yaw in frame_cases])
    is_("kFrameCount", len(frame_cases))
    vec_array("kBodyToWorldOut", b2w)
    vec_array("kWorldToBodyOut", w2b)
    w()

    # ------------------------------------------------------------------
    # saturate_velocity / saturate_acceleration
    # ------------------------------------------------------------------
    w("// ---- saturate_velocity ----")
    sat_v_in = [((5.0, 0.0), 2.5), ((3.0, 4.0), 5.0), ((1.0, 1.0), 10.0),
                ((0.5, -0.5), 0.0), ((-2.0, 1.0), 1.5)]
    sat_v_out = [K.saturate_velocity(np.array(v), vmax) for v, vmax in sat_v_in]
    double_array("kSatVelVels", [c for v, _ in sat_v_in for c in v])
    double_array("kSatVelMaxes", [vmax for _, vmax in sat_v_in])
    is_("kSatVelCount", len(sat_v_in))
    vec_array("kSatVelOut", sat_v_out)
    w()

    w("// ---- saturate_acceleration ----")
    sat_a_in = [((5.0, 5.0), (0.0, 0.0), 4.0, 0.02),
                ((0.0, 0.0), (3.0, 3.0), 2.0, 0.5),
                ((1.0, 2.0), (0.0, 0.0), 2.0, 0.5),
                ((0.3, -0.4), (0.1, -0.1), 4.0, 0.02),
                ((1.0, 0.0), (0.0, 0.0), 0.0, 0.1)]
    sat_a_out = [K.saturate_acceleration(np.array(c), np.array(p), am, dt)
                 for c, p, am, dt in sat_a_in]
    double_array("kSatAccCmd", [x for c, _, _, _ in sat_a_in for x in c])
    double_array("kSatAccPrev", [x for _, p, _, _ in sat_a_in for x in p])
    double_array("kSatAccMax", [am for _, _, am, _ in sat_a_in])
    double_array("kSatAccDt", [dt for _, _, _, dt in sat_a_in])
    is_("kSatAccCount", len(sat_a_in))
    vec_array("kSatAccOut", sat_a_out)
    w()

    # ------------------------------------------------------------------
    # step_first_order_plant: single step + 5-step sequence
    # ------------------------------------------------------------------
    w("// ---- step_first_order_plant ----")
    plant_kwargs = dict(dt=0.02)  # tau_v/tau_yaw/v_max/a_max/yaw_rate_max default
    p0 = np.array([0.0, 0.0])
    v0 = np.array([0.5, 0.0])
    yaw0, yr0 = 0.0, 0.0
    cmd_v = np.array([1.5, 0.5])
    cmd_yr = 0.4

    pos1, vel1, yaw1, yr1 = K.step_first_order_plant(
        p0, v0, yaw0, yr0, cmd_v, cmd_yr, **plant_kwargs)
    vec_array("kPlantSinglePos", [pos1])
    vec_array("kPlantSingleVel", [vel1])
    ds("kPlantSingleYaw", yaw1)
    ds("kPlantSingleYawRate", yr1)
    ds("kPlantDt", plant_kwargs["dt"])

    seq_pos, seq_vel, seq_yaw, seq_yr = [], [], [], []
    p, v, yaw, yr = p0, v0, yaw0, yr0
    for _ in range(5):
        p, v, yaw, yr = K.step_first_order_plant(
            p, v, yaw, yr, cmd_v, cmd_yr, **plant_kwargs)
        seq_pos.append(p)
        seq_vel.append(v)
        seq_yaw.append(yaw)
        seq_yr.append(yr)
    vec_array("kPlantSeq5Pos", seq_pos)
    vec_array("kPlantSeq5Vel", seq_vel)
    double_array("kPlantSeq5Yaw", seq_yaw)
    double_array("kPlantSeq5YawRate", seq_yr)
    is_("kPlantSeq5Steps", 5)
    ds("kPlantSeq5CmdYawRate", cmd_yr)
    double_array("kPlantSeq5CmdVel", [cmd_v[0], cmd_v[1]])
    ds("kPlantInitYaw", yaw0)
    ds("kPlantInitYawRate", yr0)
    ds("kPlantInitVelX", v0[0])
    ds("kPlantInitVelY", v0[1])
    ds("kPlantInitPosX", p0[0])
    ds("kPlantInitPosY", p0[1])
    w()

    # ------------------------------------------------------------------
    # compute_leader_waypoint_cmd
    # ------------------------------------------------------------------
    w("// ---- compute_leader_waypoint_cmd ----")
    wps = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0]])
    double_array("kWaypoints", wps.reshape(-1))
    is_("kWaypointCount", wps.shape[0])
    leader_cases = [
        # 0: advance past a reached waypoint (loop)
        dict(pos=(1.0, 0.0), yaw=0.0, yaw_rate=0.0, wp_index=0, loop=True),
        # 1: yaw-rate slew limiting toward the active waypoint
        dict(pos=(0.0, 0.0), yaw=0.9, yaw_rate=0.0, wp_index=1, loop=True),
        # 2: non-loop finished at last waypoint
        dict(pos=(4.2, 4.0), yaw=1.2, yaw_rate=0.1, wp_index=2, loop=False),
        # 3: loop wrap-around from the last waypoint
        dict(pos=(3.5, 4.0), yaw=3.0, yaw_rate=0.0, wp_index=2, loop=True),
    ]
    for c, case in enumerate(leader_cases):
        pos = np.array(case["pos"])
        cmd_vel, cmd_yaw_rate, idx, finished = K.compute_leader_waypoint_cmd(
            pos, case["yaw"], case["yaw_rate"], wps, case["wp_index"],
            speed=1.0, yaw_rate_max=0.2, yaw_accel_max=0.3,
            acceptance_radius=1.5, loop=case["loop"], dt=0.02, k_yaw=1.5)
        is_(f"kLeader{c}_wpIndex", case["wp_index"])
        bs(f"kLeader{c}_loop", case["loop"])
        vec_array(f"kLeader{c}_pos", [pos])
        ds(f"kLeader{c}_yaw", case["yaw"])
        ds(f"kLeader{c}_yawRate", case["yaw_rate"])
        vec_array(f"kLeader{c}_vel", [cmd_vel])
        ds(f"kLeader{c}_cmdYawRate", cmd_yaw_rate)
        is_(f"kLeader{c}_outIndex", idx)
        bs(f"kLeader{c}_finished", finished)
    w()

    # ------------------------------------------------------------------
    # deterministic_unit_normal (several ID pairs)
    # ------------------------------------------------------------------
    w("// ---- deterministic_unit_normal ----")
    det_pairs = [(0, 1), (1, 0), (3, 7), (7, 3), (42, 42), (2, 100), (100, 2)]
    det_out = [A.deterministic_unit_normal(a, b_) for a, b_ in det_pairs]
    int_array("kDetNormalA", [p[0] for p in det_pairs])
    int_array("kDetNormalB", [p[1] for p in det_pairs])
    is_("kDetNormalCount", len(det_pairs))
    vec_array("kDetNormalOut", det_out)
    w()

    # ------------------------------------------------------------------
    # compute_attractive_force
    # ------------------------------------------------------------------
    w("// ---- compute_attractive_force ----")
    att_params0 = A.APFParams()
    att0 = A.compute_attractive_force(
        np.array([0.3, -0.2]), np.array([1.5, 0.9]),
        np.array([0.8, 0.3]), np.array([0.2, -0.1]), att_params0)
    vec_array("kAttr0Pos", [(0.3, -0.2)])
    vec_array("kAttr0SlotPos", [(1.5, 0.9)])
    vec_array("kAttr0SlotVel", [(0.8, 0.3)])
    vec_array("kAttr0SlotAccel", [(0.2, -0.1)])
    vec_array("kAttr0Out", [att0])
    att_params1 = A.APFParams(k_att=2.0, k_ff=0.5, tau=0.1)
    att1 = A.compute_attractive_force(
        np.array([-0.4, 0.6]), np.array([2.0, -1.0]),
        np.array([-0.3, 0.7]), np.array([0.5, 0.5]), att_params1)
    vec_array("kAttr1Pos", [(-0.4, 0.6)])
    vec_array("kAttr1SlotPos", [(2.0, -1.0)])
    vec_array("kAttr1SlotVel", [(-0.3, 0.7)])
    vec_array("kAttr1SlotAccel", [(0.5, 0.5)])
    vec_array("kAttr1Out", [att1])
    ds("kAttr1_k_att", att_params1.k_att)
    ds("kAttr1_k_ff", att_params1.k_ff)
    ds("kAttr1_tau", att_params1.tau)
    w()

    # ------------------------------------------------------------------
    # compute_repulsive_force
    # ------------------------------------------------------------------
    w("// ---- compute_repulsive_force ----")
    goal = np.array([1.0, 0.0])
    origin = np.array([0.0, 0.0])
    rep_params = A.APFParams()

    def rep_case(tag, threats, tangent_sides=None):
        rep, tan_, sides = A.compute_repulsive_force(
            0, origin, goal, threats, rep_params, tangent_sides or {})
        is_(f"{tag}_threatCount", len(threats))
        for k, t in enumerate(threats):
            emit_threat(f"{tag}_t{k}", t)
        is_(f"{tag}_presetSideCount", len(tangent_sides or {}))
        if tangent_sides:
            int_array(f"{tag}_presetSideKeys", sorted(tangent_sides))
            double_array(f"{tag}_presetSideVals",
                         [tangent_sides[k] for k in sorted(tangent_sides)])
        vec_array(f"{tag}_rep", [rep])
        vec_array(f"{tag}_tan", [tan_])
        emit_sides(tag, sides)

    # 0: obstacle far outside rho0 -> zero force, sides cleared
    rep_case("kRep0", [A.Threat(id=0, position=np.array([10.0, 0.0]),
                                velocity=np.array([0.0, 0.0]), radius=0.5,
                                is_obstacle=True)])
    # 1: obstacle inside rho0 (head-on, cross == 0 -> side = +1)
    rep_case("kRep1", [A.Threat(id=0, position=np.array([1.0, 0.0]),
                                velocity=np.array([0.0, 0.0]), radius=0.2,
                                is_obstacle=True)])
    # 2: symmetric head-on obstacle pair -> opposite tangential sides
    rep_case("kRep2", [
        A.Threat(id=0, position=np.array([1.0, 1.0]),
                 velocity=np.array([0.0, 0.0]), radius=0.0, is_obstacle=True),
        A.Threat(id=1, position=np.array([1.0, -1.0]),
                 velocity=np.array([0.0, 0.0]), radius=0.0, is_obstacle=True),
    ])
    # 3: neighbour UAV pair inside uav_d0
    rep_case("kRep3", [A.Threat(id=2, position=np.array([0.5, 0.0]),
                                velocity=np.array([0.0, 0.0]), radius=0.0,
                                is_obstacle=False)])
    # 4: pre-seeded tangent side must persist
    rep_case("kRep4", [A.Threat(id=0, position=np.array([1.0, 0.0]),
                                velocity=np.array([0.0, 0.0]), radius=0.2,
                                is_obstacle=True)],
             tangent_sides={0: -1.0})
    ds("kRepGoalX", goal[0])
    ds("kRepGoalY", goal[1])
    w()

    # ------------------------------------------------------------------
    # apply_closing_speed_barrier
    # ------------------------------------------------------------------
    w("// ---- apply_closing_speed_barrier ----")
    barrier_params = A.APFParams()

    def barrier_case(tag, vel_cmd, threats):
        out = A.apply_closing_speed_barrier(0, origin, np.array(vel_cmd),
                                            threats, barrier_params)
        vec_array(f"{tag}_velIn", [vel_cmd])
        is_(f"{tag}_threatCount", len(threats))
        for k, t in enumerate(threats):
            emit_threat(f"{tag}_t{k}", t)
        vec_array(f"{tag}_velOut", [out])

    # 0: closing on an obstacle -> projected away
    barrier_case("kBarrier0", (-1.0, 0.0),
                 [A.Threat(id=0, position=np.array([0.5, 0.0]),
                           velocity=np.array([0.0, 0.0]), radius=0.0,
                           is_obstacle=True)])
    # 1: neighbour UAV closing-speed constraint
    barrier_case("kBarrier1", (0.0, -1.0),
                 [A.Threat(id=1, position=np.array([1.0, 0.0]),
                           velocity=np.array([0.0, 0.0]), radius=0.0,
                           is_obstacle=False)])
    # 2: no threats -> passthrough
    barrier_case("kBarrier2", (0.7, -0.2), [])
    w()

    # ------------------------------------------------------------------
    # compute_follower_command
    # ------------------------------------------------------------------
    w("// ---- compute_follower_command ----")
    follower_base = dict(
        pos=(0.4, -0.3), yaw=0.1, prev_vel=(0.0, 0.0),
        slot_pos=(1.2, 0.5), slot_vel=(0.8, 0.3), slot_accel=(0.1, -0.05),
        leader_yaw=0.25,
    )
    # 0: obstacle-free
    emit_follower_case("kFollow0", dict(
        follower_base, self_id=0, threats=[],
        params=A.APFParams(), tangent_sides={}))
    # 1: with an obstacle threat
    emit_follower_case("kFollow1", dict(
        follower_base, self_id=0, prev_vel=(0.5, 0.2),
        threats=[A.Threat(id=0, position=np.array([1.0, 0.3]),
                          velocity=np.array([-0.5, 0.0]), radius=0.3,
                          is_obstacle=True)],
        params=A.APFParams(), tangent_sides={}))
    # 2: with a neighbour UAV and pre-seeded side map
    emit_follower_case("kFollow2", dict(
        follower_base, self_id=3, prev_vel=(1.0, -0.5),
        threats=[A.Threat(id=1, position=np.array([0.7, 0.0]),
                          velocity=np.array([0.2, 0.1]), radius=0.0,
                          is_obstacle=False)],
        params=A.APFParams(), tangent_sides={1: -1.0}))
    w()

    w("}  // namespace golden")
    w()

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_LINES))
    print(f"wrote {OUT_PATH} ({len(_LINES)} lines)")


if __name__ == "__main__":
    main()
