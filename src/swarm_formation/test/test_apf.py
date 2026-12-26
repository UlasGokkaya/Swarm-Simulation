"""Unit tests for the ROS-independent APF follower controller."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swarm_formation.core.apf import (  # noqa: E402
    APFParams,
    Threat,
    apply_closing_speed_barrier,
    compute_attractive_force,
    compute_follower_command,
    compute_repulsive_force,
    deterministic_unit_normal,
    extrapolate_threat,
)
from swarm_formation.core.kinematics import (  # noqa: E402
    compute_leader_waypoint_cmd,
    step_first_order_plant,
)


# ---------------------------------------------------------------------------
# Attractive force / obstacle-free behaviour
# ---------------------------------------------------------------------------
def test_attractive_force_formula() -> None:
    params = APFParams()
    pos = np.array([1.0, -2.0])
    slot_pos = np.array([4.0, 2.0])
    slot_vel = np.array([0.5, -0.25])
    slot_accel = np.array([0.2, 0.1])

    force = compute_attractive_force(pos, slot_pos, slot_vel, slot_accel, params)
    expected = (
        params.k_ff * slot_vel
        + params.k_att * (slot_pos - pos)
        + params.tau * slot_accel
    )
    assert np.allclose(force, expected, atol=1e-12)

    custom = APFParams(k_att=2.5, k_ff=0.5, tau=0.4)
    force_c = compute_attractive_force(pos, slot_pos, slot_vel, slot_accel, custom)
    expected_c = 0.5 * slot_vel + 2.5 * (slot_pos - pos) + 0.4 * slot_accel
    assert np.allclose(force_c, expected_c, atol=1e-12)


def test_obstacle_free_follower_command_is_pure_attractive() -> None:
    params = APFParams()
    pos = np.array([0.0, 0.0])
    slot_pos = np.array([0.5, 0.2])
    slot_vel = np.array([0.0, 0.0])
    slot_accel = np.array([0.0, 0.0])
    attractive = compute_attractive_force(pos, slot_pos, slot_vel, slot_accel, params)
    prev_vel_cmd = attractive.copy()  # no acceleration saturation delta

    vel_cmd, yaw_rate_cmd, sides, debug = compute_follower_command(
        1, pos, 0.0, prev_vel_cmd, slot_pos, slot_vel, slot_accel, 0.0,
        [], params, None,
    )

    expected = params.k_att * (slot_pos - pos) + params.k_ff * slot_vel + params.tau * slot_accel
    assert np.allclose(attractive, expected, atol=1e-12)
    assert np.allclose(debug["attractive"], expected, atol=1e-12)
    assert np.allclose(debug["repulsive"], 0.0)
    assert np.allclose(debug["tangential"], 0.0)
    assert np.allclose(debug["total"], expected, atol=1e-12)
    assert set(debug.keys()) == {"attractive", "repulsive", "tangential", "total"}
    assert np.linalg.norm(expected) < params.v_max
    assert np.allclose(vel_cmd, expected, atol=1e-12)
    assert yaw_rate_cmd == 0.0
    assert sides == {}


# ---------------------------------------------------------------------------
# Repulsive force gating at rho0
# ---------------------------------------------------------------------------
def test_repulsion_is_strictly_zero_at_and_beyond_rho0() -> None:
    params = APFParams()
    pos = np.zeros(2)
    goal_dir = np.array([1.0, 0.0])

    # Obstacle: surface distance d = center distance - radius.
    obs_at_edge = Threat(7, np.array([3.5, 0.0]), np.zeros(2), radius=0.5, is_obstacle=True)
    # 3.5 - 0.5 == obs_d0 == 3.0 exactly.
    rep, tan, sides = compute_repulsive_force(
        1, pos, goal_dir, [obs_at_edge], params, {7: 1.0},
    )
    assert np.all(rep == 0.0)
    assert np.all(tan == 0.0)
    assert sides == {}  # latched side cleared at d >= d0

    obs_beyond = Threat(7, np.array([5.0, 0.0]), np.zeros(2), radius=0.5, is_obstacle=True)
    rep, tan, sides = compute_repulsive_force(1, pos, goal_dir, [obs_beyond], params)
    assert np.all(rep == 0.0) and np.all(tan == 0.0)

    # UAV: center distance compared with uav_d0.
    uav_at_edge = Threat(3, np.array([params.uav_d0, 0.0]), np.zeros(2), radius=0.0, is_obstacle=False)
    rep, tan, sides = compute_repulsive_force(1, pos, goal_dir, [uav_at_edge], params)
    assert np.all(rep == 0.0) and np.all(tan == 0.0)

    uav_beyond = Threat(3, np.array([2.5, 0.0]), np.zeros(2), radius=0.0, is_obstacle=False)
    rep, tan, sides = compute_repulsive_force(1, pos, goal_dir, [uav_beyond], params)
    assert np.all(rep == 0.0) and np.all(tan == 0.0)

    # Just inside the range: repulsion is non-zero and points away from the threat.
    obs_inside = Threat(7, np.array([3.0, 0.0]), np.zeros(2), radius=0.5, is_obstacle=True)
    rep, tan, sides = compute_repulsive_force(1, pos, goal_dir, [obs_inside], params)
    assert np.linalg.norm(rep) > 0.0
    assert rep[0] < 0.0 and abs(rep[1]) < 1e-12
    assert np.linalg.norm(rep) <= params.rep_cap + 1e-12

    uav_inside = Threat(3, np.array([1.7, 0.0]), np.zeros(2), radius=0.0, is_obstacle=False)
    rep_u, _, _ = compute_repulsive_force(1, pos, goal_dir, [uav_inside], params)
    assert rep_u[0] < 0.0 and abs(rep_u[1]) < 1e-12


# ---------------------------------------------------------------------------
# Head-on obstacle deadlock escape and tangential latching
# ---------------------------------------------------------------------------
def test_head_on_obstacle_tangential_force_and_latching() -> None:
    params = APFParams()
    pos = np.zeros(2)
    obs = Threat(10, np.array([2.0, 0.0]), np.zeros(2), radius=0.5, is_obstacle=True)
    goal_dir = np.array([1.0, 0.0])

    rep, tan, sides = compute_repulsive_force(1, pos, goal_dir, [obs], params)
    n = (pos - obs.position) / np.linalg.norm(pos - obs.position)
    assert np.allclose(n, [-1.0, 0.0])
    assert sides[obs.id] == 1.0  # symmetric tie resolves to +1
    assert np.linalg.norm(tan) > 0.0
    d = np.linalg.norm(pos - obs.position) - obs.radius
    mag = params.obs_k_rep * (1.0 / d - 1.0 / params.obs_d0) / (d * d)
    assert np.allclose(rep, [-mag, 0.0], atol=1e-12)
    assert np.allclose(tan, [0.0, -min(1.0, mag / params.obs_k_rep)], atol=1e-12)
    assert abs(float(np.dot(tan, n))) < 1e-12  # 90-degree rotated from n
    assert tan[1] < 0.0  # perp(n) = 0, -1 for the +1 side
    assert rep[0] < 0.0 and abs(rep[1]) < 1e-12  # symmetric head-on repulsion

    # Second call with a goal direction that would prefer the opposite side:
    # the latched +1 side must win until the threat leaves d0.
    tilted_goal = np.array([1.0, 0.4])
    tilted_goal = tilted_goal / np.linalg.norm(tilted_goal)
    rep2, tan2, sides2 = compute_repulsive_force(1, pos, tilted_goal, [obs], params, sides)
    assert sides2[obs.id] == 1.0
    assert tan2[1] < 0.0
    assert np.allclose(rep2, rep)

    # Outside d0 the latch is cleared.
    far_pos = np.array([0.0, 5.0])
    _, _, sides3 = compute_repulsive_force(1, far_pos, goal_dir, [obs], params, sides2)
    assert sides3 == {}


def test_head_on_obstacle_deadlock_escaped_in_closed_loop() -> None:
    params = APFParams()
    dt = params.dt
    pos = np.zeros(2)
    vel = np.zeros(2)
    yaw, yr = 0.0, 0.0
    prev_cmd = np.zeros(2)
    sides: dict[int, float] = {}
    slot_pos = np.array([8.0, 0.0])
    obs = Threat(10, np.array([2.5, 0.0]), np.zeros(2), radius=0.5, is_obstacle=True)

    min_clearance = float("inf")
    max_lateral = 0.0
    saw_tangential = False
    for _ in range(1500):  # 30 s
        vel_cmd, yaw_rate_cmd, sides, debug = compute_follower_command(
            1, pos, yaw, prev_cmd, slot_pos, np.zeros(2), np.zeros(2), 0.0,
            [obs], params, sides,
        )
        prev_cmd = vel_cmd
        if np.linalg.norm(debug["tangential"]) > 0.05:
            saw_tangential = True
        pos, vel, yaw, yr = step_first_order_plant(
            pos, vel, yaw, yr, vel_cmd, yaw_rate_cmd, dt,
        )
        clearance = float(np.linalg.norm(pos - obs.position) - obs.radius)
        min_clearance = min(min_clearance, clearance)
        max_lateral = max(max_lateral, abs(float(pos[1])))

    assert saw_tangential
    assert max_lateral > 0.3  # broke the symmetric deadlock by moving sideways
    assert min_clearance > 0.5  # avoided the obstacle
    assert np.linalg.norm(pos - slot_pos) < 0.2  # eventually reached the goal
    assert sides == {}


# ---------------------------------------------------------------------------
# Coincident points and deterministic normals
# ---------------------------------------------------------------------------
def test_deterministic_unit_normal_is_anti_symmetric() -> None:
    for a, b in [(1, 2), (3, 7), (10, 2), (0, 5), (42, 3)]:
        n_ab = deterministic_unit_normal(a, b)
        n_ba = deterministic_unit_normal(b, a)
        assert n_ab.shape == (2,)
        assert np.isclose(np.linalg.norm(n_ab), 1.0, atol=1e-12)
        assert np.allclose(n_ab, -n_ba, atol=1e-12)
        assert np.allclose(n_ab, deterministic_unit_normal(a, b), atol=0.0)
        assert np.isclose(np.linalg.norm(deterministic_unit_normal(a, a)), 1.0)


def test_coincident_threat_uses_deterministic_normal() -> None:
    params = APFParams()
    pos = np.zeros(2)
    goal_dir = np.array([1.0, 0.0])

    obs_a = Threat(2, np.zeros(2), np.zeros(2), radius=0.0, is_obstacle=False)
    rep_ab, _, sides_ab = compute_repulsive_force(1, pos, goal_dir, [obs_a], params)
    n_ab = deterministic_unit_normal(1, 2)
    assert np.all(np.isfinite(rep_ab))
    assert np.isclose(np.linalg.norm(rep_ab), params.rep_cap, atol=1e-9)
    assert np.allclose(rep_ab / np.linalg.norm(rep_ab), n_ab, atol=1e-9)

    # Swapping the roles reverses the repulsive push.
    obs_b = Threat(1, np.zeros(2), np.zeros(2), radius=0.0, is_obstacle=False)
    rep_ba, _, _ = compute_repulsive_force(2, pos, goal_dir, [obs_b], params)
    assert np.allclose(rep_ba, -rep_ab, atol=1e-9)

    # Coincident circle obstacle: surface distance floors at dist_floor.
    obstacle = Threat(9, np.zeros(2), np.zeros(2), radius=0.5, is_obstacle=True)
    rep_obs, _, _ = compute_repulsive_force(1, pos, goal_dir, [obstacle], params)
    n_obs = deterministic_unit_normal(1, 9)
    assert np.all(np.isfinite(rep_obs))
    assert np.isclose(np.linalg.norm(rep_obs), params.rep_cap, atol=1e-9)
    assert np.allclose(rep_obs / np.linalg.norm(rep_obs), n_obs, atol=1e-9)


# ---------------------------------------------------------------------------
# Non-finite guard
# ---------------------------------------------------------------------------
def test_non_finite_inputs_return_zero_command() -> None:
    params = APFParams()
    pos = np.zeros(2)
    slot_pos = np.array([2.0, 0.0])
    prev = np.zeros(2)
    threats = [Threat(2, np.array([1.0, 1.0]), np.zeros(2), 0.0, False)]

    bad_cases = [
        dict(pos=np.array([np.nan, 0.0])),
        dict(slot_pos=np.array([np.inf, 0.0])),
        dict(prev_vel_cmd=np.array([np.nan, 0.0])),
        dict(slot_vel=np.array([0.0, np.nan])),
        dict(slot_accel=np.array([np.nan, 0.0])),
        dict(yaw=float("nan")),
        dict(leader_yaw=float("nan")),
        dict(threats=[Threat(2, np.array([np.nan, 0.0]), np.zeros(2), 0.0, False)]),
    ]
    for override in bad_cases:
        kwargs = dict(
            pos=pos,
            slot_pos=slot_pos,
            prev_vel_cmd=prev,
            slot_vel=np.zeros(2),
            slot_accel=np.zeros(2),
            yaw=0.0,
            leader_yaw=0.0,
            threats=threats,
        )
        kwargs.update(override)
        with np.errstate(all="ignore"):
            vel_cmd, yaw_rate_cmd, sides, debug = compute_follower_command(
                1,
                kwargs["pos"], kwargs["yaw"], kwargs["prev_vel_cmd"],
                kwargs["slot_pos"], kwargs["slot_vel"], kwargs["slot_accel"],
                kwargs["leader_yaw"], kwargs["threats"], params, None,
            )
        assert np.all(vel_cmd == 0.0), override
        assert yaw_rate_cmd == 0.0, override
        assert isinstance(sides, dict)
        assert set(debug.keys()) == {"attractive", "repulsive", "tangential", "total"}


# ---------------------------------------------------------------------------
# Threat extrapolation cap
# ---------------------------------------------------------------------------
def test_extrapolate_threat_cap_and_stale_neighbour() -> None:
    uav = Threat(5, np.array([1.0, 2.0]), np.array([0.5, -1.0]), radius=0.0, is_obstacle=False)
    orig_pos = uav.position.copy()
    orig_vel = uav.velocity.copy()

    same = extrapolate_threat(uav, 0.0, max_extrap_dt=0.1)
    assert np.allclose(same.position, [1.0, 2.0])
    assert np.allclose(same.velocity, [0.5, -1.0])
    assert same.id == 5 and not same.is_obstacle

    # Negative age is clamped to zero.
    neg = extrapolate_threat(uav, -0.5, max_extrap_dt=0.1)
    assert np.allclose(neg.position, [1.0, 2.0])
    assert np.allclose(neg.velocity, [0.5, -1.0])

    # Within the cap: position advances, velocity is retained.
    inside = extrapolate_threat(uav, 0.05, max_extrap_dt=0.1)
    assert np.allclose(inside.position, np.array([1.0, 2.0]) + 0.05 * np.array([0.5, -1.0]))
    assert np.allclose(inside.velocity, [0.5, -1.0])

    # Stale neighbour UAV: position is capped, velocity zeroed.
    stale = extrapolate_threat(uav, 5.0, max_extrap_dt=0.1)
    assert np.allclose(stale.position, np.array([1.0, 2.0]) + 0.1 * np.array([0.5, -1.0]))
    assert np.allclose(stale.velocity, 0.0)
    assert stale.id == 5 and stale.radius == 0.0 and not stale.is_obstacle

    # Custom cap.
    custom = extrapolate_threat(uav, 0.5, max_extrap_dt=0.03)
    assert np.allclose(custom.position, np.array([1.0, 2.0]) + 0.03 * np.array([0.5, -1.0]))
    assert np.allclose(custom.velocity, 0.0)

    # Stale obstacle keeps its velocity (only position is capped).
    obs = Threat(7, np.array([0.0, 0.0]), np.array([1.0, 0.0]), radius=0.5, is_obstacle=True)
    stale_obs = extrapolate_threat(obs, 5.0, max_extrap_dt=0.1)
    assert np.allclose(stale_obs.position, [0.1, 0.0])
    assert np.allclose(stale_obs.velocity, [1.0, 0.0])
    assert stale_obs.id == 7 and stale_obs.radius == 0.5 and stale_obs.is_obstacle

    # Inputs are not mutated.
    assert np.allclose(uav.position, orig_pos)
    assert np.allclose(uav.velocity, orig_vel)


# ---------------------------------------------------------------------------
# Closing-speed barrier
# ---------------------------------------------------------------------------
def test_closing_speed_barrier_static_moving_and_uav() -> None:
    params = APFParams()
    pos = np.zeros(2)

    # Static obstacle at (1.5, 0), r=0.5 => d=1.0, lower = -(1.0 - 0.8) = -0.2.
    obs = Threat(10, np.array([1.5, 0.0]), np.zeros(2), radius=0.5, is_obstacle=True)
    out = apply_closing_speed_barrier(1, pos, np.array([1.0, 0.0]), [obs], params)
    n = np.array([-1.0, 0.0])
    assert np.allclose(out, [0.2, 0.0], atol=1e-12)
    assert float(np.dot(n, out)) >= -0.2 - 1e-12
    assert np.linalg.norm(out) <= params.v_max + 1e-12

    # Moving away is left untouched.
    away = apply_closing_speed_barrier(1, pos, np.array([-1.0, 0.0]), [obs], params)
    assert np.allclose(away, [-1.0, 0.0])

    # Moving obstacle: d=0.5, lower=0.3, v_threat=(-0.5, 0).
    moving_obs = Threat(10, np.array([1.0, 0.0]), np.array([-0.5, 0.0]), radius=0.5, is_obstacle=True)
    out_m = apply_closing_speed_barrier(1, pos, np.zeros(2), [moving_obs], params)
    lower_m = -params.barrier_alpha * (0.5 - params.obs_barrier_margin)
    assert np.allclose(out_m, [-0.8, 0.0], atol=1e-12)
    assert float(np.dot(n, out_m - moving_obs.velocity)) >= lower_m - 1e-12

    # UAV neighbour: center distance 1.8 < barrier_range, margin 1.3, lower=-0.5.
    uav = Threat(3, np.array([1.8, 0.0]), np.zeros(2), radius=0.0, is_obstacle=False)
    out_u = apply_closing_speed_barrier(1, pos, np.array([1.0, 0.0]), [uav], params)
    lower_u = -params.barrier_alpha * (1.8 - params.uav_barrier_margin)
    assert np.allclose(out_u, [0.5, 0.0], atol=1e-12)
    assert float(np.dot(n, out_u)) >= lower_u - 1e-12

    # Inactive beyond barrier_range.
    far = Threat(11, np.array([10.0, 0.0]), np.zeros(2), radius=0.5, is_obstacle=True)
    untouched = apply_closing_speed_barrier(1, pos, np.array([1.0, 0.0]), [far], params)
    assert np.allclose(untouched, [1.0, 0.0])


def test_closing_speed_barrier_caps_speed_and_iterates() -> None:
    params = APFParams()
    pos = np.zeros(2)

    # Constructed so the unclamped projection would exceed v_max.
    n = np.array([-1.0 / 6.0, math.sqrt(35.0) / 6.0])
    surface_d = 0.2
    radius = 0.5
    dist_center = surface_d + radius
    threat_pos = pos - n * dist_center
    obs = Threat(10, threat_pos, np.zeros(2), radius=radius, is_obstacle=True)

    out = apply_closing_speed_barrier(1, pos, np.array([params.v_max, 0.0]), [obs], params)
    lower = -params.barrier_alpha * (surface_d - params.obs_barrier_margin)
    assert np.linalg.norm(out) <= params.v_max + 1e-9
    assert float(np.dot(n, out)) >= lower - 1e-6

    # Multiple simultaneous threats: all active constraints are satisfied.
    threats = [
        Threat(20, np.array([0.9, 0.2]), np.zeros(2), radius=0.2, is_obstacle=True),
        Threat(21, np.array([1.2, -0.8]), np.zeros(2), radius=0.2, is_obstacle=True),
    ]
    out_multi = apply_closing_speed_barrier(1, pos, np.array([2.0, 0.0]), threats, params)
    assert np.linalg.norm(out_multi) <= params.v_max + 1e-9
    for th in threats:
        delta = pos - th.position
        dist = float(np.linalg.norm(delta))
        dd = dist - th.radius
        nn = delta / dist
        low = -params.barrier_alpha * (dd - params.obs_barrier_margin)
        assert float(np.dot(nn, out_multi - th.velocity)) >= low - 1e-6


# ---------------------------------------------------------------------------
# Headless 20 s closed-loop simulation
# ---------------------------------------------------------------------------
def _run_closed_loop(with_obstacles: bool, duration: float = 20.0) -> dict:
    params = APFParams()
    dt = params.dt
    n_steps = int(round(duration / dt))

    spacing = 2.0
    half_angle = math.radians(60.0) / 2.0
    offsets = [
        (-spacing, spacing * math.tan(half_angle)),
        (-spacing, -spacing * math.tan(half_angle)),
        (-2.0 * spacing, 2.0 * spacing * math.tan(half_angle)),
        (-2.0 * spacing, -2.0 * spacing * math.tan(half_angle)),
    ]
    initial_errors = [
        np.array([0.6, 0.6]),
        np.array([-0.6, 0.6]),
        np.array([0.6, -0.6]),
        np.array([-0.6, -0.6]),
    ]

    def rot(yaw: float) -> np.ndarray:
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([[c, -s], [s, c]])

    waypoints = np.array([[40.0, 0.0]])
    leader = {
        "pos": np.zeros(2),
        "vel": np.zeros(2),
        "yaw": 0.0,
        "yr": 0.0,
        "wp": 0,
    }
    followers = []
    for k, offset in enumerate(offsets):
        followers.append(
            {
                "id": k + 1,
                "pos": np.array(offset) + initial_errors[k],
                "vel": np.zeros(2),
                "yaw": 0.0,
                "yr": 0.0,
                "prev_cmd": np.zeros(2),
                "sides": {},
            }
        )
    prev_slot_vels = [np.zeros(2) for _ in range(4)]

    rms_history: list[float] = []
    min_obs_clearance = float("inf")
    min_uav_distance = float("inf")

    for step in range(n_steps):
        t = step * dt

        # Leader: straight route along +x at ~1 m/s.
        cmd_v, cmd_yr, leader["wp"], _ = compute_leader_waypoint_cmd(
            leader["pos"], leader["yaw"], leader["yr"], waypoints, leader["wp"],
            speed=1.0, yaw_rate_max=0.2, yaw_accel_max=0.3,
            acceptance_radius=1.5, loop=False, dt=dt,
        )
        leader["pos"], leader["vel"], leader["yaw"], leader["yr"] = step_first_order_plant(
            leader["pos"], leader["vel"], leader["yaw"], leader["yr"],
            cmd_v, cmd_yr, dt, tau_v=0.25, tau_yaw=0.15, v_max=3.0, a_max=4.0,
        )

        obstacles: list[Threat] = []
        if with_obstacles:
            # Two dynamic obstacles cross the V formation behind the leader,
            # sweeping upward/downward through the follower wing positions at
            # x = 8 around t = 12 s (direct interception if no avoidance).
            x_cross = 8.0
            vy = 1.0
            y0 = offsets[2][1] - vy * (x_cross + 4.25)
            obstacles.append(
                Threat(100, np.array([x_cross, y0 + vy * t]), np.array([0.0, vy]), 0.5, True)
            )
            obstacles.append(
                Threat(101, np.array([x_cross, -y0 - vy * t]), np.array([0.0, -vy]), 0.5, True)
            )

        base_threats = list(obstacles) + [
            Threat(f["id"], f["pos"].copy(), f["vel"].copy(), 0.0, False) for f in followers
        ]

        # Formation slots in world frame.
        R = rot(leader["yaw"])
        slot_positions = []
        slot_velocities = []
        slot_accels = []
        for k, offset in enumerate(offsets):
            offset_world = R @ np.array(offset)
            slot_positions.append(leader["pos"] + offset_world)
            slot_vel = leader["vel"] + leader["yr"] * np.array([-offset_world[1], offset_world[0]])
            slot_velocities.append(slot_vel)
            slot_accels.append((slot_vel - prev_slot_vels[k]) / dt)
            prev_slot_vels[k] = slot_vel

        new_states = []
        for k, follower in enumerate(followers):
            threats = [th for th in base_threats if th.id != follower["id"]]
            vel_cmd, yr_cmd, sides, _ = compute_follower_command(
                follower["id"], follower["pos"], follower["yaw"], follower["prev_cmd"],
                slot_positions[k], slot_velocities[k], slot_accels[k], leader["yaw"],
                threats, params, follower["sides"],
            )
            follower["sides"] = sides
            follower["prev_cmd"] = vel_cmd
            new_states.append(
                step_first_order_plant(
                    follower["pos"], follower["vel"], follower["yaw"], follower["yr"],
                    vel_cmd, yr_cmd, dt, tau_v=0.25, tau_yaw=0.15,
                    v_max=3.0, a_max=4.0, yaw_rate_max=1.5,
                )
            )
        for follower, new_state in zip(followers, new_states):
            follower["pos"], follower["vel"], follower["yaw"], follower["yr"] = new_state

        squared_errors = [
            float(np.sum((followers[k]["pos"] - slot_positions[k]) ** 2)) for k in range(4)
        ]
        rms_history.append(math.sqrt(sum(squared_errors) / len(squared_errors)))

        if obstacles:
            for ob in obstacles:
                for follower in followers:
                    clearance = float(np.linalg.norm(follower["pos"] - ob.position)) - ob.radius
                    min_obs_clearance = min(min_obs_clearance, clearance)

        all_positions = [leader["pos"]] + [f["pos"] for f in followers]
        for i in range(len(all_positions)):
            for j in range(i + 1, len(all_positions)):
                dist = float(np.linalg.norm(all_positions[i] - all_positions[j]))
                min_uav_distance = min(min_uav_distance, dist)

    settle_time = 0.0
    for i in range(len(rms_history) - 1, -1, -1):
        if rms_history[i] >= 0.3:
            settle_time = (i + 1) * dt
            break
    tail_start = int(round(10.0 / dt))
    tail_rms = math.sqrt(
        sum(r * r for r in rms_history[tail_start:]) / max(len(rms_history[tail_start:]), 1)
    )
    return {
        "rms_history": rms_history,
        "settle_time": settle_time,
        "tail_rms": tail_rms,
        "min_obs_clearance": min_obs_clearance,
        "min_uav_distance": min_uav_distance,
        "leader_distance": float(np.linalg.norm(leader["pos"])),
    }


def test_headless_20s_closed_loop_simulation() -> None:
    # Phase 1: obstacle-free settling and formation tracking.
    no_obs = _run_closed_loop(with_obstacles=False)
    assert no_obs["leader_distance"] > 15.0  # leader really flew for 20 s
    assert no_obs["settle_time"] < 10.0
    assert no_obs["tail_rms"] < 0.3
    assert no_obs["rms_history"][-1] < 0.3
    assert no_obs["min_uav_distance"] > 1.0

    # Phase 2: dynamic obstacles crossing the followers.
    with_obs = _run_closed_loop(with_obstacles=True)
    assert with_obs["min_obs_clearance"] > 0.5
    assert with_obs["min_obs_clearance"] < APFParams().obs_d0  # avoidance truly engaged
    assert with_obs["min_uav_distance"] > 1.0
