"""Unit tests for ROS-independent kinematics helpers."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swarm_formation.core.kinematics import (  # noqa: E402
    body_to_world_vel,
    compute_leader_waypoint_cmd,
    saturate_acceleration,
    saturate_velocity,
    step_first_order_plant,
    world_to_body_vel,
    wrap_angle,
)


# ---------------------------------------------------------------------------
# wrap_angle
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "angle",
    [-100.0, -5.0 * math.pi, -3.0 * math.pi / 2.0, -math.pi, -1.0, 0.0,
     0.5, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0, 2.0 * math.pi,
     5.0 * math.pi, 100.0],
)
def test_wrap_angle_in_range_and_equivalent(angle: float) -> None:
    wrapped = wrap_angle(angle)
    assert isinstance(wrapped, float)
    assert -math.pi <= wrapped <= math.pi
    # Same direction on the circle.
    assert math.isclose(math.cos(wrapped), math.cos(angle), abs_tol=1e-9)
    assert math.isclose(math.sin(wrapped), math.sin(angle), abs_tol=1e-9)
    # Idempotent and periodic.
    assert math.isclose(wrap_angle(wrapped), wrapped, abs_tol=1e-12)
    assert math.isclose(wrap_angle(angle + 2.0 * math.pi), wrapped, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# body <-> world velocity transforms
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("yaw", [0.0, math.pi / 2.0, -math.pi / 3.0, 2.7, -3.0])
def test_body_world_rotation_round_trip_2d(yaw: float) -> None:
    v_body = np.array([1.3, -0.7])
    v_world = body_to_world_vel(v_body, yaw)
    assert np.allclose(world_to_body_vel(v_world, yaw), v_body, atol=1e-12)
    assert np.isclose(np.linalg.norm(v_world), np.linalg.norm(v_body), atol=1e-12)
    # Rotation matrix definition.
    c, s = math.cos(yaw), math.sin(yaw)
    expected = np.array([c * v_body[0] - s * v_body[1], s * v_body[0] + c * v_body[1]])
    assert np.allclose(v_world, expected, atol=1e-12)


def test_body_world_rotation_90deg_and_3d() -> None:
    assert np.allclose(body_to_world_vel(np.array([1.0, 0.0]), math.pi / 2.0), [0.0, 1.0], atol=1e-12)
    assert np.allclose(world_to_body_vel(np.array([0.0, 1.0]), math.pi / 2.0), [1.0, 0.0], atol=1e-12)

    v3 = np.array([0.4, -0.9, 1.7])
    yaw = 0.73
    world = body_to_world_vel(v3, yaw)
    assert np.isclose(world[2], v3[2])
    assert np.allclose(world_to_body_vel(world, yaw), v3, atol=1e-12)


# ---------------------------------------------------------------------------
# velocity / acceleration saturation
# ---------------------------------------------------------------------------
def test_saturate_velocity_boundaries() -> None:
    v = np.array([3.0, 4.0])  # norm 5
    # Below, at and above the limit.
    assert np.allclose(saturate_velocity(0.5 * v, 5.0), 0.5 * v)
    assert np.allclose(saturate_velocity(v, 5.0), v)
    out = saturate_velocity(2.0 * v, 5.0)
    assert np.isclose(np.linalg.norm(out), 5.0)
    assert np.allclose(out, v)  # direction preserving
    # Zero vector and zero limit.
    assert np.allclose(saturate_velocity(np.zeros(2), 1.0), 0.0)
    assert np.allclose(saturate_velocity(v, 0.0), 0.0)
    # 3D vector preserves direction and z ratio.
    v3 = np.array([1.0, 2.0, 2.0])  # norm 3
    out3 = saturate_velocity(2.0 * v3, 3.0)
    assert np.allclose(out3, v3)
    assert np.isclose(np.linalg.norm(out3), 3.0)


def test_saturate_acceleration_boundaries() -> None:
    prev = np.array([1.0, 0.0])
    a_max, dt = 2.0, 0.05
    max_delta = a_max * dt  # 0.1
    # Within the delta-v budget.
    cmd_small = prev + np.array([0.06, 0.06])  # norm 0.0849 < 0.1
    assert np.allclose(saturate_acceleration(cmd_small, prev, a_max, dt), cmd_small)
    # Exactly on the boundary.
    cmd_edge = prev + np.array([0.1, 0.0])
    assert np.allclose(saturate_acceleration(cmd_edge, prev, a_max, dt), cmd_edge)
    # Beyond the boundary: direction preserving clamp of delta-v.
    cmd_big = prev + np.array([3.0, 4.0])  # delta norm 5
    out = saturate_acceleration(cmd_big, prev, a_max, dt)
    delta = out - prev
    assert np.isclose(np.linalg.norm(delta), max_delta)
    assert np.allclose(delta / np.linalg.norm(delta), np.array([0.6, 0.8]))
    # Degenerate budgets return the previous velocity.
    assert np.allclose(saturate_acceleration(cmd_big, prev, a_max, 0.0), prev)
    assert np.allclose(saturate_acceleration(cmd_big, prev, 0.0, dt), prev)


# ---------------------------------------------------------------------------
# first-order plant
# ---------------------------------------------------------------------------
def test_first_order_plant_analytical_single_step() -> None:
    dt = 0.02
    pos, vel, yaw, yr = step_first_order_plant(
        np.zeros(2), np.zeros(2), 0.0, 0.0,
        np.array([1.0, 0.0]), 0.0, dt,
        tau_v=0.25, tau_yaw=0.15, v_max=10.0, a_max=100.0, yaw_rate_max=10.0,
    )
    # a = (1 - 0)/0.25 = 4, v = 4*0.02 = 0.08, p = 0.08*0.02 = 0.0016.
    assert np.allclose(vel, [0.08, 0.0], atol=1e-12)
    assert np.allclose(pos, [0.0016, 0.0], atol=1e-12)
    assert yaw == 0.0 and yr == 0.0

    # Acceleration limit clamps a to 1.0.
    pos2, vel2, _, _ = step_first_order_plant(
        np.zeros(2), np.zeros(2), 0.0, 0.0,
        np.array([1.0, 0.0]), 0.0, dt,
        tau_v=0.25, a_max=1.0, v_max=10.0,
    )
    assert np.allclose(vel2, [0.02, 0.0], atol=1e-12)
    assert np.allclose(pos2, [0.0004, 0.0], atol=1e-12)

    # Yaw rate first-order step: yr = (0.1 / 0.15) * 0.02.
    _, _, yaw3, yr3 = step_first_order_plant(
        np.zeros(2), np.zeros(2), 0.0, 0.0,
        np.zeros(2), 0.1, dt, tau_yaw=0.15,
    )
    expected_yr = 0.1 / 0.15 * dt
    assert np.isclose(yr3, expected_yr, atol=1e-12)
    assert np.isclose(yaw3, expected_yr * dt, atol=1e-12)

    # 3D step keeps z dynamics independent of the yaw rotation.
    pos4, vel4, _, _ = step_first_order_plant(
        np.zeros(3), np.zeros(3), 0.0, 0.0,
        np.array([1.0, 0.0, 0.5]), 0.0, dt,
        tau_v=0.25, a_max=100.0, v_max=100.0,
    )
    assert np.allclose(vel4, [0.08, 0.0, 0.04], atol=1e-12)
    assert np.allclose(pos4, [0.0016, 0.0, 0.0008], atol=1e-12)


def test_first_order_plant_converges_under_constant_command() -> None:
    dt = 0.02
    tau_v, tau_yaw = 0.25, 0.15
    cmd = np.array([1.0, 0.5])
    cmd_yr = 0.15
    # Acceleration limit chosen non-binding here; it is tested separately.
    v_max, a_max, yr_max = 3.0, 100.0, 1.5
    pos = np.zeros(2)
    vel = np.zeros(2)
    yaw, yr = 0.0, 0.0
    T = 60.0
    steps = int(round(T / dt))
    prev_vel = vel.copy()
    prev_yr = yr
    for _ in range(steps):
        pos, vel, yaw, yr = step_first_order_plant(
            pos, vel, yaw, yr, cmd, cmd_yr, dt,
            tau_v=tau_v, tau_yaw=tau_yaw, v_max=v_max, a_max=a_max, yaw_rate_max=yr_max,
        )
        # Plant-level limits are never exceeded.
        assert np.linalg.norm(vel) <= v_max + 1e-9
        assert np.linalg.norm(vel - prev_vel) <= a_max * dt + 1e-9
        assert abs(yr) <= yr_max + 1e-9
        assert -math.pi <= yaw <= math.pi
        prev_vel = vel.copy()
        prev_yr = yr

    assert np.allclose(vel, cmd, atol=1e-5)
    assert np.isclose(yr, cmd_yr, atol=1e-5)
    # Exact discrete sum of the first-order step response.
    pos_scale = T - tau_v * (1.0 - dt / tau_v)
    assert np.allclose(pos, cmd * pos_scale, atol=1e-4)
    yaw_scale = T - tau_yaw * (1.0 - dt / tau_yaw)
    expected_yaw = wrap_angle(cmd_yr * yaw_scale)
    assert abs(wrap_angle(yaw - expected_yaw)) < 1e-4
    assert abs(yr - prev_yr) <= a_max * dt

    # 3D command, including z.
    pos3 = np.zeros(3)
    vel3 = np.zeros(3)
    cmd3 = np.array([0.0, 1.0, 0.5])
    for _ in range(steps):
        pos3, vel3, _, _ = step_first_order_plant(
            pos3, vel3, 0.0, 0.0, cmd3, 0.0, dt, tau_v=tau_v, v_max=v_max, a_max=a_max,
        )
    assert np.allclose(vel3, cmd3, atol=1e-5)
    assert np.allclose(pos3, cmd3 * (T - tau_v), atol=0.05)


def test_first_order_plant_speed_and_yaw_rate_saturation() -> None:
    dt = 0.02
    pos = np.zeros(2)
    vel = np.zeros(2)
    yaw, yr = 0.0, 0.0
    for _ in range(2000):
        pos, vel, yaw, yr = step_first_order_plant(
            pos, vel, yaw, yr, np.array([5.0, 0.0]), 10.0, dt,
            tau_v=0.25, tau_yaw=0.15, v_max=3.0, a_max=4.0, yaw_rate_max=1.5,
        )
    assert np.isclose(vel[0], 3.0, atol=1e-6)
    assert np.isclose(vel[1], 0.0, atol=1e-9)
    assert np.isclose(yr, 1.5, atol=1e-6)
    assert np.linalg.norm(vel) <= 3.0 + 1e-9


# ---------------------------------------------------------------------------
# leader waypoint follower
# ---------------------------------------------------------------------------
def _run_leader_simulation(
    waypoints: np.ndarray,
    loop: bool,
    max_time: float,
    dt: float = 0.02,
) -> dict:
    speed = 1.0
    yaw_rate_max = 0.2
    yaw_accel_max = 0.3
    acceptance = 1.5
    n = len(waypoints)

    pos = np.zeros(2)
    vel = np.zeros(2)
    yaw, yr = 0.0, 0.0
    idx = 0
    finished = False
    counts = np.zeros(n, dtype=int)
    reached_dist: list[float] = []
    max_cmd_yaw_rate = 0.0
    max_cmd_accel_delta = 0.0
    max_plant_accel_delta = 0.0
    finish_time: float | None = None
    wrapped = False
    finished_cmd_zero = True

    for step in range(int(round(max_time / dt))):
        old_idx = idx
        cmd_vel, cmd_yr, idx, finished = compute_leader_waypoint_cmd(
            pos, yaw, yr, waypoints, idx,
            speed=speed, yaw_rate_max=yaw_rate_max, yaw_accel_max=yaw_accel_max,
            acceptance_radius=acceptance, loop=loop, dt=dt, k_yaw=1.5,
        )
        max_cmd_yaw_rate = max(max_cmd_yaw_rate, abs(cmd_yr))
        max_cmd_accel_delta = max(max_cmd_accel_delta, abs(cmd_yr - yr))
        assert abs(cmd_yr) <= yaw_rate_max + 1e-9
        assert abs(cmd_yr - yr) <= yaw_accel_max * dt + 1e-9
        assert 0 <= idx < n

        if idx != old_idx:
            counts[old_idx] += 1
            reached_dist.append(float(np.linalg.norm(pos - waypoints[old_idx])))
            if loop and old_idx == n - 1 and idx == 0:
                wrapped = True
        if finished and finish_time is None:
            finish_time = step * dt
            # Last waypoint reached: position is within the acceptance radius.
            reached_dist.append(float(np.linalg.norm(pos - waypoints[-1])))
            counts[-1] += 1

        if finished:
            # The achieved velocity command must stop the leader.
            finished_cmd_zero = finished_cmd_zero and bool(np.allclose(cmd_vel, 0.0))
        else:
            expected_vel = speed * np.array([math.cos(yaw), math.sin(yaw)])
            assert np.allclose(cmd_vel, expected_vel, atol=1e-12)

        prev_yr = yr
        pos, vel, yaw, yr = step_first_order_plant(
            pos, vel, yaw, yr, cmd_vel, cmd_yr, dt,
            tau_v=0.25, tau_yaw=0.15, v_max=3.0, a_max=4.0, yaw_rate_max=1.5,
        )
        max_plant_accel_delta = max(max_plant_accel_delta, abs(yr - prev_yr))
        assert abs(yr) <= yaw_rate_max + 1e-9
        assert abs(yr - prev_yr) <= yaw_accel_max * dt + 1e-9

    return {
        "pos": pos,
        "yaw": yaw,
        "yr": yr,
        "idx": idx,
        "finished": finished,
        "finish_time": finish_time,
        "counts": counts,
        "reached_dist": reached_dist,
        "max_cmd_yaw_rate": max_cmd_yaw_rate,
        "max_cmd_accel_delta": max_cmd_accel_delta,
        "max_plant_accel_delta": max_plant_accel_delta,
        "wrapped": wrapped,
        "finished_cmd_zero": finished_cmd_zero,
    }


def test_leader_waypoint_follower_oneshot_passes_all_waypoints() -> None:
    waypoints = np.array([[30.0, 0.0], [30.0, 30.0], [0.0, 30.0], [0.0, 0.0]])
    dt = 0.02
    acceptance = 1.5
    yaw_accel_max = 0.3
    sim = _run_leader_simulation(waypoints, loop=False, max_time=200.0, dt=dt)

    assert sim["finished"] is True
    assert sim["finish_time"] is not None and sim["finish_time"] < 180.0
    assert sim["idx"] == len(waypoints) - 1
    assert np.all(sim["counts"] >= 1)
    assert all(d < acceptance for d in sim["reached_dist"])
    assert sim["max_cmd_yaw_rate"] <= 0.2 + 1e-9
    assert sim["max_cmd_accel_delta"] <= yaw_accel_max * dt + 1e-9
    assert sim["max_plant_accel_delta"] <= yaw_accel_max * dt + 1e-9
    assert sim["finished_cmd_zero"]
    assert np.isclose(sim["yr"], 0.0, atol=1e-6)


def test_leader_waypoint_follower_loop_cycles_forever() -> None:
    waypoints = np.array([[30.0, 0.0], [30.0, 30.0], [0.0, 30.0], [0.0, 0.0]])
    dt = 0.02
    acceptance = 1.5
    yaw_accel_max = 0.3
    sim = _run_leader_simulation(waypoints, loop=True, max_time=260.0, dt=dt)

    assert sim["finished"] is False
    assert sim["wrapped"] is True
    assert np.all(sim["counts"] >= 1)
    assert sim["counts"][0] >= 2  # cycled through the loop again
    assert all(d < acceptance for d in sim["reached_dist"])
    assert sim["max_cmd_yaw_rate"] <= 0.2 + 1e-9
    assert sim["max_cmd_accel_delta"] <= yaw_accel_max * dt + 1e-9
    assert sim["max_plant_accel_delta"] <= yaw_accel_max * dt + 1e-9


def test_leader_waypoint_follower_edge_cases() -> None:
    # Starting on the active waypoint advances immediately.
    wps = np.array([[0.0, 0.0], [10.0, 0.0]])
    cmd_vel, cmd_yr, idx, finished = compute_leader_waypoint_cmd(
        np.zeros(2), 0.0, 0.0, wps, 0, acceptance_radius=1.5, loop=True, dt=0.02,
    )
    assert idx == 1 and not finished
    assert np.allclose(cmd_vel, [1.0, 0.0])

    # At the last waypoint with loop=False: finished and zero velocity.
    cmd_vel, cmd_yr, idx, finished = compute_leader_waypoint_cmd(
        np.array([10.0, 0.0]), 0.0, 0.0, wps, 1, acceptance_radius=1.5, loop=False, dt=0.02,
    )
    assert finished is True and idx == 1
    assert np.allclose(cmd_vel, 0.0)
    assert cmd_yr == 0.0

    # Empty waypoint list is handled gracefully.
    cmd_vel, cmd_yr, _, finished = compute_leader_waypoint_cmd(
        np.zeros(2), 0.0, 0.0, np.zeros((0, 2)), 0,
    )
    assert finished is True
    assert np.allclose(cmd_vel, 0.0) and cmd_yr == 0.0
