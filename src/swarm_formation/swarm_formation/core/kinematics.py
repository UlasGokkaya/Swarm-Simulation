"""ROS-independent kinematic helpers (pure Python + NumPy).

Covers angle wrapping, body/world frame velocity transforms, direction-
preserving velocity/acceleration saturation, a first-order velocity/yaw-rate
plant and a smooth leader waypoint follower.
"""
from __future__ import annotations

import math

import numpy as np

_TWO_PI = 2.0 * math.pi


def wrap_angle(angle: float) -> float:
    """Wrap an angle in radians into [-pi, pi]."""
    wrapped = (float(angle) + math.pi) % _TWO_PI - math.pi
    return float(wrapped)


def body_to_world_vel(vel_body: np.ndarray, yaw: float) -> np.ndarray:
    """Rotate a body-frame velocity (2D or 3D) into the world frame."""
    v = np.asarray(vel_body, dtype=float)
    out = v.copy()
    c = math.cos(float(yaw))
    s = math.sin(float(yaw))
    out[0] = c * v[0] - s * v[1]
    out[1] = s * v[0] + c * v[1]
    return out


def world_to_body_vel(vel_world: np.ndarray, yaw: float) -> np.ndarray:
    """Rotate a world-frame velocity (2D or 3D) into the body frame."""
    v = np.asarray(vel_world, dtype=float)
    out = v.copy()
    c = math.cos(float(yaw))
    s = math.sin(float(yaw))
    out[0] = c * v[0] + s * v[1]
    out[1] = -s * v[0] + c * v[1]
    return out


def saturate_velocity(vel: np.ndarray, v_max: float) -> np.ndarray:
    """Clamp the norm of ``vel`` to ``v_max`` while preserving direction."""
    v = np.asarray(vel, dtype=float)
    limit = max(float(v_max), 0.0)
    norm = float(np.linalg.norm(v))
    if norm <= limit or norm == 0.0:
        return v.copy()
    return v * (limit / norm)


def saturate_acceleration(
    vel_cmd: np.ndarray,
    vel_prev: np.ndarray,
    a_max: float,
    dt: float,
) -> np.ndarray:
    """Limit the delta-v between ``vel_prev`` and ``vel_cmd`` to ``a_max * dt``."""
    cmd = np.asarray(vel_cmd, dtype=float)
    prev = np.asarray(vel_prev, dtype=float)
    delta = cmd - prev
    max_delta = max(float(a_max), 0.0) * max(float(dt), 0.0)
    norm = float(np.linalg.norm(delta))
    if norm <= max_delta or norm == 0.0:
        return cmd.copy()
    return prev + delta * (max_delta / norm)


def step_first_order_plant(
    pos: np.ndarray,
    vel_world: np.ndarray,
    yaw: float,
    yaw_rate: float,
    cmd_vel_world: np.ndarray,
    cmd_yaw_rate: float,
    dt: float,
    tau_v: float = 0.25,
    tau_yaw: float = 0.15,
    v_max: float = 3.0,
    a_max: float = 4.0,
    yaw_rate_max: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Advance a 2D/3D point-mass + yaw plant by one step.

    Velocities and yaw rate track their commands through a first-order lag,
    with direction-preserving acceleration and speed saturation.
    """
    p = np.asarray(pos, dtype=float)
    v = np.asarray(vel_world, dtype=float)
    v_cmd = np.asarray(cmd_vel_world, dtype=float)

    if tau_v > 0.0:
        accel = (v_cmd - v) / tau_v
    else:
        accel = (v_cmd - v) / max(float(dt), 1e-9)
    accel = saturate_velocity(accel, a_max)
    vel_new = saturate_velocity(v + accel * dt, v_max)
    pos_new = p + vel_new * dt

    if tau_yaw > 0.0:
        yr_accel = (float(cmd_yaw_rate) - float(yaw_rate)) / tau_yaw
    else:
        yr_accel = (float(cmd_yaw_rate) - float(yaw_rate)) / max(float(dt), 1e-9)
    yr_new = float(np.clip(float(yaw_rate) + yr_accel * dt, -yaw_rate_max, yaw_rate_max))
    yaw_new = wrap_angle(float(yaw) + yr_new * dt)

    return pos_new, vel_new, yaw_new, yr_new


def _waypoint_reached(pos_xy: np.ndarray, target_xy: np.ndarray, radius: float) -> bool:
    return float(np.linalg.norm(target_xy - pos_xy)) < radius


def compute_leader_waypoint_cmd(
    pos_xy: np.ndarray,
    yaw: float,
    yaw_rate: float,
    waypoints: np.ndarray,
    wp_index: int,
    speed: float = 1.0,
    yaw_rate_max: float = 0.2,
    yaw_accel_max: float = 0.3,
    acceptance_radius: float = 1.5,
    loop: bool = True,
    dt: float = 0.02,
    k_yaw: float = 1.5,
) -> tuple[np.ndarray, float, int, bool]:
    """Compute a leader velocity/yaw-rate command toward the active waypoint.

    Returns ``(cmd_vel_xy, cmd_yaw_rate, new_wp_index, finished)``.
    """
    pos = np.asarray(pos_xy, dtype=float)
    wps = np.asarray(waypoints, dtype=float)
    n = int(wps.shape[0]) if wps.ndim == 2 else 0
    if n == 0:
        return np.zeros(2), 0.0, int(wp_index), True

    idx = int(wp_index) % n if loop else int(np.clip(int(wp_index), 0, n - 1))
    finished = False
    advances = 0
    while _waypoint_reached(pos, wps[idx], acceptance_radius):
        if loop:
            idx = (idx + 1) % n
            advances += 1
            if advances >= n:
                break
        else:
            if idx >= n - 1:
                finished = True
                break
            idx += 1
            advances += 1

    max_step = max(float(yaw_accel_max), 0.0) * max(float(dt), 0.0)
    if finished:
        delta = float(np.clip(0.0 - float(yaw_rate), -max_step, max_step))
        cmd_yaw_rate = float(np.clip(float(yaw_rate) + delta, -yaw_rate_max, yaw_rate_max))
        return np.zeros(2), cmd_yaw_rate, idx, True

    to_wp = wps[idx] - pos
    desired_yaw = math.atan2(float(to_wp[1]), float(to_wp[0]))
    yaw_err = wrap_angle(desired_yaw - float(yaw))
    raw_yaw_rate = float(k_yaw) * yaw_err
    limited = float(np.clip(raw_yaw_rate, -yaw_rate_max, yaw_rate_max))
    delta = float(np.clip(limited - float(yaw_rate), -max_step, max_step))
    cmd_yaw_rate = float(np.clip(float(yaw_rate) + delta, -yaw_rate_max, yaw_rate_max))

    cmd_vel_xy = float(speed) * np.array([math.cos(float(yaw)), math.sin(float(yaw))], dtype=float)
    return cmd_vel_xy, cmd_yaw_rate, idx, False
