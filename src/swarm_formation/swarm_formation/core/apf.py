"""ROS-independent Artificial Potential Fields (APF) follower controller.

Pure Python + NumPy implementation of the formation follower control law:

1. attractive slot force + leader feed-forward + lag compensation,
2. capped obstacle/neighbour repulsion,
3. tangential escape term to break deadlocks,
4. direction-preserving speed/acceleration saturation,
5. closing-speed barrier projection (safety filter) applied last,
6. non-finite guard.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .kinematics import saturate_acceleration, saturate_velocity, wrap_angle


@dataclass
class Threat:
    """A potential threat: dynamic obstacle (radius > 0) or neighbour UAV."""

    id: int
    position: np.ndarray
    velocity: np.ndarray
    radius: float = 0.0
    is_obstacle: bool = False


@dataclass
class APFParams:
    """Tunable APF controller parameters (defaults match swarm_params.yaml)."""

    # Attractive / tracking terms
    k_att: float = 1.0
    k_ff: float = 1.0
    tau: float = 0.25
    k_yaw: float = 1.5

    # Obstacle repulsion
    obs_d0: float = 3.0
    obs_k_rep: float = 1.5
    obs_barrier_margin: float = 0.8
    obs_safety_radius: float = 0.5

    # Inter-UAV repulsion
    uav_d0: float = 1.8
    uav_k_rep: float = 1.0
    uav_barrier_margin: float = 1.3

    # Force shaping / saturation
    rep_cap: float = 2.0
    tan_cap: float = 1.0
    dist_floor: float = 0.1

    # Closing-speed barrier
    barrier_range: float = 3.0
    barrier_alpha: float = 1.0
    barrier_iters: int = 10

    # Plant / integration limits
    v_max: float = 3.0
    a_max: float = 4.0
    dt: float = 0.02
    max_extrap_dt: float = 0.1


def deterministic_unit_normal(id_a: int, id_b: int) -> np.ndarray:
    """Return a deterministic unit vector for an ID pair.

    Swapping the IDs negates the returned vector (anti-symmetric).
    """
    a = int(id_a)
    b = int(id_b)
    if a == b:
        return np.array([1.0, 0.0], dtype=float)
    lo, hi = (a, b) if a < b else (b, a)
    mask = 0xFFFFFFFFFFFFFFFF
    h = ((lo * 73856093) ^ (hi * 19349663) ^ ((lo + 31) * 83492791) ^ ((hi + 17) * 2654435761)) & mask
    h ^= h >> 33
    h = (h * 0xFF51AFD7ED558CCD) & mask
    h ^= h >> 33
    h = (h * 0xC4CEB9FE1A85EC53) & mask
    h ^= h >> 33
    theta = 2.0 * math.pi * ((h & 0xFFFFFFFF) / 4294967296.0)
    vec = np.array([math.cos(theta), math.sin(theta)], dtype=float)
    return vec if a < b else -vec


def extrapolate_threat(
    threat: Threat,
    age_s: float,
    max_extrap_dt: float = 0.1,
) -> Threat:
    """Extrapolate a threat forward by a clamped age.

    If the measurement is older than ``max_extrap_dt`` and the threat is a
    neighbour UAV, its velocity is treated as zero at the clamped position.
    """
    age = float(age_s)
    dt_ext = min(max(age, 0.0), max(float(max_extrap_dt), 0.0))
    pos = np.asarray(threat.position, dtype=float)
    vel = np.asarray(threat.velocity, dtype=float)
    new_pos = pos + vel * dt_ext
    new_vel = vel.copy()
    if age > float(max_extrap_dt) and not threat.is_obstacle:
        new_vel = np.zeros_like(vel)
    return Threat(
        id=threat.id,
        position=new_pos,
        velocity=new_vel,
        radius=threat.radius,
        is_obstacle=threat.is_obstacle,
    )


def compute_attractive_force(
    pos: np.ndarray,
    slot_pos: np.ndarray,
    slot_vel: np.ndarray,
    slot_accel: np.ndarray,
    params: APFParams,
) -> np.ndarray:
    """k_ff * slot_vel + k_att * (slot_pos - pos) + tau * slot_accel."""
    p = np.asarray(pos, dtype=float)
    sp = np.asarray(slot_pos, dtype=float)
    sv = np.asarray(slot_vel, dtype=float)
    sa = np.asarray(slot_accel, dtype=float)
    return params.k_ff * sv + params.k_att * (sp - p) + params.tau * sa


def _surface_distance(threat: Threat, dist_center: float) -> float:
    if threat.is_obstacle:
        return dist_center - float(threat.radius)
    return dist_center


def compute_repulsive_force(
    self_id: int,
    pos: np.ndarray,
    goal_dir: np.ndarray,
    threats: list[Threat] | tuple[Threat, ...],
    params: APFParams,
    tangent_sides: dict[int, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, float]]:
    """Compute capped repulsive and tangential forces.

    Returns ``(rep_force, tan_force, updated_tangent_sides)``.
    """
    p = np.asarray(pos, dtype=float)
    g = np.asarray(goal_dir, dtype=float)
    g_norm = float(np.linalg.norm(g))
    g_unit = g / g_norm if g_norm > 1e-12 else np.zeros(2, dtype=float)

    sides: dict[int, float] = dict(tangent_sides) if tangent_sides else {}
    rep_total = np.zeros(2, dtype=float)
    tan_total = np.zeros(2, dtype=float)
    d_floor = max(float(params.dist_floor), 1e-9)

    for threat in threats:
        tpos = np.asarray(threat.position, dtype=float)
        delta = p - tpos
        dist_center = float(np.linalg.norm(delta))
        if threat.is_obstacle:
            d = max(dist_center - float(threat.radius), d_floor)
            d0 = params.obs_d0
            k_rep = params.obs_k_rep
        else:
            d = max(dist_center, d_floor)
            d0 = params.uav_d0
            k_rep = params.uav_k_rep

        if d >= d0:
            sides.pop(threat.id, None)
            continue

        if dist_center > 1e-9:
            n = delta / dist_center
        else:
            n = deterministic_unit_normal(self_id, threat.id)

        mag = float(k_rep) * (1.0 / d - 1.0 / d0) * (1.0 / (d * d))
        rep_total = rep_total + mag * n

        # Tangential escape only when the threat blocks the goal direction.
        if float(np.dot(g_unit, -n)) > 0.2:
            if threat.is_obstacle:
                side = sides.get(threat.id)
                if side is None:
                    cross = float(g_unit[0] * (-n[1]) - g_unit[1] * (-n[0]))
                    if abs(cross) < 1e-12:
                        side = 1.0
                    else:
                        side = 1.0 if cross > 0.0 else -1.0
                    sides[threat.id] = side
            else:
                side = 1.0
            tan_mag = min(1.0, mag / max(float(k_rep), 1e-6))
            perp = np.array([-n[1], n[0]], dtype=float)
            tan_total = tan_total + (side * tan_mag) * perp

    rep_norm = float(np.linalg.norm(rep_total))
    if rep_norm > params.rep_cap and rep_norm > 0.0:
        rep_total = rep_total * (params.rep_cap / rep_norm)
    tan_norm = float(np.linalg.norm(tan_total))
    if tan_norm > params.tan_cap and tan_norm > 0.0:
        tan_total = tan_total * (params.tan_cap / tan_norm)

    return rep_total, tan_total, sides


def apply_closing_speed_barrier(
    self_id: int,
    pos: np.ndarray,
    vel_cmd: np.ndarray,
    threats: list[Threat] | tuple[Threat, ...],
    params: APFParams,
) -> np.ndarray:
    """Project the velocity command to satisfy closing-speed constraints.

    For every active threat the constraint is
    ``dot(n, v - v_threat) >= -alpha * (d - margin)``.  Threats are projected
    nearest-first, iterated up to ``barrier_iters`` passes, and the speed is
    clamped to ``v_max`` after each projection.
    """
    p = np.asarray(pos, dtype=float)
    v = np.asarray(vel_cmd, dtype=float).copy()
    alpha = float(params.barrier_alpha)
    for _ in range(max(int(params.barrier_iters), 1)):
        active: list[tuple[float, Threat, np.ndarray, float]] = []
        for threat in threats:
            tpos = np.asarray(threat.position, dtype=float)
            delta = p - tpos
            dist_center = float(np.linalg.norm(delta))
            if threat.is_obstacle:
                d_surf = dist_center - float(threat.radius)
                d = max(d_surf, max(float(params.dist_floor), 1e-9))
                margin = params.obs_barrier_margin
            else:
                d = max(dist_center, max(float(params.dist_floor), 1e-9))
                margin = params.uav_barrier_margin
            if d < params.barrier_range:
                active.append((d, threat, delta, dist_center))
        if not active:
            break
        active.sort(key=lambda item: item[0])

        violated = False
        for d, threat, delta, dist_center in active:
            if dist_center > 1e-9:
                n = delta / dist_center
            else:
                n = deterministic_unit_normal(self_id, threat.id)
            v_threat = np.asarray(threat.velocity, dtype=float)
            rel_n = float(np.dot(n, v - v_threat))
            lower = -alpha * (d - margin)
            if rel_n < lower:
                v = v + (lower - rel_n) * n
                v = saturate_velocity(v, params.v_max)
                violated = True
        if not violated:
            break
    return v


def compute_follower_command(
    self_id: int,
    pos: np.ndarray,
    yaw: float,
    prev_vel_cmd: np.ndarray,
    slot_pos: np.ndarray,
    slot_vel: np.ndarray,
    slot_accel: np.ndarray,
    leader_yaw: float,
    threats: list[Threat] | tuple[Threat, ...],
    params: APFParams,
    tangent_sides: dict[int, float] | None = None,
) -> tuple[np.ndarray, float, dict[int, float], dict[str, np.ndarray]]:
    """Compute the follower velocity and yaw-rate command.

    Returns ``(vel_cmd, yaw_rate_cmd, updated_tangent_sides, debug)`` where
    ``debug`` contains ``'attractive'``, ``'repulsive'``, ``'tangential'`` and
    ``'total'`` force vectors.
    """
    p = np.asarray(pos, dtype=float)
    previous = np.asarray(prev_vel_cmd, dtype=float)

    attractive = compute_attractive_force(p, slot_pos, slot_vel, slot_accel, params)
    to_slot = np.asarray(slot_pos, dtype=float) - p
    to_slot_norm = float(np.linalg.norm(to_slot))
    if to_slot_norm > 1e-9:
        goal_dir = to_slot / to_slot_norm
    else:
        goal_dir = np.array([math.cos(float(yaw)), math.sin(float(yaw))], dtype=float)

    repulsive, tangential, sides = compute_repulsive_force(
        self_id, p, goal_dir, threats, params, tangent_sides
    )
    total = attractive + repulsive + tangential

    vel_cmd = saturate_velocity(total, params.v_max)
    vel_cmd = saturate_acceleration(vel_cmd, previous, params.a_max, params.dt)
    yaw_rate_cmd = float(params.k_yaw) * wrap_angle(float(leader_yaw) - float(yaw))

    vel_cmd = apply_closing_speed_barrier(self_id, p, vel_cmd, threats, params)

    if not (np.all(np.isfinite(vel_cmd)) and math.isfinite(yaw_rate_cmd)):
        vel_cmd = np.zeros_like(p, dtype=float)
        yaw_rate_cmd = 0.0

    debug = {
        "attractive": attractive,
        "repulsive": repulsive,
        "tangential": tangential,
        "total": total,
    }
    return vel_cmd, yaw_rate_cmd, sides, debug
