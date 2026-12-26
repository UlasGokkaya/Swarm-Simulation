"""Formation geometry, kinematics, and transition planning helpers.

Pure Python + NumPy with no ROS dependencies so the formation logic can be
reused by formation_manager_node and tested deterministically in isolation.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

VALID_FORMATIONS = ("v", "line", "diamond")

__all__ = [
    "VALID_FORMATIONS",
    "rotation_matrix_2d",
    "compute_local_offsets",
    "compute_slot_positions",
    "compute_slot_velocities",
    "compute_slot_accelerations",
    "quintic_blend",
    "evaluate_transition_offsets",
    "assign_slots_min_sq_dist",
    "compute_transition_duration",
    "check_transition_leader_clearance",
    "compute_formation_command_plan",
]


def _as_offsets(offsets: np.ndarray, name: str) -> np.ndarray:
    """Return *offsets* as a float array of shape (N, 2) or raise ValueError."""
    arr = np.asarray(offsets, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2), got {arr.shape}")
    return arr


def _as_xy(vec: np.ndarray, name: str) -> np.ndarray:
    """Return a 2-vector as float array of shape (2,) or raise ValueError."""
    arr = np.asarray(vec, dtype=float)
    if arr.shape != (2,):
        raise ValueError(f"{name} must have shape (2,), got {arr.shape}")
    return arr


def _matching_offsets(
    first: np.ndarray,
    second: np.ndarray,
    first_name: str = "start_offsets",
    second_name: str = "goal_offsets",
) -> tuple[np.ndarray, np.ndarray]:
    """Validate two offset arrays and require identical (N, 2) shapes."""
    a = _as_offsets(first, first_name)
    b = _as_offsets(second, second_name)
    if a.shape != b.shape:
        raise ValueError(
            f"{first_name} and {second_name} must have matching shapes, "
            f"got {a.shape} and {b.shape}"
        )
    return a, b


def rotation_matrix_2d(yaw: float) -> np.ndarray:
    """Return the 2x2 planar rotation matrix R(yaw)."""
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=float)


def compute_local_offsets(
    formation_type: str,
    num_followers: int,
    spacing: float = 2.0,
    v_angle_deg: float = 60.0,
) -> np.ndarray:
    """Compute leader-frame follower offsets of shape (N, 2).

    The leader sits at (0, 0) facing +x. All formations keep every slot at
    least *spacing* away from the leader and from every other slot (for the
    default V angle of 60 degrees and the diamond layout).
    """
    if formation_type not in VALID_FORMATIONS:
        raise ValueError(
            f"formation_type must be one of {VALID_FORMATIONS}, got {formation_type!r}"
        )
    if (
        isinstance(num_followers, bool)
        or not isinstance(num_followers, (int, np.integer))
        or int(num_followers) < 0
    ):
        raise ValueError("num_followers must be a non-negative integer")
    n = int(num_followers)

    spacing = float(spacing)
    v_angle_deg = float(v_angle_deg)
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing must be a finite positive number")
    if not (0.0 < v_angle_deg < 180.0):
        raise ValueError("v_angle_deg must be in (0, 180)")

    offsets = np.zeros((n, 2), dtype=float)
    if formation_type == "v":
        tan_half = math.tan(math.radians(v_angle_deg) / 2.0)
        for i in range(n):
            rank = (i // 2) + 1
            side = -1.0 if i % 2 == 0 else 1.0
            offsets[i, 0] = -rank * spacing
            offsets[i, 1] = side * rank * spacing * tan_half
    elif formation_type == "line":
        for i in range(n):
            offsets[i, 0] = -(i + 1) * spacing
            offsets[i, 1] = 0.0
    else:  # diamond
        # Alternating rows behind the leader: 2 slots at (-x, +-spacing) on
        # odd rows, then 1 slot at (-x, 0) on even rows. For N in 1..6 this
        # yields (-d,-d), (-d,+d), (-2d,0), (-3d,-d), (-3d,+d), (-4d,0).
        row = 1
        index = 0
        while index < n:
            x = -row * spacing
            if row % 2 == 1:
                offsets[index, 0] = x
                offsets[index, 1] = -spacing
                index += 1
                if index < n:
                    offsets[index, 0] = x
                    offsets[index, 1] = spacing
                    index += 1
            else:
                offsets[index, 0] = x
                offsets[index, 1] = 0.0
                index += 1
            row += 1
    return offsets


def compute_slot_positions(
    leader_pos: np.ndarray,
    leader_yaw: float,
    local_offsets: np.ndarray,
) -> np.ndarray:
    """Transform leader-frame offsets into world-frame slot positions.

    *leader_pos* may be 2D (x, y) or 3D (x, y, z); a 3D z coordinate is
    preserved for every slot.
    """
    leader = np.asarray(leader_pos, dtype=float)
    if leader.ndim != 1 or leader.shape[0] not in (2, 3):
        raise ValueError(
            f"leader_pos must have shape (2,) or (3,), got {leader.shape}"
        )
    offsets = _as_offsets(local_offsets, "local_offsets")
    rotated = offsets @ rotation_matrix_2d(leader_yaw).T
    if leader.shape[0] == 2:
        return leader[None, :] + rotated
    positions = np.empty((offsets.shape[0], 3), dtype=float)
    positions[:, :2] = leader[None, :2] + rotated
    positions[:, 2] = leader[2]
    return positions


def compute_slot_velocities(
    leader_vel_xy: np.ndarray,
    leader_yaw: float,
    leader_yaw_rate: float,
    local_offsets: np.ndarray,
    local_offset_rates: np.ndarray | None = None,
) -> np.ndarray:
    """Return world-frame slot velocity commands of shape (N, 2).

    v_slot_i = v_L + omega x (R o_i) + R o_dot_i
    """
    vel = _as_xy(leader_vel_xy, "leader_vel_xy")
    offsets = _as_offsets(local_offsets, "local_offsets")
    if local_offset_rates is None:
        rates = np.zeros_like(offsets)
    else:
        rates = _as_offsets(local_offset_rates, "local_offset_rates")
        if rates.shape != offsets.shape:
            raise ValueError(
                f"local_offset_rates must match local_offsets shape {offsets.shape}, "
                f"got {rates.shape}"
            )
    rot = rotation_matrix_2d(leader_yaw)
    rotated = offsets @ rot.T
    omega = float(leader_yaw_rate)
    tangential = omega * np.column_stack((-rotated[:, 1], rotated[:, 0]))
    return vel[None, :] + tangential + rates @ rot.T


def compute_slot_accelerations(
    leader_accel_xy: np.ndarray,
    leader_yaw: float,
    leader_yaw_rate: float,
    leader_yaw_accel: float,
    local_offsets: np.ndarray,
    local_offset_rates: np.ndarray | None = None,
    local_offset_accels: np.ndarray | None = None,
) -> np.ndarray:
    """Return world-frame slot acceleration feed-forward of shape (N, 2).

    a_slot_i = a_L + alpha x r + omega x (omega x r)
               + 2 * (omega x (R o_dot_i)) + R o_ddot_i
    where r = R o_i.
    """
    accel = _as_xy(leader_accel_xy, "leader_accel_xy")
    offsets = _as_offsets(local_offsets, "local_offsets")
    if local_offset_rates is None:
        rates = np.zeros_like(offsets)
    else:
        rates = _as_offsets(local_offset_rates, "local_offset_rates")
        if rates.shape != offsets.shape:
            raise ValueError(
                f"local_offset_rates must match local_offsets shape {offsets.shape}, "
                f"got {rates.shape}"
            )
    if local_offset_accels is None:
        accels = np.zeros_like(offsets)
    else:
        accels = _as_offsets(local_offset_accels, "local_offset_accels")
        if accels.shape != offsets.shape:
            raise ValueError(
                f"local_offset_accels must match local_offsets shape {offsets.shape}, "
                f"got {accels.shape}"
            )
    rot = rotation_matrix_2d(leader_yaw)
    rotated = offsets @ rot.T
    rotated_rates = rates @ rot.T
    omega = float(leader_yaw_rate)
    alpha = float(leader_yaw_accel)

    tangential_accel = alpha * np.column_stack((-rotated[:, 1], rotated[:, 0]))
    centripetal = -(omega * omega) * rotated
    coriolis = 2.0 * omega * np.column_stack(
        (-rotated_rates[:, 1], rotated_rates[:, 0])
    )
    return (
        accel[None, :]
        + tangential_accel
        + centripetal
        + coriolis
        + accels @ rot.T
    )


def quintic_blend(u: float) -> tuple[float, float, float]:
    """Quintic time-scaling blend and its first two derivatives.

    Clamps *u* to [0, 1] and evaluates
    sigma(u) = 10 u^3 - 15 u^4 + 6 u^5.
    """
    u = float(u)
    if u <= 0.0:
        u = 0.0
    elif u >= 1.0:
        u = 1.0
    u2 = u * u
    u3 = u2 * u
    u4 = u3 * u
    u5 = u4 * u
    sigma = 10.0 * u3 - 15.0 * u4 + 6.0 * u5
    dsigma = 30.0 * u2 - 60.0 * u3 + 30.0 * u4
    d2sigma = 60.0 * u - 180.0 * u2 + 120.0 * u3
    return sigma, dsigma, d2sigma


def evaluate_transition_offsets(
    start_offsets: np.ndarray,
    goal_offsets: np.ndarray,
    elapsed: float,
    duration: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Evaluate a quintic-blended transition between two offset sets.

    Returns (offsets, offset_rates, offset_accels, in_transition).
    """
    start, goal = _matching_offsets(start_offsets, goal_offsets)
    elapsed = float(elapsed)
    duration = float(duration)
    if duration <= 0.0 or elapsed >= duration:
        return goal.copy(), np.zeros_like(goal), np.zeros_like(goal), False
    if elapsed <= 0.0:
        return start.copy(), np.zeros_like(start), np.zeros_like(start), True
    sigma, dsigma, d2sigma = quintic_blend(elapsed / duration)
    delta = goal - start
    offsets = start + sigma * delta
    rates = (dsigma / duration) * delta
    accels = (d2sigma / (duration * duration)) * delta
    return offsets, rates, accels, True


def assign_slots_min_sq_dist(
    current_offsets: np.ndarray,
    goal_offsets: np.ndarray,
) -> list[int]:
    """Return perm minimizing sum_i ||current[i] - goal[perm[i]]||^2.

    Exact assignment by brute force with lexicographic tie-breaking, intended
    for small follower counts (N <= 8).
    """
    current, goal = _matching_offsets(
        current_offsets, goal_offsets, "current_offsets", "goal_offsets"
    )
    n = current.shape[0]
    if n == 0:
        return []
    cost = np.sum((current[:, None, :] - goal[None, :, :]) ** 2, axis=2)
    best_perm: tuple[int, ...] | None = None
    best_cost = math.inf
    # itertools.permutations over sorted(range(n)) yields lexicographic order.
    for perm in itertools.permutations(range(n)):
        total = 0.0
        for i, j in enumerate(perm):
            total += float(cost[i, j])
        if total < best_cost:
            best_cost = total
            best_perm = perm
    assert best_perm is not None
    return [int(j) for j in best_perm]


def compute_transition_duration(
    start_offsets: np.ndarray,
    goal_offsets: np.ndarray,
    max_speed: float = 1.0,
    min_duration: float = 3.0,
    max_duration: float = 12.0,
) -> float:
    """Compute clamped quintic transition duration from peak slot travel."""
    start, goal = _matching_offsets(start_offsets, goal_offsets)
    max_speed = float(max_speed)
    min_duration = float(min_duration)
    max_duration = float(max_duration)
    if not math.isfinite(max_speed) or max_speed <= 0.0:
        raise ValueError("max_speed must be a finite positive number")
    if not math.isfinite(min_duration) or min_duration < 0.0:
        raise ValueError("min_duration must be finite and non-negative")
    if not math.isfinite(max_duration) or max_duration < min_duration:
        raise ValueError("max_duration must be finite and >= min_duration")
    if start.shape[0] == 0:
        d_max = 0.0
    else:
        d_max = float(np.max(np.linalg.norm(goal - start, axis=1)))
    raw_duration = 1.875 * d_max / max_speed
    return float(min(max(raw_duration, min_duration), max_duration))


def check_transition_leader_clearance(
    start_offsets: np.ndarray,
    goal_offsets: np.ndarray,
    min_clearance: float = 1.4,
    samples: int = 50,
) -> bool:
    """Check that every follower stays clear of the leader during a transition."""
    start, goal = _matching_offsets(start_offsets, goal_offsets)
    min_clearance = float(min_clearance)
    if not math.isfinite(min_clearance) or min_clearance < 0.0:
        raise ValueError("min_clearance must be finite and non-negative")
    if (
        isinstance(samples, bool)
        or not isinstance(samples, (int, np.integer))
        or int(samples) < 2
    ):
        raise ValueError("samples must be an integer >= 2")
    samples = int(samples)
    delta = goal - start
    for u in np.linspace(0.0, 1.0, samples):
        sigma, _, _ = quintic_blend(float(u))
        positions = start + sigma * delta
        if np.any(np.hypot(positions[:, 0], positions[:, 1]) < min_clearance):
            return False
    return True


def compute_formation_command_plan(
    leader_pos: np.ndarray,
    leader_yaw: float,
    leader_vel_xy: np.ndarray,
    leader_yaw_rate: float,
    start_offsets: np.ndarray,
    goal_offsets: np.ndarray,
    elapsed: float,
    duration: float,
    leader_accel_xy: np.ndarray | None = None,
    leader_yaw_accel: float = 0.0,
) -> dict[str, np.ndarray | bool]:
    """Build a complete slot-level command plan for formation_manager_node.

    Blends from *start_offsets* toward *goal_offsets* and returns a dict with:
    local_offsets, offset_rates, offset_accels, in_transition,
    slot_positions, slot_velocities, and slot_accelerations.
    """
    start, goal = _matching_offsets(start_offsets, goal_offsets)
    offsets, offset_rates, offset_accels, in_transition = evaluate_transition_offsets(
        start, goal, elapsed, duration
    )
    if leader_accel_xy is None:
        accel_xy = np.zeros(2, dtype=float)
    else:
        accel_xy = _as_xy(leader_accel_xy, "leader_accel_xy")
    positions = compute_slot_positions(leader_pos, leader_yaw, offsets)
    velocities = compute_slot_velocities(
        leader_vel_xy, leader_yaw, leader_yaw_rate, offsets, offset_rates
    )
    accelerations = compute_slot_accelerations(
        accel_xy,
        leader_yaw,
        leader_yaw_rate,
        leader_yaw_accel,
        offsets,
        offset_rates,
        offset_accels,
    )
    return {
        "local_offsets": offsets,
        "offset_rates": offset_rates,
        "offset_accels": offset_accels,
        "in_transition": in_transition,
        "slot_positions": positions,
        "slot_velocities": velocities,
        "slot_accelerations": accelerations,
    }
