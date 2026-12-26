"""Unit tests for swarm_formation.core.formation.

Pure Python + NumPy tests; no ROS imports are required.
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

from swarm_formation.core.formation import (  # noqa: E402
    VALID_FORMATIONS,
    assign_slots_min_sq_dist,
    check_transition_leader_clearance,
    compute_formation_command_plan,
    compute_local_offsets,
    compute_slot_accelerations,
    compute_slot_positions,
    compute_slot_velocities,
    compute_transition_duration,
    evaluate_transition_offsets,
    quintic_blend,
    rotation_matrix_2d,
)

ATOL = 1e-9


# ---------------------------------------------------------------------------
# Constants and 2D rotation
# ---------------------------------------------------------------------------


def test_valid_formations_constant():
    assert VALID_FORMATIONS == ("v", "line", "diamond")


@pytest.mark.parametrize(
    ("yaw", "expected"),
    [
        (0.0, [[1.0, 0.0], [0.0, 1.0]]),
        (math.pi / 2.0, [[0.0, -1.0], [1.0, 0.0]]),
        (math.pi, [[-1.0, 0.0], [0.0, -1.0]]),
        (-math.pi / 2.0, [[0.0, 1.0], [-1.0, 0.0]]),
    ],
)
def test_rotation_matrix_cardinal_analytical(yaw, expected):
    rot = rotation_matrix_2d(yaw)
    assert rot.shape == (2, 2)
    np.testing.assert_allclose(rot, np.array(expected, dtype=float), atol=ATOL, rtol=0)


@pytest.mark.parametrize("yaw", [0.0, 0.37, -1.1, math.pi / 2.0, math.pi, -math.pi / 2.0])
def test_rotation_matrix_orthogonal_unit_determinant(yaw):
    rot = rotation_matrix_2d(yaw)
    np.testing.assert_allclose(rot @ rot.T, np.eye(2), atol=ATOL, rtol=0)
    np.testing.assert_allclose(rot.T @ rot, np.eye(2), atol=ATOL, rtol=0)
    assert np.linalg.det(rot) == pytest.approx(1.0, abs=ATOL)


# ---------------------------------------------------------------------------
# Local offsets
# ---------------------------------------------------------------------------


def test_v_formation_analytical_values_default():
    offsets = compute_local_offsets("v", 4)
    d = 2.0
    tan30 = math.tan(math.radians(30.0))
    expected = np.array(
        [
            [-d, -d * tan30],
            [-d, +d * tan30],
            [-2.0 * d, -2.0 * d * tan30],
            [-2.0 * d, +2.0 * d * tan30],
        ]
    )
    np.testing.assert_allclose(offsets, expected, atol=ATOL, rtol=0)
    np.testing.assert_allclose(
        offsets,
        [
            [-2.0, -1.1547005383792517],
            [-2.0, 1.1547005383792517],
            [-4.0, -2.3094010767585034],
            [-4.0, 2.3094010767585034],
        ],
        atol=ATOL,
        rtol=0,
    )


@pytest.mark.parametrize(
    ("spacing", "v_angle_deg"),
    [(1.5, 90.0), (3.0, 120.0), (2.0, 45.0)],
)
def test_v_formation_analytical_custom_spacing_and_angle(spacing, v_angle_deg):
    num_followers = 5
    offsets = compute_local_offsets(
        "v", num_followers, spacing=spacing, v_angle_deg=v_angle_deg
    )
    tan_half = math.tan(math.radians(v_angle_deg) / 2.0)
    expected = []
    for i in range(num_followers):
        rank = (i // 2) + 1
        side = -1.0 if i % 2 == 0 else 1.0
        expected.append([-rank * spacing, side * rank * spacing * tan_half])
    np.testing.assert_allclose(offsets, np.array(expected), atol=ATOL, rtol=0)
    assert offsets.shape == (num_followers, 2)


@pytest.mark.parametrize("num_followers", [0, 1, 3, 6])
def test_line_formation_analytical(num_followers):
    spacing = 2.0
    offsets = compute_local_offsets("line", num_followers, spacing=spacing)
    expected = np.array(
        [[-(i + 1) * spacing, 0.0] for i in range(num_followers)], dtype=float
    ).reshape(-1, 2)
    assert offsets.shape == (num_followers, 2)
    np.testing.assert_allclose(offsets, expected, atol=ATOL, rtol=0)


def test_diamond_formation_analytical_six_slots():
    offsets = compute_local_offsets("diamond", 6, spacing=2.0)
    expected = np.array(
        [
            [-2.0, -2.0],
            [-2.0, 2.0],
            [-4.0, 0.0],
            [-6.0, -2.0],
            [-6.0, 2.0],
            [-8.0, 0.0],
        ]
    )
    np.testing.assert_allclose(offsets, expected, atol=ATOL, rtol=0)


@pytest.mark.parametrize("num_followers", range(1, 7))
def test_diamond_prefix_matches_six_slot_layout(num_followers):
    full = compute_local_offsets("diamond", 6, spacing=2.0)
    offsets = compute_local_offsets("diamond", num_followers, spacing=2.0)
    assert offsets.shape == (num_followers, 2)
    np.testing.assert_allclose(offsets, full[:num_followers], atol=ATOL, rtol=0)


def test_diamond_generalizes_beyond_six_slots():
    offsets = compute_local_offsets("diamond", 8, spacing=1.5)
    expected = np.array(
        [
            [-1.5, -1.5],
            [-1.5, 1.5],
            [-3.0, 0.0],
            [-4.5, -1.5],
            [-4.5, 1.5],
            [-6.0, 0.0],
            [-7.5, -1.5],
            [-7.5, 1.5],
        ]
    )
    np.testing.assert_allclose(offsets, expected, atol=ATOL, rtol=0)


@pytest.mark.parametrize("formation_type", VALID_FORMATIONS)
def test_zero_followers_returns_empty_offsets(formation_type):
    offsets = compute_local_offsets(formation_type, 0)
    assert offsets.shape == (0, 2)
    assert offsets.dtype == float


def test_compute_local_offsets_accepts_numpy_integer():
    offsets = compute_local_offsets("line", np.int64(2))
    np.testing.assert_allclose(offsets, [[-2.0, 0.0], [-4.0, 0.0]], atol=ATOL)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"formation_type": "circle", "num_followers": 3},
        {"formation_type": "V", "num_followers": 3},
        {"formation_type": "v", "num_followers": -1},
        {"formation_type": "v", "num_followers": 2.0},
        {"formation_type": "v", "num_followers": True},
        {"formation_type": "v", "num_followers": 3, "spacing": 0.0},
        {"formation_type": "line", "num_followers": 3, "spacing": -1.0},
        {"formation_type": "diamond", "num_followers": 3, "spacing": float("nan")},
        {"formation_type": "diamond", "num_followers": 3, "spacing": float("inf")},
        {"formation_type": "v", "num_followers": 3, "v_angle_deg": 0.0},
        {"formation_type": "v", "num_followers": 3, "v_angle_deg": 180.0},
        {"formation_type": "line", "num_followers": 3, "v_angle_deg": -5.0},
        {"formation_type": "v", "num_followers": 3, "v_angle_deg": 200.0},
        {"formation_type": "diamond", "num_followers": 3, "v_angle_deg": float("nan")},
    ],
)
def test_compute_local_offsets_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        compute_local_offsets(**kwargs)


# ---------------------------------------------------------------------------
# Geometric invariants: separation from leader and pairwise
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("formation_type", VALID_FORMATIONS)
@pytest.mark.parametrize("num_followers", range(1, 7))
@pytest.mark.parametrize("spacing", [1.0, 2.0, 3.0])
def test_all_formations_non_overlapping_and_separated(
    formation_type, num_followers, spacing
):
    offsets = compute_local_offsets(
        formation_type, num_followers, spacing=spacing, v_angle_deg=60.0
    )
    assert offsets.shape == (num_followers, 2)
    assert np.all(np.isfinite(offsets))

    distances_to_leader = np.linalg.norm(offsets, axis=1)
    assert np.all(distances_to_leader > 0.0)
    assert np.all(distances_to_leader >= spacing - ATOL)

    for i in range(num_followers):
        for j in range(i + 1, num_followers):
            assert np.linalg.norm(offsets[i] - offsets[j]) >= spacing - ATOL

    # Explicitly verify no duplicate slots.
    assert len(np.unique(offsets, axis=0)) == num_followers


# ---------------------------------------------------------------------------
# Frame transforms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("yaw", "expected"),
    [
        (0.0, [[2.0, 2.0], [1.0, 3.0], [-1.0, -1.0]]),
        (math.pi / 2.0, [[1.0, 3.0], [0.0, 2.0], [4.0, 0.0]]),
        (math.pi, [[0.0, 2.0], [1.0, 1.0], [3.0, 5.0]]),
        (-math.pi / 2.0, [[1.0, 1.0], [2.0, 2.0], [-2.0, 4.0]]),
    ],
)
def test_compute_slot_positions_2d_analytical(yaw, expected):
    leader_pos = np.array([1.0, 2.0])
    offsets = np.array([[1.0, 0.0], [0.0, 1.0], [-2.0, -3.0]])
    positions = compute_slot_positions(leader_pos, yaw, offsets)
    assert positions.shape == (3, 2)
    np.testing.assert_allclose(
        positions, np.array(expected, dtype=float), atol=ATOL, rtol=0
    )


@pytest.mark.parametrize(
    ("yaw", "expected"),
    [
        (0.0, [[2.0, 2.0], [1.0, 3.0], [-1.0, -1.0]]),
        (math.pi / 2.0, [[1.0, 3.0], [0.0, 2.0], [4.0, 0.0]]),
        (math.pi, [[0.0, 2.0], [1.0, 1.0], [3.0, 5.0]]),
        (-math.pi / 2.0, [[1.0, 1.0], [2.0, 2.0], [-2.0, 4.0]]),
    ],
)
def test_compute_slot_positions_3d_preserves_z(yaw, expected):
    leader_pos = np.array([1.0, 2.0, 7.5])
    offsets = np.array([[1.0, 0.0], [0.0, 1.0], [-2.0, -3.0]])
    positions = compute_slot_positions(leader_pos, yaw, offsets)
    assert positions.shape == (3, 3)
    np.testing.assert_allclose(
        positions[:, :2], np.array(expected, dtype=float), atol=ATOL, rtol=0
    )
    np.testing.assert_allclose(positions[:, 2], 7.5, atol=1e-12, rtol=0)


@pytest.mark.parametrize("yaw", [0.3, -0.8, math.pi / 2.0])
@pytest.mark.parametrize("dims", [2, 3])
def test_compute_slot_positions_matches_direct_formula(yaw, dims):
    rng = np.random.default_rng(42)
    leader_pos = rng.normal(size=dims)
    offsets = rng.normal(size=(5, 2))
    positions = compute_slot_positions(leader_pos, yaw, offsets)
    expected_xy = leader_pos[:2] + offsets @ rotation_matrix_2d(yaw).T
    assert positions.shape == (5, dims)
    np.testing.assert_allclose(positions[:, :2], expected_xy, atol=ATOL, rtol=0)
    if dims == 3:
        np.testing.assert_allclose(
            positions[:, 2], np.full(5, leader_pos[2]), atol=1e-12, rtol=0
        )


@pytest.mark.parametrize("dims", [2, 3])
def test_compute_slot_positions_empty_offsets(dims):
    leader_pos = np.arange(dims, dtype=float)
    positions = compute_slot_positions(leader_pos, 0.5, np.zeros((0, 2)))
    assert positions.shape == (0, dims)


@pytest.mark.parametrize(
    ("leader_pos", "offsets"),
    [
        (np.zeros(1), np.zeros((1, 2))),
        (np.zeros(4), np.zeros((1, 2))),
        (np.zeros((2, 1)), np.zeros((1, 2))),
        (np.zeros(2), np.zeros(2)),
        (np.zeros(2), np.zeros((1, 3))),
        (np.zeros(2), np.zeros((2, 2, 1))),
    ],
)
def test_compute_slot_positions_invalid_inputs(leader_pos, offsets):
    with pytest.raises(ValueError):
        compute_slot_positions(leader_pos, 0.0, offsets)


# ---------------------------------------------------------------------------
# Slot velocities and accelerations
# ---------------------------------------------------------------------------


_P0 = np.array([0.5, -1.2])
_V0 = np.array([1.1, 0.4])
_A0 = np.array([-0.3, 0.2])
_PSI0 = 0.35
_OMEGA0 = 0.25
_ALPHA0 = -0.15
_O0 = np.array([[-2.0, -1.15], [-2.0, 1.15], [-4.0, 0.0]])
_OD0 = np.array([[0.5, -0.2], [0.3, 0.4], [-0.1, 0.6]])
_ODD0 = np.array([[-0.4, 0.3], [0.2, -0.5], [0.7, 0.1]])


def _kinematic_state(t: float):
    pos = _P0 + _V0 * t + 0.5 * _A0 * t * t
    yaw = _PSI0 + _OMEGA0 * t + 0.5 * _ALPHA0 * t * t
    offsets = _O0 + _OD0 * t + 0.5 * _ODD0 * t * t
    rates = _OD0 + _ODD0 * t
    vel = _V0 + _A0 * t
    omega = _OMEGA0 + _ALPHA0 * t
    return pos, yaw, offsets, rates, vel, omega


@pytest.mark.parametrize("t0", [0.0, 0.4])
def test_slot_velocities_match_central_difference(t0):
    h = 1e-5
    pos, yaw, offsets, rates, vel, omega = _kinematic_state(t0)
    analytic = compute_slot_velocities(vel, yaw, omega, offsets, rates)

    p_plus, yaw_plus, o_plus, *_ = _kinematic_state(t0 + h)
    p_minus, yaw_minus, o_minus, *_ = _kinematic_state(t0 - h)
    fd = (
        compute_slot_positions(p_plus, yaw_plus, o_plus)
        - compute_slot_positions(p_minus, yaw_minus, o_minus)
    ) / (2.0 * h)
    np.testing.assert_allclose(analytic, fd, atol=1e-6, rtol=0)


@pytest.mark.parametrize("t0", [0.0, 0.4])
def test_slot_accelerations_match_central_difference(t0):
    h = 1e-4
    pos, yaw, offsets, rates, vel, omega = _kinematic_state(t0)
    analytic = compute_slot_accelerations(
        _A0, yaw, omega, _ALPHA0, offsets, rates, _ODD0
    )

    p_plus, yaw_plus, o_plus, *_ = _kinematic_state(t0 + h)
    p_minus, yaw_minus, o_minus, *_ = _kinematic_state(t0 - h)
    p_zero, yaw_zero, o_zero, *_ = _kinematic_state(t0)
    pos_plus = compute_slot_positions(p_plus, yaw_plus, o_plus)
    pos_minus = compute_slot_positions(p_minus, yaw_minus, o_minus)
    pos_zero = compute_slot_positions(p_zero, yaw_zero, o_zero)
    fd = (pos_plus - 2.0 * pos_zero + pos_minus) / (h * h)
    np.testing.assert_allclose(analytic, fd, atol=1e-6, rtol=0)


def test_slot_velocities_optional_rates_default_to_zero():
    pos, yaw, offsets, rates, vel, omega = _kinematic_state(0.2)
    without_rates = compute_slot_velocities(vel, yaw, omega, offsets)
    explicit_zero = compute_slot_velocities(
        vel, yaw, omega, offsets, np.zeros_like(offsets)
    )
    np.testing.assert_allclose(without_rates, explicit_zero, atol=1e-12, rtol=0)


def test_slot_accelerations_optional_terms_default_to_zero():
    pos, yaw, offsets, rates, vel, omega = _kinematic_state(0.2)
    zeros = np.zeros_like(offsets)
    accel = np.array([0.25, -0.4])

    full_none = compute_slot_accelerations(
        accel, yaw, omega, _ALPHA0, offsets
    )
    explicit_zeros = compute_slot_accelerations(
        accel, yaw, omega, _ALPHA0, offsets, zeros, zeros
    )
    np.testing.assert_allclose(full_none, explicit_zeros, atol=1e-12, rtol=0)

    rates_only = compute_slot_accelerations(
        accel, yaw, omega, _ALPHA0, offsets, rates, None
    )
    rates_with_zero_accels = compute_slot_accelerations(
        accel, yaw, omega, _ALPHA0, offsets, rates, zeros
    )
    np.testing.assert_allclose(
        rates_only, rates_with_zero_accels, atol=1e-12, rtol=0
    )

    accels_only = compute_slot_accelerations(
        accel, yaw, omega, _ALPHA0, offsets, None, _ODD0
    )
    accels_with_zero_rates = compute_slot_accelerations(
        accel, yaw, omega, _ALPHA0, offsets, zeros, _ODD0
    )
    np.testing.assert_allclose(
        accels_only, accels_with_zero_rates, atol=1e-12, rtol=0
    )


def test_slot_kinematics_empty_offsets():
    offsets = np.zeros((0, 2))
    velocities = compute_slot_velocities(
        np.array([1.0, 2.0]), 0.3, 0.2, offsets
    )
    accelerations = compute_slot_accelerations(
        np.array([0.5, -0.5]), 0.3, 0.2, 0.1, offsets
    )
    assert velocities.shape == (0, 2)
    assert accelerations.shape == (0, 2)


def test_slot_velocities_invalid_inputs():
    offsets = np.zeros((2, 2))
    with pytest.raises(ValueError):
        compute_slot_velocities(np.zeros(3), 0.0, 0.0, offsets)
    with pytest.raises(ValueError):
        compute_slot_velocities(np.zeros(2), 0.0, 0.0, np.zeros(2))
    with pytest.raises(ValueError):
        compute_slot_velocities(np.zeros(2), 0.0, 0.0, offsets, np.zeros((2, 3)))
    with pytest.raises(ValueError):
        compute_slot_velocities(np.zeros(2), 0.0, 0.0, offsets, np.zeros((3, 2)))


def test_slot_accelerations_invalid_inputs():
    offsets = np.zeros((2, 2))
    with pytest.raises(ValueError):
        compute_slot_accelerations(np.zeros(3), 0.0, 0.0, 0.0, offsets)
    with pytest.raises(ValueError):
        compute_slot_accelerations(np.zeros(2), 0.0, 0.0, 0.0, np.zeros(2))
    with pytest.raises(ValueError):
        compute_slot_accelerations(
            np.zeros(2), 0.0, 0.0, 0.0, offsets, np.zeros((3, 2))
        )
    with pytest.raises(ValueError):
        compute_slot_accelerations(
            np.zeros(2), 0.0, 0.0, 0.0, offsets, np.zeros((2, 3))
        )
    with pytest.raises(ValueError):
        compute_slot_accelerations(
            np.zeros(2),
            0.0,
            0.0,
            0.0,
            offsets,
            np.zeros((2, 2)),
            np.zeros((3, 2)),
        )
    with pytest.raises(ValueError):
        compute_slot_accelerations(
            np.zeros(2),
            0.0,
            0.0,
            0.0,
            offsets,
            np.zeros((2, 2)),
            np.zeros((2, 3)),
        )


# ---------------------------------------------------------------------------
# Quintic blend
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("u", [0.0, -0.0, -0.5, -1e-12, -10.0])
def test_quintic_blend_clamped_to_zero(u):
    sigma, dsigma, d2sigma = quintic_blend(u)
    assert sigma == pytest.approx(0.0, abs=1e-12)
    assert dsigma == pytest.approx(0.0, abs=1e-12)
    assert d2sigma == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("u", [1.0, 1.5, 2.0, 1e12])
def test_quintic_blend_clamped_to_one(u):
    sigma, dsigma, d2sigma = quintic_blend(u)
    assert sigma == pytest.approx(1.0, abs=1e-12)
    assert dsigma == pytest.approx(0.0, abs=1e-12)
    assert d2sigma == pytest.approx(0.0, abs=1e-12)


def test_quintic_blend_midpoint_analytical():
    sigma, dsigma, d2sigma = quintic_blend(0.5)
    assert sigma == pytest.approx(0.5, abs=1e-12)
    assert dsigma == pytest.approx(1.875, abs=1e-12)
    assert d2sigma == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("u", np.linspace(0.02, 0.98, 25))
def test_quintic_blend_polynomial_and_derivatives(u):
    sigma, dsigma, d2sigma = quintic_blend(u)
    expected_sigma = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
    expected_dsigma = 30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4
    expected_d2sigma = 60.0 * u - 180.0 * u**2 + 120.0 * u**3
    assert sigma == pytest.approx(expected_sigma, abs=1e-12)
    assert dsigma == pytest.approx(expected_dsigma, abs=1e-12)
    assert d2sigma == pytest.approx(expected_d2sigma, abs=1e-12)

    h = 1e-5
    sigma_plus = quintic_blend(u + h)[0]
    sigma_minus = quintic_blend(u - h)[0]
    assert dsigma == pytest.approx((sigma_plus - sigma_minus) / (2.0 * h), abs=1e-6)

    dsigma_plus = quintic_blend(u + h)[1]
    dsigma_minus = quintic_blend(u - h)[1]
    assert d2sigma == pytest.approx(
        (dsigma_plus - dsigma_minus) / (2.0 * h), abs=1e-6
    )


def test_quintic_blend_monotonic_and_symmetric():
    grid = np.linspace(0.0, 1.0, 101)
    values = np.array([quintic_blend(float(u)) for u in grid])
    sigma = values[:, 0]
    dsigma = values[:, 1]
    d2sigma = values[:, 2]

    assert np.all(np.diff(sigma) > 0.0)
    assert np.all(dsigma >= -1e-12)
    np.testing.assert_allclose(sigma + sigma[::-1], 1.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(dsigma, dsigma[::-1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(d2sigma, -d2sigma[::-1], atol=1e-12, rtol=0)


# ---------------------------------------------------------------------------
# Transition evaluation
# ---------------------------------------------------------------------------


def test_evaluate_transition_returns_goal_for_nonpositive_duration():
    start = compute_local_offsets("v", 4)
    goal = compute_local_offsets("line", 4)
    for duration in (0.0, -1.0):
        offsets, rates, accels, in_transition = evaluate_transition_offsets(
            start, goal, 0.5, duration
        )
        assert in_transition is False
        np.testing.assert_allclose(offsets, goal, atol=1e-12, rtol=0)
        np.testing.assert_allclose(rates, np.zeros_like(goal), atol=1e-12)
        np.testing.assert_allclose(accels, np.zeros_like(goal), atol=1e-12)


@pytest.mark.parametrize(
    ("elapsed", "duration"), [(3.0, 3.0), (4.0, 3.0), (0.0, 0.0), (2.0, -0.5)]
)
def test_evaluate_transition_returns_goal_at_or_after_end(elapsed, duration):
    start = compute_local_offsets("v", 4)
    goal = compute_local_offsets("diamond", 4)
    offsets, rates, accels, in_transition = evaluate_transition_offsets(
        start, goal, elapsed, duration
    )
    assert in_transition is False
    np.testing.assert_allclose(offsets, goal, atol=1e-12, rtol=0)
    np.testing.assert_allclose(rates, np.zeros_like(goal), atol=1e-12)
    np.testing.assert_allclose(accels, np.zeros_like(goal), atol=1e-12)


@pytest.mark.parametrize("elapsed", [0.0, -0.5])
def test_evaluate_transition_returns_start_at_or_before_begin(elapsed):
    start = compute_local_offsets("v", 4)
    goal = compute_local_offsets("line", 4)
    offsets, rates, accels, in_transition = evaluate_transition_offsets(
        start, goal, elapsed, 4.0
    )
    assert in_transition is True
    np.testing.assert_allclose(offsets, start, atol=1e-12, rtol=0)
    np.testing.assert_allclose(rates, np.zeros_like(start), atol=1e-12)
    np.testing.assert_allclose(accels, np.zeros_like(start), atol=1e-12)


@pytest.mark.parametrize("elapsed", [1.0, 2.0, 3.5])
def test_evaluate_transition_interior_blend(elapsed):
    start = compute_local_offsets("v", 4)
    goal = compute_local_offsets("line", 4)
    duration = 4.0
    offsets, rates, accels, in_transition = evaluate_transition_offsets(
        start, goal, elapsed, duration
    )
    assert in_transition is True
    u = elapsed / duration
    sigma, dsigma, d2sigma = quintic_blend(u)
    delta = goal - start
    np.testing.assert_allclose(offsets, start + sigma * delta, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        rates, (dsigma / duration) * delta, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        accels, (d2sigma / (duration * duration)) * delta, atol=1e-12, rtol=0
    )


def test_evaluate_transition_midpoint_values():
    start = np.array([[-2.0, 0.0], [-4.0, 0.0]])
    goal = np.array([[-2.0, -2.0], [-2.0, 2.0]])
    offsets, rates, accels, in_transition = evaluate_transition_offsets(
        start, goal, 2.0, 4.0
    )
    assert in_transition is True
    np.testing.assert_allclose(offsets, [[-2.0, -1.0], [-3.0, 1.0]], atol=1e-12)
    np.testing.assert_allclose(
        rates, [[0.0, -0.9375], [0.9375, 0.9375]], atol=1e-12
    )
    np.testing.assert_allclose(accels, np.zeros((2, 2)), atol=1e-12)


def test_evaluate_transition_invalid_shapes():
    with pytest.raises(ValueError):
        evaluate_transition_offsets(np.zeros((2, 2)), np.zeros((3, 2)), 0.0, 1.0)
    with pytest.raises(ValueError):
        evaluate_transition_offsets(np.zeros(2), np.zeros((2, 2)), 0.0, 1.0)
    with pytest.raises(ValueError):
        evaluate_transition_offsets(np.zeros((2, 2)), np.zeros((2, 3)), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Slot assignment
# ---------------------------------------------------------------------------


def test_assign_slots_empty_and_single():
    assert assign_slots_min_sq_dist(np.zeros((0, 2)), np.zeros((0, 2))) == []
    assert assign_slots_min_sq_dist(
        np.array([[1.0, 2.0]]), np.array([[-1.0, 0.0]])
    ) == [0]


def test_assign_slots_recovers_known_permutation():
    goal = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    current = goal[[2, 0, 3, 1]] + np.array([0.01, -0.01])
    assert assign_slots_min_sq_dist(current, goal) == [2, 0, 3, 1]


def test_assign_slots_lexicographic_tie_break():
    # Optimal total squared distance is 2 for both [1, 2, 0] and [2, 1, 0];
    # lexicographic tie-breaking must pick [1, 2, 0].
    current = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    goal = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    assert assign_slots_min_sq_dist(current, goal) == [1, 2, 0]

    # Complete symmetry: every permutation has equal cost, so the lexicographic
    # smallest permutation [0, 1, 2] wins.
    assert assign_slots_min_sq_dist(
        np.zeros((3, 2)), np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    ) == [0, 1, 2]


@pytest.mark.parametrize("seed", range(5))
def test_assign_slots_matches_bruteforce_and_lex_tiebreak(seed):
    rng = np.random.default_rng(seed)
    for n in (2, 3, 4, 5):
        current = rng.normal(size=(n, 2))
        goal = rng.normal(size=(n, 2))
        perm = assign_slots_min_sq_dist(current, goal)
        assert sorted(perm) == list(range(n))

        def total_sq(candidate):
            return float(
                sum(
                    np.sum((current[i] - goal[candidate[i]]) ** 2)
                    for i in range(n)
                )
            )

        brute_cost = min(
            total_sq(p) for p in itertools.permutations(range(n))
        )
        assert total_sq(perm) == pytest.approx(brute_cost, abs=1e-9)
        optimal = [
            p
            for p in itertools.permutations(range(n))
            if total_sq(p) <= brute_cost + 1e-9
        ]
        assert tuple(perm) == min(optimal)


def test_assign_slots_invalid_shapes():
    with pytest.raises(ValueError):
        assign_slots_min_sq_dist(np.zeros((2, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError):
        assign_slots_min_sq_dist(np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        assign_slots_min_sq_dist(np.zeros(2), np.zeros(2))


# ---------------------------------------------------------------------------
# Transition duration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("goal_offsets", "max_speed", "min_duration", "max_duration", "expected"),
    [
        (np.array([[-1.0, 0.0]]), 1.0, 3.0, 12.0, 3.0),  # raw 1.875 -> min
        (np.array([[-3.0, 0.0]]), 1.0, 3.0, 12.0, 5.625),
        (np.array([[-4.0, 0.0]]), 1.0, 3.0, 12.0, 7.5),
        (np.array([[-10.0, 0.0]]), 1.0, 3.0, 12.0, 12.0),  # raw 18.75 -> max
        (np.array([[-6.0, 0.0]]), 2.0, 1.0, 10.0, 5.625),
        (np.array([[-2.0, 0.0]]), 1.0, 3.0, 3.0, 3.0),  # min == max
    ],
)
def test_compute_transition_duration_clamping(
    goal_offsets, max_speed, min_duration, max_duration, expected
):
    start_offsets = np.zeros_like(goal_offsets)
    duration = compute_transition_duration(
        start_offsets,
        goal_offsets,
        max_speed=max_speed,
        min_duration=min_duration,
        max_duration=max_duration,
    )
    assert duration == pytest.approx(expected, abs=1e-9)


def test_compute_transition_duration_uses_max_follower_travel():
    start = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    goal = np.array([[3.0, 0.0], [4.0, 0.0], [0.0, 0.0]])
    # D_max = 4 -> 1.875 * 4 / 1.0 = 7.5
    assert compute_transition_duration(start, goal) == pytest.approx(7.5, abs=1e-9)


def test_compute_transition_duration_empty_offsets():
    empty = np.zeros((0, 2))
    assert compute_transition_duration(empty, empty) == pytest.approx(3.0)
    assert compute_transition_duration(
        empty, empty, min_duration=2.5, max_duration=8.0
    ) == pytest.approx(2.5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_speed": 0.0},
        {"max_speed": -1.0},
        {"max_speed": float("nan")},
        {"max_speed": float("inf")},
        {"min_duration": -0.1},
        {"min_duration": float("nan")},
        {"min_duration": float("inf")},
        {"min_duration": 5.0, "max_duration": 4.0},
        {"max_duration": -1.0},
        {"max_duration": float("nan")},
        {"max_duration": float("inf")},
    ],
)
def test_compute_transition_duration_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        compute_transition_duration(
            np.zeros((1, 2)), np.ones((1, 2)), **kwargs
        )


def test_compute_transition_duration_invalid_shapes():
    with pytest.raises(ValueError):
        compute_transition_duration(np.zeros((2, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError):
        compute_transition_duration(np.zeros(2), np.zeros((2, 2)))


# ---------------------------------------------------------------------------
# Transition leader clearance
# ---------------------------------------------------------------------------


def test_check_transition_leader_clearance_safe_transition():
    start = compute_local_offsets("v", 4)
    goal = compute_local_offsets("line", 4)
    assert (
        check_transition_leader_clearance(start, goal, min_clearance=1.4) is True
    )


def test_check_transition_leader_clearance_detects_leader_crossing():
    start = np.array([[2.0, 0.0]])
    goal = np.array([[-2.0, 0.0]])
    assert (
        check_transition_leader_clearance(
            start, goal, min_clearance=1.4, samples=51
        )
        is False
    )


def test_check_transition_leader_clearance_threshold_boundary():
    start = np.array([[2.0, 0.0]])
    goal = np.array([[2.0, 0.0]])
    assert check_transition_leader_clearance(start, goal, min_clearance=2.0) is True
    assert (
        check_transition_leader_clearance(start, goal, min_clearance=2.000001)
        is False
    )


def test_check_transition_leader_clearance_sampling_resolution():
    start = np.array([[2.0, 0.0]])
    goal = np.array([[-2.0, 0.0]])
    # Only endpoints are sampled; both are 2.0 m from the leader.
    assert check_transition_leader_clearance(start, goal, min_clearance=1.4, samples=2)
    # samples=3 includes u=0.5 where the blended slot hits the leader.
    assert not check_transition_leader_clearance(
        start, goal, min_clearance=1.4, samples=3
    )


def test_check_transition_leader_clearance_empty_offsets():
    empty = np.zeros((0, 2))
    assert check_transition_leader_clearance(empty, empty) is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_clearance": -0.1},
        {"min_clearance": float("nan")},
        {"min_clearance": float("inf")},
        {"samples": 1},
        {"samples": 0},
        {"samples": -5},
        {"samples": 2.5},
        {"samples": True},
    ],
)
def test_check_transition_leader_clearance_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        check_transition_leader_clearance(
            np.zeros((1, 2)), np.ones((1, 2)), **kwargs
        )


def test_check_transition_leader_clearance_invalid_shapes():
    with pytest.raises(ValueError):
        check_transition_leader_clearance(np.zeros((2, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError):
        check_transition_leader_clearance(np.zeros((2, 3)), np.zeros((2, 3)))


# ---------------------------------------------------------------------------
# Formation command plan helper
# ---------------------------------------------------------------------------


def test_compute_formation_command_plan_matches_helpers():
    leader_pos = np.array([1.0, 2.0, 5.0])
    leader_yaw = 0.6
    leader_vel_xy = np.array([1.2, -0.3])
    leader_yaw_rate = 0.15
    leader_accel_xy = np.array([0.2, 0.4])
    leader_yaw_accel = -0.05
    start_offsets = compute_local_offsets("v", 4)
    goal_offsets = compute_local_offsets("diamond", 4)
    elapsed = 2.0
    duration = 5.0

    plan = compute_formation_command_plan(
        leader_pos,
        leader_yaw,
        leader_vel_xy,
        leader_yaw_rate,
        start_offsets,
        goal_offsets,
        elapsed,
        duration,
        leader_accel_xy,
        leader_yaw_accel,
    )
    assert set(plan.keys()) == {
        "local_offsets",
        "offset_rates",
        "offset_accels",
        "in_transition",
        "slot_positions",
        "slot_velocities",
        "slot_accelerations",
    }

    offsets, rates, accels, in_transition = evaluate_transition_offsets(
        start_offsets, goal_offsets, elapsed, duration
    )
    np.testing.assert_allclose(plan["local_offsets"], offsets, atol=1e-12, rtol=0)
    np.testing.assert_allclose(plan["offset_rates"], rates, atol=1e-12, rtol=0)
    np.testing.assert_allclose(plan["offset_accels"], accels, atol=1e-12, rtol=0)
    assert plan["in_transition"] is in_transition is True

    expected_positions = compute_slot_positions(leader_pos, leader_yaw, offsets)
    expected_velocities = compute_slot_velocities(
        leader_vel_xy, leader_yaw, leader_yaw_rate, offsets, rates
    )
    expected_accelerations = compute_slot_accelerations(
        leader_accel_xy,
        leader_yaw,
        leader_yaw_rate,
        leader_yaw_accel,
        offsets,
        rates,
        accels,
    )
    np.testing.assert_allclose(
        plan["slot_positions"], expected_positions, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        plan["slot_velocities"], expected_velocities, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        plan["slot_accelerations"], expected_accelerations, atol=1e-12, rtol=0
    )
    assert plan["slot_positions"].shape == (4, 3)
    assert plan["slot_velocities"].shape == (4, 2)
    assert plan["slot_accelerations"].shape == (4, 2)


def test_compute_formation_command_plan_default_accel_and_terminal_elapsed():
    leader_pos = np.array([1.0, 2.0])
    leader_yaw = -0.4
    leader_vel_xy = np.array([0.8, 0.1])
    leader_yaw_rate = -0.2
    start_offsets = compute_local_offsets("diamond", 3)
    goal_offsets = compute_local_offsets("v", 3)
    elapsed = 3.0
    duration = 3.0

    plan = compute_formation_command_plan(
        leader_pos,
        leader_yaw,
        leader_vel_xy,
        leader_yaw_rate,
        start_offsets,
        goal_offsets,
        elapsed,
        duration,
    )
    assert plan["in_transition"] is False
    np.testing.assert_allclose(plan["local_offsets"], goal_offsets, atol=1e-12)
    np.testing.assert_allclose(
        plan["offset_rates"], np.zeros_like(goal_offsets), atol=1e-12
    )
    np.testing.assert_allclose(
        plan["offset_accels"], np.zeros_like(goal_offsets), atol=1e-12
    )
    np.testing.assert_allclose(
        plan["slot_positions"],
        compute_slot_positions(leader_pos, leader_yaw, goal_offsets),
        atol=1e-12,
        rtol=0,
    )
    zeros = np.zeros_like(goal_offsets)
    np.testing.assert_allclose(
        plan["slot_velocities"],
        compute_slot_velocities(
            leader_vel_xy, leader_yaw, leader_yaw_rate, goal_offsets, zeros
        ),
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        plan["slot_accelerations"],
        compute_slot_accelerations(
            np.zeros(2),
            leader_yaw,
            leader_yaw_rate,
            0.0,
            goal_offsets,
            zeros,
            zeros,
        ),
        atol=1e-12,
        rtol=0,
    )


def test_compute_formation_command_plan_invalid_inputs():
    offsets = np.zeros((2, 2))
    with pytest.raises(ValueError):
        compute_formation_command_plan(
            np.zeros(2),
            0.0,
            np.zeros(2),
            0.0,
            offsets,
            offsets,
            0.0,
            1.0,
            leader_accel_xy=np.zeros(3),
        )
    with pytest.raises(ValueError):
        compute_formation_command_plan(
            np.zeros(2),
            0.0,
            np.zeros(2),
            0.0,
            offsets,
            np.zeros((3, 2)),
            0.0,
            1.0,
        )
