"""Unit tests for formation metrics utilities."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from swarm_formation.core.metrics import (
    CSV_HEADER,
    ConvergenceTracker,
    MetricsCsvWriter,
    compute_formation_errors,
    compute_latency_stats,
    compute_min_uav_obstacle_clearance,
    compute_min_uav_uav_distance,
)


class TestComputeFormationErrors:
    def test_basic_errors(self):
        actual = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 1.0]])
        target = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
        per_uav, rms, max_err = compute_formation_errors(actual, target)
        np.testing.assert_allclose(per_uav, [0.0, 5.0, 0.0])
        assert rms == pytest.approx(math.sqrt(25.0 / 3.0))
        assert max_err == pytest.approx(5.0)

    def test_3d_positions(self):
        actual = np.array([[1.0, 2.0, 2.0]])
        target = np.array([[0.0, 0.0, 0.0]])
        per_uav, rms, max_err = compute_formation_errors(actual, target)
        np.testing.assert_allclose(per_uav, [3.0])
        assert rms == pytest.approx(3.0)
        assert max_err == pytest.approx(3.0)

    def test_empty_inputs(self):
        empty = np.empty((0, 3))
        per_uav, rms, max_err = compute_formation_errors(empty, empty)
        assert isinstance(per_uav, np.ndarray)
        assert per_uav.dtype == float
        assert per_uav.size == 0
        assert rms == 0.0
        assert max_err == 0.0

    def test_empty_lists(self):
        per_uav, rms, max_err = compute_formation_errors([], [])
        assert per_uav.size == 0
        assert rms == 0.0 and max_err == 0.0

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            compute_formation_errors(np.zeros((2, 3)), np.zeros((3, 3)))


class TestMinUavDistance:
    def test_pairwise_min(self):
        positions = np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 2.0]])
        assert compute_min_uav_uav_distance(positions) == pytest.approx(2.0)

    def test_single_and_empty(self):
        assert compute_min_uav_uav_distance(np.array([[1.0, 2.0]])) == float("inf")
        assert compute_min_uav_uav_distance(np.empty((0, 3))) == float("inf")
        assert compute_min_uav_uav_distance([]) == float("inf")


class TestMinUavObstacleClearance:
    def test_clearance(self):
        uavs = np.array([[0.0, 0.0], [10.0, 0.0]])
        obstacles = np.array([[1.0, 0.0], [5.0, 5.0]])
        radii = np.array([0.5, 1.0])
        # UAV0 -> obs0: 1.0 - 0.5 = 0.5 (minimum)
        # UAV0 -> obs1: sqrt(50) - 1.0
        # UAV1 -> obs0: 9.0 - 0.5
        # UAV1 -> obs1: sqrt(50) - 1.0
        expected = 0.5
        assert compute_min_uav_obstacle_clearance(uavs, obstacles, radii) == pytest.approx(expected)

    def test_negative_clearance_inside_obstacle(self):
        uavs = np.array([[0.0, 0.0]])
        obstacles = np.array([[0.1, 0.0]])
        radii = np.array([1.0])
        assert compute_min_uav_obstacle_clearance(uavs, obstacles, radii) == pytest.approx(-0.9)

    def test_empty_cases(self):
        uavs = np.array([[0.0, 0.0]])
        obstacles = np.array([[1.0, 0.0]])
        radii = np.array([0.5])
        assert compute_min_uav_obstacle_clearance(np.empty((0, 2)), obstacles, radii) == float("inf")
        assert compute_min_uav_obstacle_clearance(uavs, np.empty((0, 2)), []) == float("inf")
        assert compute_min_uav_obstacle_clearance([], [], []) == float("inf")

    def test_radius_count_mismatch_raises(self):
        with pytest.raises(ValueError):
            compute_min_uav_obstacle_clearance(
                np.zeros((1, 2)), np.zeros((2, 2)), np.array([0.5])
            )


class TestLatencyStats:
    def test_basic_stats(self):
        samples = [10.0, 20.0, 30.0, 40.0, 50.0]
        mean_ms, p99_ms = compute_latency_stats(samples)
        assert mean_ms == pytest.approx(30.0)
        assert p99_ms == pytest.approx(float(np.percentile(samples, 99)))

    def test_filters_non_finite(self):
        samples = [1.0, float("nan"), 3.0, float("inf"), float("-inf"), 2.0]
        mean_ms, p99_ms = compute_latency_stats(samples)
        assert mean_ms == pytest.approx(2.0)
        assert p99_ms == pytest.approx(float(np.percentile([1.0, 2.0, 3.0], 99)))

    def test_empty_and_all_nan(self):
        for samples in ([], [float("nan"), float("inf")]):
            mean_ms, p99_ms = compute_latency_stats(samples)
            assert math.isnan(mean_ms)
            assert math.isnan(p99_ms)


class TestConvergenceTracker:
    def test_requires_continuous_hold(self):
        tracker = ConvergenceTracker(threshold_m=0.3, hold_duration_s=1.0)
        assert tracker.update(0.1, 0.0) is False
        assert tracker.update(0.1, 0.5) is False
        assert tracker.update(0.1, 1.0) is True
        # Stays converged while below threshold.
        assert tracker.update(0.05, 1.5) is True

    def test_reset_on_threshold_or_above(self):
        tracker = ConvergenceTracker(threshold_m=0.3, hold_duration_s=1.0)
        assert tracker.update(0.1, 0.0) is False
        assert tracker.update(0.5, 0.6) is False
        assert tracker.update(0.1, 0.7) is False
        assert tracker.update(0.1, 1.6) is False
        assert tracker.update(0.1, 1.7) is True

    def test_exact_threshold_resets(self):
        tracker = ConvergenceTracker(threshold_m=0.3, hold_duration_s=1.0)
        assert tracker.update(0.1, 0.0) is False
        assert tracker.update(0.3, 0.5) is False
        assert tracker.update(0.1, 1.0) is False
        assert tracker.update(0.1, 1.5) is False
        assert tracker.update(0.1, 2.0) is True

    def test_non_finite_resets(self):
        tracker = ConvergenceTracker(threshold_m=0.3, hold_duration_s=1.0)
        assert tracker.update(0.1, 0.0) is False
        assert tracker.update(float("nan"), 0.5) is False
        assert tracker.update(0.1, 0.6) is False
        assert tracker.update(0.1, 1.6) is True
        assert tracker.update(float("inf"), 1.7) is False
        assert tracker.update(0.1, 1.8) is False
        assert tracker.update(0.1, 2.81) is True

    def test_zero_hold_converges_immediately(self):
        tracker = ConvergenceTracker(threshold_m=0.3, hold_duration_s=0.0)
        assert tracker.update(0.1, 5.0) is True

    def test_reset(self):
        tracker = ConvergenceTracker()
        tracker.update(0.1, 0.0)
        assert tracker.update(0.1, 1.0) is True
        tracker.reset()
        assert tracker.update(0.1, 1.1) is False
        assert tracker.update(0.1, 2.1) is True


class TestMetricsCsvWriter:
    def test_round_trip_with_tmp_path(self, tmp_path):
        csv_path = tmp_path / "nested" / "dir" / "metrics.csv"
        leader = {"id": 0, "pos": [1.0, 2.0, 3.0]}
        followers = [{"id": 1, "pos": [4.0, 5.0, 6.0]}]
        obstacles = [{"id": 7, "pos": [0.0, 0.0], "radius": 0.5}]

        with MetricsCsvWriter(str(csv_path)) as writer:
            writer.write_row(
                timestamp_s=1.25,
                formation_type="diamond",
                leader_id=0,
                term="T1",
                in_transition=False,
                converged=True,
                rms_error_m=0.12,
                max_error_m=0.25,
                min_uav_uav_m=2.0,
                min_uav_obs_m=1.5,
                latency_mean_ms=4.5,
                latency_p99_ms=8.0,
                leader=leader,
                followers=followers,
                obstacles=obstacles,
            )
            writer.write_row(
                timestamp_s=2.5,
                formation_type="line",
                leader_id=1,
                term="T2",
                in_transition=True,
                converged=False,
                rms_error_m=0.4,
                max_error_m=0.8,
                min_uav_uav_m=float("inf"),
                min_uav_obs_m=float("inf"),
                latency_mean_ms=float("nan"),
                latency_p99_ms=float("nan"),
                leader=None,
                followers=[],
                obstacles=[],
            )

        assert csv_path.exists()
        with open(csv_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))

        assert rows[0] == CSV_HEADER
        assert len(rows) == 3
        row1 = dict(zip(rows[0], rows[1]))
        assert float(row1["timestamp_s"]) == pytest.approx(1.25)
        assert row1["formation_type"] == "diamond"
        assert row1["leader_id"] == "0"
        assert row1["term"] == "T1"
        assert row1["in_transition"] == "False"
        assert row1["converged"] == "True"
        assert float(row1["rms_error_m"]) == pytest.approx(0.12)
        assert float(row1["max_error_m"]) == pytest.approx(0.25)
        assert float(row1["min_uav_uav_m"]) == pytest.approx(2.0)
        assert float(row1["min_uav_obs_m"]) == pytest.approx(1.5)
        assert float(row1["latency_mean_ms"]) == pytest.approx(4.5)
        assert float(row1["latency_p99_ms"]) == pytest.approx(8.0)
        assert json.loads(row1["leader_json"]) == leader
        assert json.loads(row1["followers_json"]) == followers
        assert json.loads(row1["obstacles_json"]) == obstacles

        row2 = dict(zip(rows[0], rows[2]))
        assert float(row2["timestamp_s"]) == pytest.approx(2.5)
        assert row2["formation_type"] == "line"
        assert row2["leader_id"] == "1"
        assert row2["term"] == "T2"
        assert row2["in_transition"] == "True"
        assert row2["converged"] == "False"
        assert math.isinf(float(row2["min_uav_uav_m"]))
        assert math.isinf(float(row2["min_uav_obs_m"]))
        assert math.isnan(float(row2["latency_mean_ms"]))
        assert math.isnan(float(row2["latency_p99_ms"]))
        assert json.loads(row2["leader_json"]) is None
        assert json.loads(row2["followers_json"]) == []
        assert json.loads(row2["obstacles_json"]) == []

    def test_flush_and_close(self, tmp_path):
        csv_path = tmp_path / "metrics.csv"
        writer = MetricsCsvWriter(str(csv_path))
        try:
            assert csv_path.exists()
            # Header is flushed on creation.
            with open(csv_path, newline="", encoding="utf-8") as fh:
                assert list(csv.reader(fh)) == [CSV_HEADER]

            writer.write_row(0.0, "line", 0, "T", False, False, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
            # Row is flushed immediately (readable before close).
            with open(csv_path, newline="", encoding="utf-8") as fh:
                assert len(list(csv.reader(fh))) == 2
        finally:
            writer.close()
            writer.close()  # idempotent

        with pytest.raises(ValueError):
            writer.write_row(1.0, "line", 0, "T", False, False, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

    def test_numpy_values_serialized(self, tmp_path):
        csv_path = tmp_path / "metrics.csv"
        with MetricsCsvWriter(str(csv_path)) as writer:
            writer.write_row(
                0.0,
                "diamond",
                np.int64(2),
                "T",
                False,
                False,
                0.5,
                0.5,
                1.0,
                1.0,
                1.0,
                1.0,
                leader=np.array([1.0, 2.0]),
                followers=[np.array([3.0, 4.0])],
                obstacles=(np.float64(1.5),),
            )
        with open(csv_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert json.loads(rows[0]["leader_json"]) == [1.0, 2.0]
        assert json.loads(rows[0]["followers_json"]) == [[3.0, 4.0]]
        assert json.loads(rows[0]["obstacles_json"]) == [1.5]
