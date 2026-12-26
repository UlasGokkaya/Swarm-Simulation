"""Formation metrics utilities (pure Python + NumPy + stdlib)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np


CSV_HEADER = [
    "timestamp_s",
    "formation_type",
    "leader_id",
    "term",
    "in_transition",
    "converged",
    "rms_error_m",
    "max_error_m",
    "min_uav_uav_m",
    "min_uav_obs_m",
    "latency_mean_ms",
    "latency_p99_ms",
    "leader_json",
    "followers_json",
    "obstacles_json",
]


def _as_positions_array(positions: Any) -> np.ndarray:
    arr = np.asarray(positions, dtype=float)
    if arr.size == 0:
        return np.empty((0, 0), dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def compute_formation_errors(
    actual_positions: Any, target_positions: Any
) -> tuple[np.ndarray, float, float]:
    """Compute per-UAV Euclidean errors, RMS error, and max error.

    Empty inputs return ``(np.array([], dtype=float), 0.0, 0.0)``.
    """
    actual = np.asarray(actual_positions, dtype=float)
    target = np.asarray(target_positions, dtype=float)
    if actual.size == 0 or target.size == 0:
        return np.array([], dtype=float), 0.0, 0.0

    if actual.ndim == 1:
        actual = actual.reshape(1, -1)
    if target.ndim == 1:
        target = target.reshape(1, -1)

    if actual.shape != target.shape:
        raise ValueError(
            f"actual_positions shape {actual.shape} does not match "
            f"target_positions shape {target.shape}"
        )

    per_uav = np.linalg.norm(actual - target, axis=1)
    if per_uav.size == 0:
        return np.array([], dtype=float), 0.0, 0.0
    rms = float(np.sqrt(np.mean(np.square(per_uav))))
    max_err = float(np.max(per_uav))
    return per_uav, rms, max_err


def compute_min_uav_uav_distance(positions: Any) -> float:
    """Minimum pairwise center-to-center distance between UAVs.

    Returns ``float('inf')`` when fewer than 2 positions are given.
    """
    arr = _as_positions_array(positions)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return float("inf")

    n = arr.shape[0]
    min_dist = float("inf")
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(arr[i] - arr[j]))
            if d < min_dist:
                min_dist = d
    return min_dist


def compute_min_uav_obstacle_clearance(
    uav_positions: Any, obstacle_positions: Any, obstacle_radii: Any
) -> float:
    """Minimum clearance ``||p_uav - p_obs|| - radius`` over all pairs.

    Returns ``float('inf')`` if either UAVs or obstacles are empty.
    """
    uavs = _as_positions_array(uav_positions)
    obstacles = _as_positions_array(obstacle_positions)
    if uavs.size == 0 or obstacles.size == 0:
        return float("inf")

    radii = np.asarray(obstacle_radii, dtype=float).reshape(-1)
    if radii.shape[0] != obstacles.shape[0]:
        raise ValueError(
            f"obstacle_radii length {radii.shape[0]} does not match "
            f"number of obstacles {obstacles.shape[0]}"
        )

    diff = uavs[:, None, :] - obstacles[None, :, :]
    dists = np.linalg.norm(diff, axis=2)
    clearances = dists - radii[None, :]
    return float(np.min(clearances))


def compute_latency_stats(samples_ms: Iterable[float]) -> tuple[float, float]:
    """Return ``(mean_ms, p99_ms)`` over finite latency samples.

    Non-finite samples are ignored. Returns ``(nan, nan)`` when no finite
    samples remain.
    """
    arr = np.asarray(list(samples_ms), dtype=float).reshape(-1)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan"), float("nan")
    mean_ms = float(np.mean(finite))
    p99_ms = float(np.percentile(finite, 99))
    return mean_ms, p99_ms


class ConvergenceTracker:
    """Tracks whether RMS error stays below a threshold long enough."""

    def __init__(self, threshold_m: float = 0.3, hold_duration_s: float = 1.0):
        self.threshold_m = float(threshold_m)
        self.hold_duration_s = float(hold_duration_s)
        self._hold_start_s: Optional[float] = None
        self._converged: bool = False

    @property
    def converged(self) -> bool:
        return self._converged

    def reset(self) -> None:
        self._hold_start_s = None
        self._converged = False

    def update(self, rms_error: float, timestamp_s: float) -> bool:
        """Update convergence state; return True once converged.

        The hold timer resets whenever ``rms_error`` is non-finite or
        ``rms_error >= threshold_m``. Once the error stays strictly below
        the threshold for at least ``hold_duration_s`` seconds, returns True
        on that and subsequent updates until the state is broken again.
        """
        rms = float(rms_error)
        ts = float(timestamp_s)

        if not math.isfinite(rms) or not math.isfinite(ts) or rms >= self.threshold_m:
            self._hold_start_s = None
            self._converged = False
            return False

        if self._hold_start_s is None or ts < self._hold_start_s:
            self._hold_start_s = ts

        elapsed = ts - self._hold_start_s
        if elapsed >= self.hold_duration_s:
            self._converged = True
        return self._converged


class MetricsCsvWriter:
    """Writes formation metrics rows to a CSV file, flushing each row."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(CSV_HEADER)
        self._file.flush()
        self._closed = False

    @staticmethod
    def _json_dumps(value: Any) -> str:
        if value is None:
            return "null"

        def _default(obj: Any) -> Any:
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.floating, np.integer)):
                return obj.item()
            if isinstance(obj, (set, tuple)):
                return list(obj)
            raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

        return json.dumps(value, default=_default, allow_nan=True)

    def write_row(
        self,
        timestamp_s: float,
        formation_type: str,
        leader_id: Any,
        term: Any,
        in_transition: bool,
        converged: bool,
        rms_error_m: float,
        max_error_m: float,
        min_uav_uav_m: float,
        min_uav_obs_m: float,
        latency_mean_ms: float,
        latency_p99_ms: float,
        leader: Any = None,
        followers: Any = None,
        obstacles: Any = None,
    ) -> None:
        if self._closed:
            raise ValueError("MetricsCsvWriter is closed")
        self._writer.writerow(
            [
                timestamp_s,
                formation_type,
                leader_id,
                term,
                in_transition,
                converged,
                rms_error_m,
                max_error_m,
                min_uav_uav_m,
                min_uav_obs_m,
                latency_mean_ms,
                latency_p99_ms,
                self._json_dumps(leader),
                self._json_dumps(followers),
                self._json_dumps(obstacles),
            ]
        )
        self._file.flush()

    def close(self) -> None:
        if not self._closed:
            self._file.flush()
            self._file.close()
            self._closed = True

    def __enter__(self) -> "MetricsCsvWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
