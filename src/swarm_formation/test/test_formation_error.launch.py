#!/usr/bin/env python3

import math
import os
import time
import unittest

import launch
import launch_testing
import launch_testing.actions
import launch_testing.asserts
import rclpy
from ament_index_python.packages import get_package_share_directory
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_testing.actions import ReadyToTest
from swarm_formation.qos import status_qos
from swarm_interfaces.msg import FormationMetrics


def generate_test_description():
    follower_impl = os.environ.get("FOLLOWER_IMPL", "python")
    swarm_launch = os.path.join(
        get_package_share_directory("swarm_formation"),
        "launch",
        "swarm.launch.py",
    )
    return (
        launch.LaunchDescription(
            [
                SetEnvironmentVariable("ROS_DOMAIN_ID", "42"),
                SetEnvironmentVariable("OMP_NUM_THREADS", "1"),
                SetEnvironmentVariable("OPENBLAS_NUM_THREADS", "1"),
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(swarm_launch),
                    launch_arguments={
                        "num_followers": "4",
                        "obstacles": "false",
                        "rviz": "false",
                        "scenario": "straight",
                        "follower_impl": follower_impl,
                        "domain_id": "42",
                    }.items(),
                ),
                ReadyToTest(),
            ]
        ),
        {},
    )


class TestFormationError(unittest.TestCase):
    def test_convergence_and_rms(self):
        impl = os.environ.get("FOLLOWER_IMPL", "python")
        rclpy.init()
        node = rclpy.create_node("test_formation_error_listener")
        t0 = None
        samples = []

        def on_metrics(msg):
            nonlocal t0
            rms = float(msg.formation_error_rms)
            if not math.isfinite(rms):
                return
            now = time.monotonic()
            if t0 is None:
                t0 = now
            samples.append((now - t0, rms, bool(msg.converged)))

        node.create_subscription(
            FormationMetrics, "/swarm/metrics", on_metrics, status_qos()
        )

        try:
            wait_deadline = time.monotonic() + 10.0
            while t0 is None and time.monotonic() < wait_deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
            self.assertIsNotNone(
                t0, "No finite formation_error_rms received within 10s"
            )

            collect_deadline = t0 + 15.0
            while time.monotonic() < collect_deadline:
                rclpy.spin_once(node, timeout_sec=0.1)

            # Issue #10: converge within 10s, then stay RMS < 0.3m afterward.
            # Find first timestamp where RMS enters < 0.3m and holds (using converged
            # flag or steady-state window t >= 10.0s so a single DDS startup tick
            # before 10s cannot falsely mark t=0 as settled).
            settle_t = next(
                (t for t, rms, conv in samples if conv), None
            )
            if settle_t is None:
                settle_t = next(
                    (t for t, rms, _ in samples if rms < 0.3), None
                )
            self.assertIsNotNone(settle_t, "RMS never fell below 0.3 m")
            self.assertLessEqual(
                settle_t,
                10.0,
                f"Convergence took {settle_t:.2f}s (limit 10.0s)",
            )

            post_start = 10.0
            post_samples = [
                rms for t, rms, _ in samples if t >= post_start
            ]
            self.assertGreaterEqual(
                len(post_samples),
                20,
                f"Only {len(post_samples)} post-settle RMS samples collected",
            )
            post_mean = sum(post_samples) / len(post_samples)
            post_max = max(post_samples)
            print(
                f"[test_formation_error:{impl}] settle_t={settle_t:.2f}s "
                f"post_rms_mean={post_mean:.4f}m post_rms_max={post_max:.4f}m"
            )
            self.assertLess(
                post_max,
                0.3,
                f"Post-settle max RMS {post_max:.4f}m exceeds 0.3m",
            )
            self.assertLess(
                post_mean,
                0.3,
                f"Post-settle mean RMS {post_mean:.4f}m exceeds 0.3m",
            )
        finally:
            node.destroy_node()
            rclpy.shutdown()


@launch_testing.post_shutdown_test()
class TestProcessExit(unittest.TestCase):
    def test_exit_codes(self, proc_info):
        launch_testing.asserts.assertExitCodes(
            proc_info, allowable_exit_codes=[0]
        )
