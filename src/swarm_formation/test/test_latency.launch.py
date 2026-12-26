import os
import time
import unittest

import launch
import launch.actions
import launch.launch_description_sources
import launch_testing
import launch_testing.actions
import launch_testing.asserts
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TwistStamped
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_testing.actions import ReadyToTest
from swarm_formation.qos import is_zero_stamp, stamp_to_ns, telemetry_qos


def generate_test_description():
    follower_impl = os.environ.get("FOLLOWER_IMPL", "python")

    swarm_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("swarm_formation"),
                "launch",
                "swarm.launch.py",
            )
        ),
        launch_arguments={
            "num_followers": "4",
            "obstacles": "false",
            "rviz": "false",
            "scenario": "straight",
            "follower_impl": follower_impl,
            "domain_id": "41",
        }.items(),
    )

    return (
        launch.LaunchDescription(
            [
                SetEnvironmentVariable("ROS_DOMAIN_ID", "41"),
                SetEnvironmentVariable("OMP_NUM_THREADS", "1"),
                SetEnvironmentVariable("OPENBLAS_NUM_THREADS", "1"),
                swarm_launch,
                ReadyToTest(),
            ]
        ),
        {},
    )


class TestLatency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            rclpy.init()
        except Exception:
            pass

    @classmethod
    def tearDownClass(cls):
        try:
            rclpy.try_shutdown()
        except Exception:
            pass

    def test_leader_to_follower_latency(self):
        impl = os.environ.get("FOLLOWER_IMPL", "python")
        node = rclpy.create_node("test_latency_listener")
        samples = []
        first_recv_mono = None
        warmup_ns = 2_000_000_000

        def make_callback():
            def callback(msg):
                nonlocal first_recv_mono
                if is_zero_stamp(msg.header.stamp):
                    return
                recv_mono = time.monotonic_ns()
                if first_recv_mono is None:
                    first_recv_mono = recv_mono
                if recv_mono - first_recv_mono < warmup_ns:
                    return
                now_ns = time.time_ns()
                stamp_ns = stamp_to_ns(msg.header.stamp)
                latency_ms = max(0.0, (now_ns - stamp_ns) / 1e6)
                samples.append(latency_ms)

            return callback

        try:
            for i in range(1, 5):
                node.create_subscription(
                    TwistStamped,
                    f"/uav{i}/cmd_vel",
                    make_callback(),
                    telemetry_qos(),
                )

            deadline = time.monotonic() + 25.0
            while len(samples) < 1000 and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.05)

            self.assertGreaterEqual(len(samples), 1000)

            max_mean_ms = float(os.environ.get("MAX_MEAN_MS", "5.0"))
            max_p99_ms = float(os.environ.get("MAX_P99_MS", "20.0"))
            mean_ms = float(np.mean(samples))
            p99_ms = float(np.percentile(samples, 99))
            print(
                f"[test_latency:{impl}] n={len(samples)} "
                f"mean={mean_ms:.3f}ms (max {max_mean_ms:.1f}ms) "
                f"p99={p99_ms:.3f}ms (max {max_p99_ms:.1f}ms)"
            )
            self.assertLess(mean_ms, max_mean_ms)
            self.assertLess(p99_ms, max_p99_ms)
        finally:
            node.destroy_node()


@launch_testing.post_shutdown_test()
class TestProcessExit(unittest.TestCase):
    def test_exit_codes(self, proc_info):
        launch_testing.asserts.assertExitCodes(
            proc_info, allowable_exit_codes=[0]
        )
