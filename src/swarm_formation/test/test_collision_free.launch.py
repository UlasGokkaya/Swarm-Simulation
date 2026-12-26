import math
import os
import time
import unittest

import rclpy
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
import launch_testing
from launch_testing.actions import ReadyToTest
from swarm_interfaces.msg import FormationMetrics
from swarm_formation.qos import status_qos


def generate_test_description():
    follower_impl = os.environ.get("FOLLOWER_IMPL", "python")
    swarm_launch = os.path.join(
        get_package_share_directory("swarm_formation"), "launch", "swarm.launch.py"
    )
    return (
        LaunchDescription(
            [
                SetEnvironmentVariable("ROS_DOMAIN_ID", "43"),
                SetEnvironmentVariable("OMP_NUM_THREADS", "1"),
                SetEnvironmentVariable("OPENBLAS_NUM_THREADS", "1"),
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(swarm_launch),
                    launch_arguments={
                        "num_followers": "4",
                        "obstacles": "true",
                        "rviz": "false",
                        "scenario": "collision",
                        "follower_impl": follower_impl,
                        "domain_id": "43",
                    }.items(),
                ),
                ReadyToTest(),
            ]
        ),
        {},
    )


class TestCollisionFree(unittest.TestCase):
    def test_dynamic_obstacle_avoidance_and_reconvergence(self):
        impl = os.environ.get("FOLLOWER_IMPL", "python")
        rclpy.init()
        node = rclpy.create_node("test_collision_free_listener")
        msg_state = {"count": 0, "latest": None}

        def _metrics_cb(msg):
            msg_state["count"] += 1
            msg_state["latest"] = msg

        sub = node.create_subscription(
            FormationMetrics, "/swarm/metrics", _metrics_cb, status_qos()
        )
        duration = 32.0
        processed = 0
        try:
            def _rms(msg):
                return float(msg.formation_error_rms)

            t0 = None
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.05)
                if msg_state["count"] != processed and msg_state["latest"] is not None:
                    processed = msg_state["count"]
                    if math.isfinite(_rms(msg_state["latest"])):
                        t0 = time.monotonic()
                        break
            self.assertIsNotNone(t0, "No finite FormationMetrics sample within 10 s")

            n = 0
            min_uu = float("inf")
            min_obs = float("inf")
            t_last_close = -1.0
            close_seen = False
            final_rms = float("nan")
            rms_samples = []

            def process(msg, now):
                nonlocal n, min_uu, min_obs, t_last_close, close_seen, final_rms
                t_rel = now - t0
                n += 1
                rms = _rms(msg)
                if math.isfinite(rms):
                    final_rms = rms
                    rms_samples.append((t_rel, rms))
                uu = float(msg.min_uav_uav_distance)
                if math.isfinite(uu) and uu < min_uu:
                    min_uu = uu
                obs = float(msg.min_uav_obstacle_clearance)
                if math.isfinite(obs):
                    if obs < min_obs:
                        min_obs = obs
                    if obs < 3.0:
                        close_seen = True
                        t_last_close = t_rel

            process(msg_state["latest"], t0)
            end_time = t0 + duration
            while True:
                now = time.monotonic()
                if now >= end_time:
                    break
                rclpy.spin_once(node, timeout_sec=0.05)
                if msg_state["count"] != processed and msg_state["latest"] is not None:
                    processed = msg_state["count"]
                    now = time.monotonic()
                    if now <= end_time:
                        process(msg_state["latest"], now)

            reconverged = False
            for t_rel, rms in rms_samples:
                if rms >= 0.3:
                    continue
                if close_seen:
                    if t_rel > t_last_close and (
                        t_rel - t_last_close <= 10.0
                        or t_rel >= duration - 5.0
                    ):
                        reconverged = True
                        break
                elif t_rel >= duration - 5.0:
                    reconverged = True
                    break

            print(
                f"[test_collision_free:{impl}] samples={n} "
                f"min_uav_uav={min_uu:.3f}m min_uav_obs={min_obs:.3f}m "
                f"last_close={t_last_close:.2f}s final_rms={final_rms:.4f}m"
            )
            self.assertGreaterEqual(n, 100)
            self.assertGreater(min_obs, 0.5)
            self.assertGreater(min_uu, 1.0)
            self.assertTrue(reconverged, "No RMS < 0.3 m after last obstacle close")
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


@launch_testing.post_shutdown_test()
class TestProcessExit(unittest.TestCase):
    def test_exit_codes(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0])
