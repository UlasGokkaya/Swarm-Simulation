"""launch_testing integration test: formation switch (/swarm/set_formation) + leader failover."""

import math
import os
import signal
import time
import unittest

import launch
import launch.actions
import launch.event_handlers
import launch_ros.actions
import launch_testing
import launch_testing.actions
import rclpy
from ament_index_python.packages import get_package_share_directory
from swarm_formation.qos import status_qos
from swarm_interfaces.msg import FormationMetrics, LeaderStatus
from swarm_interfaces.srv import SetFormation


def generate_test_description():
    follower_impl = os.environ.get("FOLLOWER_IMPL", "python")
    params_file = os.path.join(
        get_package_share_directory("swarm_formation"), "config", "swarm_params.yaml"
    )
    route_overrides = {"waypoints_flat": [0.0, 0.0, 100.0, 0.0], "loop": False}
    common = {"num_followers": 4, "formation_type": "v"}

    leader_pids = []
    leader_node = launch_ros.actions.Node(
        package="swarm_formation",
        executable="leader_node",
        name="leader_node",
        output="screen",
        parameters=[params_file, {**common, **route_overrides}],
    )

    follower_pkg = (
        "swarm_formation_cpp" if follower_impl == "cpp" else "swarm_formation"
    )
    actions = [
        launch.actions.SetEnvironmentVariable("ROS_DOMAIN_ID", "44"),
        launch.actions.SetEnvironmentVariable("OMP_NUM_THREADS", "1"),
        launch.actions.SetEnvironmentVariable("OPENBLAS_NUM_THREADS", "1"),
        launch_ros.actions.Node(
            package="swarm_formation",
            executable="sim_node",
            name="sim_node",
            output="screen",
            parameters=[params_file, common],
        ),
        launch.actions.RegisterEventHandler(
            launch.event_handlers.OnProcessStart(
                target_action=leader_node,
                on_start=lambda event, ctx: leader_pids.append(event.pid),
            )
        ),
        leader_node,
        launch_ros.actions.Node(
            package="swarm_formation",
            executable="formation_manager_node",
            name="formation_manager_node",
            output="screen",
            parameters=[params_file, common],
        ),
        launch_ros.actions.Node(
            package="swarm_formation",
            executable="monitor_node",
            name="monitor_node",
            output="screen",
            parameters=[params_file, {**common, "csv_path": ""}],
        ),
    ]
    for i in range(1, 5):
        actions.append(
            launch_ros.actions.Node(
                package=follower_pkg,
                executable="follower_node",
                name=f"follower_{i}",
                namespace=f"uav{i}",
                output="screen",
                parameters=[
                    params_file,
                    {
                        "uav_id": i,
                        "formation_index": i - 1,
                        "num_followers": 4,
                        "formation_type": "v",
                        **route_overrides,
                    },
                ],
            )
        )
    actions.append(launch_testing.actions.ReadyToTest())
    return launch.LaunchDescription(actions), {"leader_pids": leader_pids}


class TestFormationSwitchAndFailover(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.try_shutdown()

    def _spin_for(self, node, duration_s):
        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)

    def _call_set_formation(self, node, client, formation_type, spacing=2.0):
        req = SetFormation.Request()
        req.formation_type = formation_type
        req.spacing = float(spacing)
        fut = client.call_async(req)
        deadline = time.monotonic() + 5.0
        while not fut.done() and time.monotonic() < deadline and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
        self.assertTrue(fut.done(), f"SetFormation({formation_type}) timed out")
        resp = fut.result()
        self.assertTrue(
            resp.success, f"SetFormation({formation_type}) failed: {resp.message}"
        )
        return resp

    def test_switch_then_failover(self, leader_pids):
        impl = os.environ.get("FOLLOWER_IMPL", "python")
        node = rclpy.create_node("test_switch_failover_listener")
        metrics = []
        statuses = []

        node.create_subscription(
            FormationMetrics,
            "/swarm/metrics",
            lambda msg: metrics.append((time.monotonic(), msg)),
            status_qos(),
        )
        node.create_subscription(
            LeaderStatus,
            "/swarm/leader_status",
            lambda msg: statuses.append((time.monotonic(), msg)),
            status_qos(),
        )
        client = node.create_client(SetFormation, "/swarm/set_formation")
        min_uu = float("inf")

        def update_min_uu(start_idx=0):
            nonlocal min_uu
            for _, m in metrics[start_idx:]:
                d = float(m.min_uav_uav_distance)
                if math.isfinite(d) and d < min_uu:
                    min_uu = d

        try:
            self.assertTrue(
                client.wait_for_service(timeout_sec=10.0),
                "/swarm/set_formation service unavailable",
            )
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.05)
                if any(
                    math.isfinite(m.formation_error_rms)
                    and m.formation_error_rms < 0.3
                    for _, m in metrics
                ):
                    break
            self.assertTrue(
                any(
                    math.isfinite(m.formation_error_rms)
                    and m.formation_error_rms < 0.3
                    for _, m in metrics
                ),
                "Initial V formation did not converge",
            )

            # Switch to line
            resp_line = self._call_set_formation(node, client, "line", 2.0)
            self._spin_for(node, float(resp_line.transition_duration) + 2.5)
            update_min_uu()

            # Switch to diamond
            resp_diamond = self._call_set_formation(node, client, "diamond", 2.0)
            self._spin_for(node, float(resp_diamond.transition_duration) + 2.0)
            update_min_uu()

            # Trigger leader failover with SIGINT (clean exit code 0)
            self.assertTrue(leader_pids, "leader_node PID was not captured")
            status_start = len(statuses)
            metric_start = len(metrics)
            t_kill = time.monotonic()
            os.kill(leader_pids[0], signal.SIGINT)

            # Wait up to 15 s post-failover while monitoring election + reconvergence
            self._spin_for(node, 15.0)
            update_min_uu(metric_start)

            post_statuses = [
                (t - t_kill, s)
                for t, s in statuses[status_start:]
                if int(s.term) >= 1 and int(s.leader_id) != 0
            ]
            self.assertTrue(post_statuses, "No new leader elected after leader SIGINT")
            failover_t = post_statuses[0][0]
            self.assertLessEqual(
                failover_t, 2.5, f"Failover too slow: {failover_t:.2f}s"
            )
            max_term = max(int(s.term) for _, s in post_statuses)
            settled_leaders = {
                int(s.leader_id)
                for t_rel, s in post_statuses
                if t_rel >= 2.0 and int(s.term) == max_term
            }
            if not settled_leaders:
                settled_leaders = {int(post_statuses[-1][1].leader_id)}
            self.assertEqual(
                len(settled_leaders),
                1,
                f"Expected single agreed leader, got {settled_leaders}",
            )
            new_leader = next(iter(settled_leaders))

            post_rms = [
                float(m.formation_error_rms)
                for t, m in metrics[metric_start:]
                if t - t_kill >= 0.5
                and int(m.term) >= 1
                and math.isfinite(m.formation_error_rms)
            ]
            best_rms = min(post_rms) if post_rms else float("inf")
            final_rms = post_rms[-1] if post_rms else float("inf")
            print(
                f"[test_switch_failover:{impl}] new_leader={new_leader} "
                f"term={max_term} failover_t={failover_t:.2f}s "
                f"min_uav_uav={min_uu:.3f}m best_post_rms={best_rms:.4f}m "
                f"final_rms={final_rms:.4f}m"
            )
            self.assertGreater(min_uu, 1.0, f"UAV-UAV separation violated: {min_uu:.3f}m")
            self.assertLess(
                best_rms,
                0.3,
                f"Post-failover RMS did not converge <0.3m (best={best_rms:.4f}m, final={final_rms:.4f}m)",
            )
        finally:
            node.destroy_node()


@launch_testing.post_shutdown_test()
class TestProcessExit(unittest.TestCase):
    def test_exit_codes(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0])
