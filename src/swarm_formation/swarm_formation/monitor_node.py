"""Monitor node: formation error, separation, clearance and latency telemetry."""

from collections import deque
import math, time, numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from swarm_interfaces.msg import FormationCommand, FormationMetrics, LeaderStatus, ObstacleArray
from swarm_formation.qos import telemetry_qos, formation_cmd_qos, status_qos, ros_time_to_float_s, stamp_to_ns, is_zero_stamp, yaw_from_quat
from swarm_formation.core.formation import compute_local_offsets, compute_slot_positions, evaluate_transition_offsets
from swarm_formation.core.metrics import ConvergenceTracker, MetricsCsvWriter, compute_formation_errors, compute_latency_stats, compute_min_uav_obstacle_clearance, compute_min_uav_uav_distance


class MonitorNode(Node):

    def __init__(self):
        super().__init__("monitor_node")
        defaults = {
            "num_followers": 4,
            "formation_type": "v",
            "spacing": 2.0,
            "v_angle_deg": 60.0,
            "publish_rate_hz": 10.0,
            "csv_path": "",
            "warmup_s": 2.0,
            "convergence_threshold_m": 0.3,
            "convergence_hold_s": 1.0,
            "odom_stale_s": 0.6,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        param = {name: self.get_parameter(name).value for name in defaults}

        self.num_followers = int(param["num_followers"])
        self.formation_type = str(param["formation_type"])
        self.spacing = float(param["spacing"])
        self.v_angle_deg = float(param["v_angle_deg"])
        self.warmup_s = float(param["warmup_s"])
        self.odom_stale_s = float(param["odom_stale_s"])
        csv_path = str(param["csv_path"])

        self.start_mono = time.monotonic()
        self.odom = {}  # id -> (x, y, z, yaw, recv_mono)
        self.latest_latency = {}
        self.latency_samples = deque(maxlen=5000)
        self.obstacles = []
        self.command = None
        self.current_term = 0
        self.current_epoch = -1
        # 0 is the initial leader until a status or command says otherwise.
        self.current_leader_id = 0
        self.tracker = ConvergenceTracker(
            float(param["convergence_threshold_m"]),
            float(param["convergence_hold_s"]))
        self.writer = MetricsCsvWriter(csv_path) if csv_path else None

        self.create_subscription(
            Odometry, "/leader/odom",
            lambda msg: self._on_odom(0, msg), telemetry_qos())
        for k in range(1, self.num_followers + 1):
            self.create_subscription(
                Odometry, f"/uav{k}/odom",
                lambda msg, i=k: self._on_odom(i, msg), telemetry_qos())
            self.create_subscription(
                TwistStamped, f"/uav{k}/cmd_vel",
                lambda msg, i=k: self._on_cmd_vel(i, msg), telemetry_qos())
        self.create_subscription(
            ObstacleArray, "/obstacles", self._on_obstacles, telemetry_qos())
        self.create_subscription(
            FormationCommand, "/swarm/formation_cmd",
            self._on_formation_cmd, formation_cmd_qos())
        self.create_subscription(
            LeaderStatus, "/swarm/leader_status",
            self._on_leader_status, status_qos())

        self.metrics_pub = self.create_publisher(
            FormationMetrics, "/swarm/metrics", status_qos())
        self.create_timer(1.0 / float(param["publish_rate_hz"]), self._on_timer)

    def _on_odom(self, uav_id, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.odom[uav_id] = (
            p.x, p.y, p.z,
            yaw_from_quat(q.x, q.y, q.z, q.w),
            time.monotonic())

    def _on_cmd_vel(self, uav_id, msg):
        if is_zero_stamp(msg.header.stamp):
            return
        now_ns = self.get_clock().now().nanoseconds
        latency_ms = max(0.0, (now_ns - stamp_to_ns(msg.header.stamp)) / 1e6)
        self.latest_latency[uav_id] = latency_ms
        if time.monotonic() - self.start_mono >= self.warmup_s:
            self.latency_samples.append(latency_ms)

    def _on_obstacles(self, msg):
        # Assumes ObstacleArray.obstacles[] with id, position (Point) and radius.
        self.obstacles = [
            {"id": o.id, "x": o.position.x, "y": o.position.y, "r": o.radius}
            for o in msg.obstacles]

    def _on_formation_cmd(self, msg):
        if msg.term < self.current_term or (
                msg.term == self.current_term and msg.epoch <= self.current_epoch):
            return
        self.current_term = int(msg.term)
        self.current_epoch = int(msg.epoch)
        self.current_leader_id = int(msg.leader_id)
        self.formation_type = msg.formation_type
        self.spacing = float(msg.spacing)
        self.command = {
            "uav_ids": [int(i) for i in msg.uav_ids],
            "start_offsets": np.array(
                [[p.x, p.y] for p in msg.start_offsets], dtype=float),
            "goal_offsets": np.array(
                [[p.x, p.y] for p in msg.goal_offsets], dtype=float),
            "start_time_s": ros_time_to_float_s(msg.start_time),
            "duration": float(msg.duration),
        }

    def _on_leader_status(self, msg):
        if (msg.term, -msg.leader_id) > (self.current_term, -self.current_leader_id):
            if msg.term > self.current_term:
                self.current_epoch = -1
            self.current_term = int(msg.term)
            self.current_leader_id = int(msg.leader_id)

    def _targets(self, active, now_s):
        """Return ({follower_id: slot_xy}, in_transition)."""
        leader = self.current_leader_id
        if leader not in active:
            return {}, False
        x, y, _, yaw, _ = active[leader]
        in_transition = False
        if self.command is None:
            ids = [i for i in sorted(active) if i != leader]
            if not ids:
                return {}, False
            offsets = compute_local_offsets(
                self.formation_type, len(ids), self.spacing, self.v_angle_deg)
        else:
            cmd = self.command
            ids = cmd["uav_ids"]
            if not ids:
                return {}, False
            offsets, _, _, in_transition = evaluate_transition_offsets(
                cmd["start_offsets"], cmd["goal_offsets"],
                now_s - cmd["start_time_s"], cmd["duration"])
        slots = compute_slot_positions(np.array([x, y], dtype=float), yaw, offsets)
        return {i: slot for i, slot in zip(ids, slots)
                if i in active and i != leader}, in_transition

    def _on_timer(self):
        now = self.get_clock().now()
        now_s = now.nanoseconds / 1e9
        mono = time.monotonic()
        active = {i: s for i, s in self.odom.items()
                  if mono - s[4] <= self.odom_stale_s and not self._landed(s)}

        targets, in_transition = self._targets(active, now_s)
        ids = sorted(targets)
        errors = []
        rms = max_err = math.nan
        if ids:
            positions = np.array([active[i][:2] for i in ids], dtype=float)
            slots = np.array([targets[i] for i in ids], dtype=float)
            errors, rms, max_err = compute_formation_errors(positions, slots)
        converged = bool(ids) and not in_transition and bool(
            self.tracker.update(rms, now_s))
        if not ids or in_transition:
            self.tracker.reset()

        air = np.array(
            [active[i][:2] for i in sorted(active)], dtype=float).reshape(-1, 2)
        min_uu = float(compute_min_uav_uav_distance(air))
        obs_pos = np.array(
            [(o["x"], o["y"]) for o in self.obstacles], dtype=float).reshape(-1, 2)
        obs_rad = np.array([o["r"] for o in self.obstacles], dtype=float)
        min_obs = float(compute_min_uav_obstacle_clearance(air, obs_pos, obs_rad))
        mean_ms, p99_ms = compute_latency_stats(list(self.latency_samples))

        msg = FormationMetrics()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.formation_type = self.formation_type
        msg.leader_id = int(self.current_leader_id)
        msg.term = int(self.current_term)
        msg.in_transition = bool(in_transition)
        msg.converged = converged
        msg.uav_ids = [int(i) for i in ids]
        msg.slot_errors = [float(e) for e in errors]
        msg.latency_ms = [float(self.latest_latency.get(i, math.nan)) for i in ids]
        msg.formation_error_rms = float(rms)
        msg.formation_error_max = float(max_err)
        msg.min_uav_uav_distance = min_uu
        msg.min_uav_obstacle_clearance = min_obs
        msg.latency_mean_ms = float(mean_ms)
        msg.latency_p99_ms = float(p99_ms)
        self.metrics_pub.publish(msg)

        if self.writer is None:
            return
        leader = {}
        if self.current_leader_id in active:
            x, y, _, yaw, _ = active[self.current_leader_id]
            leader = {"x": x, "y": y, "yaw": yaw}
        followers = [
            {"id": i, "x": active[i][0], "y": active[i][1], "yaw": active[i][3],
             "slot_x": float(targets[i][0]), "slot_y": float(targets[i][1]),
             "err": float(err)}
            for i, err in zip(ids, errors)]
        self.writer.write_row(
            timestamp_s=now_s, formation_type=msg.formation_type,
            leader_id=msg.leader_id, term=msg.term,
            in_transition=msg.in_transition, converged=msg.converged,
            rms_error_m=msg.formation_error_rms,
            max_error_m=msg.formation_error_max,
            min_uav_uav_m=min_uu, min_uav_obs_m=min_obs,
            latency_mean_ms=msg.latency_mean_ms,
            latency_p99_ms=msg.latency_p99_ms,
            leader=leader, followers=followers, obstacles=self.obstacles)

    @staticmethod
    def _landed(state):
        # Assumes a vehicle at or below 0.15 m altitude is on the ground.
        return state[2] <= 0.15

    def close_csv(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = MonitorNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError as exc:
        if rclpy.ok() and "Unable to convert call argument" not in str(exc):
            raise
    finally:
        if node is not None:
            node.close_csv()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
