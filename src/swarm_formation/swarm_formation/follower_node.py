"""Event-driven formation follower with failover and formation switching."""
from __future__ import annotations

import math
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from builtin_interfaces.msg import Duration
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from visualization_msgs.msg import Marker, MarkerArray

try:
    from swarm_formation.msg import ObstacleArray, FormationCommand, LeaderStatus
except Exception:  # pragma: no cover - alternate message package layout
    try:
        from swarm_interfaces.msg import ObstacleArray, FormationCommand, LeaderStatus
    except Exception:
        try:
            from swarm_msgs.msg import ObstacleArray, FormationCommand, LeaderStatus
        except Exception:
            from swarm_formation_msgs.msg import (
                ObstacleArray,
                FormationCommand,
                LeaderStatus,
            )

from .core.formation import (
    VALID_FORMATIONS,
    compute_local_offsets,
    compute_slot_accelerations,
    compute_slot_positions,
    compute_slot_velocities,
    compute_transition_duration,
    evaluate_transition_offsets,
)
from .core.apf import (
    APFParams,
    Threat,
    apply_closing_speed_barrier,
    compute_follower_command,
    extrapolate_threat,
)
from .core.kinematics import (
    body_to_world_vel,
    compute_leader_waypoint_cmd,
    saturate_velocity,
    wrap_angle,
)
from .qos import (
    formation_cmd_qos,
    marker_qos,
    quat_from_yaw,
    ros_time_to_float_s,
    status_qos,
    telemetry_qos,
    yaw_from_quat,
)


def _extract_xy(value):
    """Extract a 2-vector from a Point/Vector3-like or array-like object."""
    if value is None:
        return None
    if hasattr(value, "x") and hasattr(value, "y"):
        try:
            return np.array([float(value.x), float(value.y)], dtype=float)
        except Exception:
            return None
    try:
        arr = np.asarray(value, dtype=float).ravel()
        if arr.size >= 2:
            return arr[:2].copy()
    except Exception:
        pass
    return None


class FollowerNode(Node):
    def __init__(self) -> None:
        super().__init__("follower_node")

        # ---------------- parameters ----------------
        self.uav_id = int(self._p("uav_id", 1))
        self.formation_index = int(self._p("formation_index", 0))
        self.num_followers = int(self._p("num_followers", 4))
        self.formation_type = str(self._p("formation_type", "v"))
        self.spacing = float(self._p("spacing", 2.0))
        self.v_angle_deg = float(self._p("v_angle_deg", 60.0))
        self.dt = float(self._p("dt", 0.02))
        self.k_att = float(self._p("k_att", 1.0))
        self.k_ff = float(self._p("k_ff", 1.0))
        self.k_yaw = float(self._p("k_yaw", 1.5))
        self.tau = float(self._p("tau", 0.25))
        self.obs_d0 = float(self._p("obs_d0", 3.0))
        self.obs_k_rep = float(self._p("obs_k_rep", 1.5))
        self.obs_barrier_margin = float(self._p("obs_barrier_margin", 0.8))
        self.obs_safety_radius = float(self._p("obs_safety_radius", 0.5))
        self.uav_d0 = float(self._p("uav_d0", 1.8))
        self.uav_k_rep = float(self._p("uav_k_rep", 1.0))
        self.uav_barrier_margin = float(self._p("uav_barrier_margin", 1.3))
        self.rep_cap = float(self._p("rep_cap", 2.0))
        self.tan_cap = float(self._p("tan_cap", 1.0))
        self.dist_floor = float(self._p("dist_floor", 0.1))
        self.barrier_range = float(self._p("barrier_range", 3.0))
        self.barrier_alpha = float(self._p("barrier_alpha", 1.0))
        self.v_max = float(self._p("v_max", 3.0))
        self.a_max = float(self._p("a_max", 4.0))
        self.leader_speed = float(self._p("leader_speed", 1.0))
        self.yaw_rate_max = float(self._p("yaw_rate_max", 0.2))
        self.yaw_accel_max = float(self._p("yaw_accel_max", 0.3))
        self.acceptance_radius = float(self._p("acceptance_radius", 1.5))
        self.loop = bool(self._p("loop", True))
        self.waypoints_flat = list(
            self._p(
                "waypoints_flat",
                [0.0, 0.0, 25.0, 0.0, 45.0, 12.0, 45.0, 32.0, 20.0, 35.0, 0.0, 18.0],
            )
        )
        self.leader_timeout_s = float(self._p("leader_timeout_s", 0.5))
        self.dead_reckon_s = float(self._p("dead_reckon_s", 2.0))
        self.candidate_max_age_s = float(self._p("candidate_max_age_s", 0.3))
        self.publish_markers = bool(self._p("publish_markers", True))

        self.num_followers = max(self.num_followers, self.uav_id)
        self.formation_index = max(0, min(self.formation_index, self.num_followers - 1))
        if self.formation_type not in VALID_FORMATIONS:
            self.formation_type = "v"

        n_wp = len(self.waypoints_flat) // 2
        if n_wp > 0:
            self.waypoints = np.asarray(
                self.waypoints_flat[: 2 * n_wp], dtype=float
            ).reshape((n_wp, 2))
        else:
            self.waypoints = np.zeros((0, 2), dtype=float)

        self.apf_params = APFParams(
            k_att=self.k_att,
            k_ff=self.k_ff,
            tau=self.tau,
            k_yaw=self.k_yaw,
            obs_d0=self.obs_d0,
            obs_k_rep=self.obs_k_rep,
            obs_barrier_margin=self.obs_barrier_margin,
            obs_safety_radius=self.obs_safety_radius,
            uav_d0=self.uav_d0,
            uav_k_rep=self.uav_k_rep,
            uav_barrier_margin=self.uav_barrier_margin,
            rep_cap=self.rep_cap,
            tan_cap=self.tan_cap,
            dist_floor=self.dist_floor,
            barrier_range=self.barrier_range,
            barrier_alpha=self.barrier_alpha,
            v_max=self.v_max,
            a_max=self.a_max,
            dt=self.dt,
            max_extrap_dt=0.1,
        )

        # ---------------- state ----------------
        self.state = "TRACKING"
        self.current_term = 0
        self.current_epoch = -1
        self.active_leader_id = 0
        self.last_leader_odom_mono = time.monotonic()
        self.lost_start_mono = None
        self.last_waypoint_index = 0

        default_offsets = compute_local_offsets(
            self.formation_type, self.num_followers, self.spacing, self.v_angle_deg
        )
        self.start_offsets = default_offsets.copy()
        self.goal_offsets = default_offsets.copy()
        self.transition_start_s = 0.0
        self.transition_duration = 0.0
        self.current_offsets = default_offsets.copy()
        self.active_uav_ids = list(range(1, self.num_followers + 1))

        self.odoms = {}
        self.obstacle_threats = []
        self.obstacle_recv_mono = 0.0

        self.prev_vel_cmd = np.zeros(2, dtype=float)
        self.tangent_sides = {}
        self.debug = {
            "attractive": np.zeros(2, dtype=float),
            "repulsive": np.zeros(2, dtype=float),
            "tangential": np.zeros(2, dtype=float),
            "total": np.zeros(2, dtype=float),
        }

        self.leader_filter_id = None
        self.leader_vel_filt = None
        self.leader_accel = np.zeros(2, dtype=float)
        self.leader_prev_mono = None
        self.leader_yaw_rate_prev = None
        self.leader_yaw_accel = 0.0

        self.dr_valid = False
        self.dr_pos = np.zeros(2, dtype=float)
        self.dr_yaw = 0.0
        self.dr_vel = np.zeros(2, dtype=float)
        self.dr_yaw_rate = 0.0
        self.dr_last_mono = 0.0

        self._marker_slot = None
        self._marker_self = None
        self._marker_force = None

        # ---------------- interfaces ----------------
        self.cmd_pub = self.create_publisher(
            TwistStamped, f"/uav{self.uav_id}/cmd_vel", telemetry_qos()
        )
        self.status_pub = self.create_publisher(
            LeaderStatus, "/swarm/leader_status", status_qos()
        )
        self.marker_pub = self.create_publisher(
            MarkerArray, f"/uav{self.uav_id}/markers", marker_qos()
        )

        self.create_subscription(
            Odometry,
            "/leader/odom",
            lambda msg: self._odom_cb(msg, 0),
            telemetry_qos(),
        )
        for k in range(1, self.num_followers + 1):
            self.create_subscription(
                Odometry,
                f"/uav{k}/odom",
                lambda msg, vid=k: self._odom_cb(msg, vid),
                telemetry_qos(),
            )
        self.create_subscription(
            ObstacleArray, "/obstacles", self._obstacles_cb, telemetry_qos()
        )
        self.create_subscription(
            FormationCommand,
            "/swarm/formation_cmd",
            self._formation_cmd_cb,
            formation_cmd_qos(),
        )
        self.create_subscription(
            LeaderStatus,
            "/swarm/leader_status",
            self._leader_status_cb,
            status_qos(),
        )

        self.create_timer(0.05, self._watchdog_cb)
        self.create_timer(0.1, self._status_timer_cb)
        self.create_timer(0.2, self._marker_timer_cb)

        self._pub_leader_status()  # harmless initial status only if leading later

    # ---------------- helpers ----------------
    def _p(self, name, default):
        if not self.has_parameter(name):
            self.declare_parameter(name, default)
        return self.get_parameter(name).value

    def _now_ros_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _slot_row(self, offsets: np.ndarray) -> int:
        rows = int(offsets.shape[0]) if offsets is not None else 0
        if rows <= 0:
            return 0
        if self.uav_id in self.active_uav_ids:
            idx = self.active_uav_ids.index(self.uav_id)
            if 0 <= idx < rows:
                return idx
        return max(0, min(self.formation_index, rows - 1))

    def _current_offsets(self, now_s: float):
        if self.transition_duration <= 0.0:
            return (
                self.goal_offsets.copy(),
                np.zeros_like(self.goal_offsets),
                np.zeros_like(self.goal_offsets),
                False,
            )
        elapsed = now_s - self.transition_start_s
        return evaluate_transition_offsets(
            self.start_offsets,
            self.goal_offsets,
            elapsed,
            self.transition_duration,
        )

    def _reset_leader_filter(self) -> None:
        self.leader_filter_id = None
        self.leader_vel_filt = None
        self.leader_accel = np.zeros(2, dtype=float)
        self.leader_prev_mono = None
        self.leader_yaw_rate_prev = None
        self.leader_yaw_accel = 0.0

    def _update_leader_accel(self, entry, now_mono: float) -> None:
        if self.leader_filter_id != self.active_leader_id or self.leader_vel_filt is None:
            self.leader_filter_id = self.active_leader_id
            self.leader_vel_filt = entry["vel"].copy()
            self.leader_prev_mono = now_mono
            self.leader_yaw_rate_prev = entry["yaw_rate"]
            self.leader_accel = np.zeros(2, dtype=float)
            self.leader_yaw_accel = 0.0
            return
        dt_fd = max(now_mono - float(self.leader_prev_mono or now_mono), 1e-3)
        if self.tau > 0.0:
            alpha = self.dt / (self.tau + self.dt)
        else:
            alpha = 1.0
        new_filt = alpha * entry["vel"] + (1.0 - alpha) * self.leader_vel_filt
        acc = (new_filt - self.leader_vel_filt) / dt_fd
        norm = float(np.linalg.norm(acc))
        if norm > self.a_max and norm > 0.0:
            acc = acc * (self.a_max / norm)
        self.leader_vel_filt = new_filt
        self.leader_accel = acc
        prev_yaw_rate = float(self.leader_yaw_rate_prev or 0.0)
        yaw_acc = (entry["yaw_rate"] - prev_yaw_rate) / dt_fd
        yaw_acc = float(np.clip(yaw_acc, -2.0, 2.0))
        self.leader_yaw_accel = yaw_acc
        self.leader_yaw_rate_prev = entry["yaw_rate"]
        self.leader_prev_mono = now_mono

    def _extrapolated_obstacles(self, now_mono: float, max_extrap: float = 0.1):
        age = max(0.0, now_mono - self.obstacle_recv_mono)
        return [
            extrapolate_threat(t, age, max_extrap_dt=max_extrap)
            for t in self.obstacle_threats
        ]

    def _current_threats(self, now_mono: float):
        threats = self._extrapolated_obstacles(now_mono)
        for k, entry in self.odoms.items():
            if int(k) == self.uav_id:
                continue
            age = now_mono - float(entry["recv_mono"])
            if age > self.dead_reckon_s:
                continue
            t = Threat(
                id=int(k),
                position=entry["pos"].copy(),
                velocity=entry["vel"].copy(),
                radius=0.0,
                is_obstacle=False,
            )
            threats.append(extrapolate_threat(t, age, max_extrap_dt=0.1))
        return threats

    def _publish_twist(
        self,
        vel_cmd: np.ndarray,
        yaw_cmd: float,
        zero_stamp: bool,
        header_stamp=None,
    ) -> None:
        msg = TwistStamped()
        msg.header.frame_id = "map"
        if zero_stamp:
            msg.header.stamp.sec = 0
            msg.header.stamp.nanosec = 0
        elif header_stamp is not None:
            msg.header.stamp.sec = int(header_stamp.sec)
            msg.header.stamp.nanosec = int(header_stamp.nanosec)
        else:
            msg.header.stamp = self.get_clock().now().to_msg()
        msg.twist.linear.x = float(vel_cmd[0])
        msg.twist.linear.y = float(vel_cmd[1])
        msg.twist.linear.z = 0.0
        msg.twist.angular.z = float(yaw_cmd)
        self.cmd_pub.publish(msg)

    def _publish_follower_command(
        self,
        slot_pos: np.ndarray,
        slot_vel: np.ndarray,
        slot_accel: np.ndarray,
        leader_yaw: float,
        now_mono: float,
        zero_stamp: bool,
        header_stamp=None,
    ):
        entry = self.odoms.get(self.uav_id)
        if entry is not None:
            pos = np.asarray(entry["pos"], dtype=float)
            yaw = float(entry["yaw"])
        else:
            pos = np.asarray(slot_pos, dtype=float).copy()
            yaw = float(leader_yaw)

        threats = self._current_threats(now_mono)
        vel_cmd, yaw_cmd, sides, debug = compute_follower_command(
            self.uav_id,
            pos,
            yaw,
            self.prev_vel_cmd,
            np.asarray(slot_pos, dtype=float),
            np.asarray(slot_vel, dtype=float),
            np.asarray(slot_accel, dtype=float),
            float(leader_yaw),
            threats,
            self.apf_params,
            self.tangent_sides,
        )
        self.prev_vel_cmd = np.asarray(vel_cmd, dtype=float).copy()
        self.tangent_sides = sides
        self.debug = debug
        self._marker_slot = np.asarray(slot_pos, dtype=float).ravel()[:2].copy()
        self._marker_self = pos.ravel()[:2].copy()
        self._marker_force = np.asarray(debug["total"], dtype=float).reshape(2).copy()
        self._publish_twist(vel_cmd, yaw_cmd, zero_stamp, header_stamp=header_stamp)
        return vel_cmd, yaw_cmd

    def _compute_tracking_slots(self, leader_pos, leader_yaw, leader_vel, leader_yaw_rate,
                                leader_accel, leader_yaw_accel, now_s):
        offsets, rates, accels, _ = self._current_offsets(now_s)
        self.current_offsets = offsets
        self._marker_slot = None
        slots_pos = compute_slot_positions(leader_pos, leader_yaw, offsets)
        slots_vel = compute_slot_velocities(
            leader_vel, leader_yaw, leader_yaw_rate, offsets, rates
        )
        slots_acc = compute_slot_accelerations(
            leader_accel,
            leader_yaw,
            leader_yaw_rate,
            leader_yaw_accel,
            offsets,
            rates,
            accels,
        )
        row = self._slot_row(offsets)
        return slots_pos[row], slots_vel[row], slots_acc[row]

    # ---------------- callbacks ----------------
    def _odom_cb(self, msg, vehicle_id: int) -> None:
        now_mono = time.monotonic()
        try:
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            pos = np.array([float(p.x), float(p.y)], dtype=float)
            yaw = float(yaw_from_quat(float(q.x), float(q.y), float(q.z), float(q.w)))
            lin = msg.twist.twist.linear
            vel_body = np.array([float(lin.x), float(lin.y)], dtype=float)
            vel = body_to_world_vel(vel_body, yaw)
            yaw_rate = float(msg.twist.twist.angular.z)
            if not (
                np.all(np.isfinite(pos))
                and np.all(np.isfinite(vel))
                and math.isfinite(yaw)
                and math.isfinite(yaw_rate)
            ):
                return
        except Exception:
            return

        entry = {
            "pos": pos,
            "yaw": yaw,
            "vel": vel,
            "yaw_rate": yaw_rate,
            "recv_mono": now_mono,
        }
        self.odoms[vehicle_id] = entry

        if vehicle_id == self.active_leader_id and self.state == "TRACKING":
            self.last_leader_odom_mono = now_mono
            self._update_leader_accel(entry, now_mono)
            now_s = self._now_ros_s()
            slot_pos, slot_vel, slot_acc = self._compute_tracking_slots(
                entry["pos"],
                entry["yaw"],
                entry["vel"],
                entry["yaw_rate"],
                self.leader_accel,
                self.leader_yaw_accel,
                now_s,
            )
            self._publish_follower_command(
                slot_pos,
                slot_vel,
                slot_acc,
                entry["yaw"],
                now_mono,
                zero_stamp=False,
                header_stamp=msg.header.stamp,
            )

    def _obstacles_cb(self, msg) -> None:
        received = time.monotonic()
        raw = getattr(msg, "obstacles", None)
        if raw is None:
            raw = getattr(msg, "obstacle", None)
        if raw is None:
            raw = []
        threats = []
        for i, obs in enumerate(raw):
            pos = _extract_xy(getattr(obs, "position", None))
            if pos is None:
                pos = _extract_xy(obs)
            if pos is None:
                pos = np.zeros(2, dtype=float)
            vel = _extract_xy(getattr(obs, "velocity", None))
            if vel is None:
                if hasattr(obs, "vx") and hasattr(obs, "vy"):
                    vel = np.array([float(obs.vx), float(obs.vy)], dtype=float)
                else:
                    vel = np.zeros(2, dtype=float)
            try:
                radius = float(getattr(obs, "radius", getattr(obs, "r", 0.0)))
            except Exception:
                radius = 0.0
            if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(vel)) and math.isfinite(radius)):
                continue
            try:
                oid = int(getattr(obs, "id", i))
            except Exception:
                oid = i
            threats.append(
                Threat(
                    id=10000 + oid,
                    position=pos,
                    velocity=vel,
                    radius=max(radius, 0.0),
                    is_obstacle=True,
                )
            )
        self.obstacle_threats = threats
        self.obstacle_recv_mono = received

    def _unpack_point_offsets(self, seq) -> np.ndarray | None:
        if seq is None or len(seq) == 0:
            return None
        pts = []
        for item in seq:
            if hasattr(item, "x") and hasattr(item, "y"):
                pts.append([float(item.x), float(item.y)])
            else:
                return None
        return np.asarray(pts, dtype=float)

    def _build_goal_offsets(self, msg, follower_ids):
        # Unpack geometry_msgs/Point[] goal_offsets first (exact ROS interface).
        unpacked = self._unpack_point_offsets(getattr(msg, "goal_offsets", None))
        if unpacked is not None and unpacked.shape[0] > 0:
            return unpacked

        ftype = getattr(msg, "formation_type", None)
        if ftype is None:
            ftype = getattr(msg, "formation", self.formation_type)
        if isinstance(ftype, (bytes, bytearray)):
            try:
                ftype = ftype.decode()
            except Exception:
                ftype = self.formation_type
        ftype = str(ftype) if ftype is not None else self.formation_type
        if ftype not in VALID_FORMATIONS:
            ftype = self.formation_type

        try:
            spacing = float(getattr(msg, "spacing", self.spacing))
        except Exception:
            spacing = self.spacing
        if not math.isfinite(spacing) or spacing <= 0.0:
            spacing = self.spacing
        try:
            v_angle = float(getattr(msg, "v_angle_deg", self.v_angle_deg))
        except Exception:
            v_angle = self.v_angle_deg
        if not math.isfinite(v_angle) or not (0.0 < v_angle < 180.0):
            v_angle = self.v_angle_deg

        n = len(follower_ids) if follower_ids else self.num_followers
        n = max(int(n), 1)
        try:
            return compute_local_offsets(ftype, n, spacing, v_angle)
        except Exception:
            return compute_local_offsets(
                self.formation_type, self.num_followers, self.spacing, self.v_angle_deg
            )

    def _formation_cmd_cb(self, msg) -> None:
        try:
            term = int(getattr(msg, "term", 0))
            epoch = int(getattr(msg, "epoch", 0))
        except Exception:
            return

        if term < self.current_term:
            return
        if term == self.current_term and epoch <= self.current_epoch:
            return

        self.current_term = max(self.current_term, term)
        self.current_epoch = epoch

        raw_ids = getattr(msg, "uav_ids", [])
        try:
            ids = [int(x) for x in raw_ids]
        except Exception:
            ids = []
        follower_ids = [x for x in ids if x != 0]
        if self.uav_id not in ids and self.uav_id not in follower_ids:
            return

        now_s = self._now_ros_s()
        goal = self._build_goal_offsets(msg, follower_ids)
        if goal.ndim != 2 or goal.shape[1] < 2 or goal.shape[0] == 0:
            return
        goal = goal[:, :2]

        start_msg = self._unpack_point_offsets(getattr(msg, "start_offsets", None))
        if start_msg is not None and start_msg.shape == goal.shape:
            start = start_msg
        else:
            start, _, _, _ = self._current_offsets(now_s)
            if goal.shape != start.shape:
                old_row = self._slot_row(start) if start.shape[0] > 0 else 0
                new_ids = follower_ids if len(follower_ids) == goal.shape[0] else ids
                new_row = new_ids.index(self.uav_id) if self.uav_id in new_ids else 0
                new_start = goal.copy()
                if start.shape[0] > 0:
                    new_start[min(new_row, goal.shape[0] - 1)] = start[old_row]
                start = new_start

        if len(follower_ids) == goal.shape[0]:
            self.active_uav_ids = list(follower_ids)
        elif len(ids) == goal.shape[0]:
            self.active_uav_ids = list(ids)

        msg_start_time = getattr(msg, "start_time", None)
        if msg_start_time is not None and (int(msg_start_time.sec) != 0 or int(msg_start_time.nanosec) != 0):
            start_s = ros_time_to_float_s(msg_start_time)
        else:
            start_s = now_s

        duration = None
        for name in ("duration", "transition_duration", "transition_time"):
            if hasattr(msg, name):
                try:
                    val = float(getattr(msg, name))
                    if math.isfinite(val):
                        duration = max(0.0, val)
                        break
                except Exception:
                    pass
        if duration is None:
            try:
                duration = compute_transition_duration(
                    start[None, :],
                    goal[None, :],
                    max_speed=max(self.leader_speed, 0.1),
                    min_duration=3.0,
                    max_duration=12.0,
                )
            except Exception:
                duration = 0.0

        self.start_offsets = start.copy()
        self.goal_offsets = goal.copy()
        self.transition_start_s = float(start_s)
        self.transition_duration = float(duration)

    def _leader_status_cb(self, msg) -> None:
        try:
            term = int(getattr(msg, "term", 0))
            lid = getattr(msg, "leader_id", None)
            if lid is None:
                lid = getattr(msg, "leader_uav_id", None)
            if lid is None:
                lid = getattr(msg, "uav_id", 0)
            lid = int(lid)
        except Exception:
            return

        if (term, -lid) <= (self.current_term, -self.active_leader_id):
            return

        self.current_term = term
        self.active_leader_id = lid
        now_mono = time.monotonic()
        self._reset_leader_filter()

        if lid == self.uav_id:
            self.state = "LEADING"
            self.lost_start_mono = None
            self.last_leader_odom_mono = now_mono
        else:
            self.state = "TRACKING"
            self.lost_start_mono = None
            entry = self.odoms.get(lid)
            if entry is not None and (now_mono - entry["recv_mono"]) < self.candidate_max_age_s:
                self.last_leader_odom_mono = now_mono
            else:
                self.last_leader_odom_mono = now_mono - self.leader_timeout_s
            self.tangent_sides = {}

    # ---------------- failover ----------------
    def _enter_lost(self, now_mono: float) -> None:
        self.state = "LOST"
        self.lost_start_mono = now_mono
        entry = self.odoms.get(self.active_leader_id)
        if entry is not None:
            self.dr_valid = True
            self.dr_pos = entry["pos"].copy()
            self.dr_yaw = float(entry["yaw"])
            self.dr_vel = entry["vel"].copy()
            self.dr_yaw_rate = float(entry["yaw_rate"])
        else:
            self.dr_valid = False
            self.dr_pos = np.zeros(2, dtype=float)
            self.dr_yaw = 0.0
            self.dr_vel = np.zeros(2, dtype=float)
            self.dr_yaw_rate = 0.0
        self.dr_last_mono = now_mono

    def _try_claim_leadership(self, now_mono: float) -> bool:
        alive = []
        for k in range(1, self.num_followers + 1):
            entry = self.odoms.get(k)
            if entry is None:
                continue
            if (now_mono - entry["recv_mono"]) < self.candidate_max_age_s:
                alive.append(k)
        alive.sort()
        if self.uav_id not in alive:
            return False
        rank = alive.index(self.uav_id)
        if (now_mono - float(self.lost_start_mono or now_mono)) < rank * 0.2:
            return False
        self.state = "LEADING"
        self.current_term += 1
        self.active_leader_id = self.uav_id
        self.last_leader_odom_mono = now_mono
        self.lost_start_mono = None
        self._reset_leader_filter()
        self._pub_leader_status()
        return True

    def _publish_lost_cmd(self, now_mono: float) -> None:
        elapsed_lost = now_mono - float(self.lost_start_mono or now_mono)
        if self.dr_valid and elapsed_lost <= self.dead_reckon_s:
            dt_dr = max(0.0, now_mono - self.dr_last_mono)
            self.dr_pos = self.dr_pos + self.dr_vel * dt_dr
            self.dr_yaw = wrap_angle(self.dr_yaw + self.dr_yaw_rate * dt_dr)
            self.dr_last_mono = now_mono
            now_s = self._now_ros_s()
            slot_pos, slot_vel, slot_acc = self._compute_tracking_slots(
                self.dr_pos,
                self.dr_yaw,
                self.dr_vel,
                self.dr_yaw_rate,
                np.zeros(2, dtype=float),
                0.0,
                now_s,
            )
            self._publish_follower_command(
                slot_pos, slot_vel, slot_acc, self.dr_yaw, now_mono, zero_stamp=True
            )
        else:
            # Hover with APF repulsion/barrier active: zero attractive/feed-forward.
            entry = self.odoms.get(self.uav_id)
            if entry is not None:
                pos = entry["pos"].copy()
                yaw = float(entry["yaw"])
            else:
                pos = self.dr_pos.copy()
                yaw = float(self.dr_yaw)
            self._publish_follower_command(
                pos,
                np.zeros(2, dtype=float),
                np.zeros(2, dtype=float),
                yaw,
                now_mono,
                zero_stamp=True,
            )

    def _leader_step(self, now_mono: float) -> None:
        entry = self.odoms.get(self.uav_id)
        if entry is not None:
            pos = entry["pos"].copy()
            yaw = float(entry["yaw"])
            yaw_rate = float(entry["yaw_rate"])
        else:
            pos = self.dr_pos.copy()
            yaw = float(self.dr_yaw)
            yaw_rate = float(self.dr_yaw_rate)

        cmd_v, cmd_yaw, new_idx, _finished = compute_leader_waypoint_cmd(
            pos,
            yaw,
            yaw_rate,
            self.waypoints,
            self.last_waypoint_index,
            speed=self.leader_speed,
            yaw_rate_max=self.yaw_rate_max,
            yaw_accel_max=self.yaw_accel_max,
            acceptance_radius=self.acceptance_radius,
            loop=self.loop,
            dt=self.dt,
            k_yaw=self.k_yaw,
        )
        self.last_waypoint_index = int(new_idx)

        obstacle_threats = self._extrapolated_obstacles(now_mono)
        vel_cmd = apply_closing_speed_barrier(
            self.uav_id,
            pos,
            np.asarray(cmd_v, dtype=float),
            obstacle_threats,
            self.apf_params,
        )
        vel_cmd = saturate_velocity(vel_cmd, self.v_max)
        if not np.all(np.isfinite(vel_cmd)):
            vel_cmd = np.zeros(2, dtype=float)
        if not math.isfinite(cmd_yaw):
            cmd_yaw = 0.0

        self.prev_vel_cmd = np.asarray(vel_cmd, dtype=float).copy()
        self.debug = {
            "attractive": np.asarray(cmd_v, dtype=float).reshape(2).copy(),
            "repulsive": np.zeros(2, dtype=float),
            "tangential": np.zeros(2, dtype=float),
            "total": np.asarray(vel_cmd, dtype=float).reshape(2).copy(),
        }
        self._marker_slot = pos.ravel()[:2].copy()
        self._marker_self = pos.ravel()[:2].copy()
        self._marker_force = np.asarray(vel_cmd, dtype=float).reshape(2).copy()
        self._publish_twist(vel_cmd, float(cmd_yaw), zero_stamp=True)

    def _watchdog_cb(self) -> None:
        now_mono = time.monotonic()
        if self.state == "TRACKING":
            if self.active_leader_id not in self.odoms:
                # Wait for first leader odom during startup before arming failover.
                return
            if (now_mono - self.last_leader_odom_mono) >= self.leader_timeout_s:
                self._enter_lost(now_mono)

        if self.state == "LOST":
            if not self._try_claim_leadership(now_mono):
                self._publish_lost_cmd(now_mono)
        elif self.state == "LEADING":
            self._leader_step(now_mono)

    # ---------------- status + markers ----------------
    def _pub_leader_status(self) -> None:
        if self.state != "LEADING" and self.current_term == 0:
            # Avoid emitting a claim before leadership; still allow status after claim.
            return
        if self.state != "LEADING":
            return
        msg = LeaderStatus()
        now_msg = self.get_clock().now().to_msg()
        now_s = self._now_ros_s()
        try:
            field_types = msg.get_fields_and_field_types()
        except Exception:
            field_types = {}

        if hasattr(msg, "header"):
            try:
                msg.header.stamp = now_msg
                msg.header.frame_id = "map"
            except Exception:
                pass
        if hasattr(msg, "stamp"):
            try:
                stype = field_types.get("stamp", "")
                if "float" in stype:
                    msg.stamp = float(now_s)
                elif "int" in stype and "Time" not in stype:
                    msg.stamp = int(now_s)
                else:
                    msg.stamp = now_msg
            except Exception:
                pass

        for name in ("term", "term_id"):
            if hasattr(msg, name):
                try:
                    setattr(msg, name, int(self.current_term))
                except Exception:
                    pass
        for name in ("leader_id", "leader_uav_id", "uav_id"):
            if hasattr(msg, name):
                try:
                    setattr(msg, name, int(self.active_leader_id))
                except Exception:
                    pass
        for name in ("state", "status"):
            if hasattr(msg, name):
                try:
                    setattr(msg, name, "LEADING")
                except Exception:
                    pass
        if hasattr(msg, "epoch"):
            try:
                setattr(msg, "epoch", int(self.current_epoch))
            except Exception:
                pass
        self.status_pub.publish(msg)

    def _status_timer_cb(self) -> None:
        if self.state == "LEADING":
            self._pub_leader_status()

    def _marker_timer_cb(self) -> None:
        if not self.publish_markers:
            return
        if self._marker_slot is None or self._marker_self is None or self._marker_force is None:
            return
        now_msg = self.get_clock().now().to_msg()
        arr = MarkerArray()

        slot = Marker()
        slot.header.frame_id = "map"
        slot.header.stamp = now_msg
        slot.ns = "slot"
        slot.id = 0
        slot.type = Marker.SPHERE
        slot.action = Marker.ADD
        slot.pose.position.x = float(self._marker_slot[0])
        slot.pose.position.y = float(self._marker_slot[1])
        slot.pose.position.z = 0.05
        slot.pose.orientation.w = 1.0
        slot.scale.x = 0.35
        slot.scale.y = 0.35
        slot.scale.z = 0.35
        slot.color.r = 0.1
        slot.color.g = 0.9
        slot.color.b = 0.2
        slot.color.a = 0.7
        slot.lifetime = Duration(sec=0, nanosec=400000000)
        arr.markers.append(slot)

        force = np.asarray(self._marker_force, dtype=float).reshape(2)
        fnorm = float(np.linalg.norm(force))
        arrow = Marker()
        arrow.header.frame_id = "map"
        arrow.header.stamp = now_msg
        arrow.ns = "force"
        arrow.id = 1
        arrow.type = Marker.ARROW
        arrow.action = Marker.ADD
        arrow.pose.position.x = float(self._marker_self[0])
        arrow.pose.position.y = float(self._marker_self[1])
        arrow.pose.position.z = 0.15
        if fnorm > 1e-9:
            qx, qy, qz, qw = quat_from_yaw(math.atan2(float(force[1]), float(force[0])))
            arrow.pose.orientation.x = qx
            arrow.pose.orientation.y = qy
            arrow.pose.orientation.z = qz
            arrow.pose.orientation.w = qw
            arrow.scale.x = max(0.2, min(fnorm, 3.0))
        else:
            arrow.pose.orientation.w = 1.0
            arrow.scale.x = 0.2
        arrow.scale.y = 0.08
        arrow.scale.z = 0.08
        arrow.color.r = 0.95
        arrow.color.g = 0.2
        arrow.color.b = 0.1
        arrow.color.a = 0.9
        arrow.lifetime = Duration(sec=0, nanosec=400000000)
        arr.markers.append(arrow)

        self.marker_pub.publish(arr)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FollowerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError as exc:
        if rclpy.ok() and "Unable to convert call argument" not in str(exc):
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
