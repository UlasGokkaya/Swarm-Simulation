"""Formation manager node: handles formation changes and leader failover."""

from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from swarm_interfaces.msg import FormationCommand, LeaderStatus
from swarm_interfaces.srv import SetFormation

from .core.formation import (
    VALID_FORMATIONS,
    assign_slots_min_sq_dist,
    check_transition_leader_clearance,
    compute_local_offsets,
    compute_transition_duration,
    rotation_matrix_2d,
)
from .qos import formation_cmd_qos, status_qos, telemetry_qos, yaw_from_quat


class FormationManagerNode(Node):
    """Publishes formation setpoints and responds to formation change requests."""

    def __init__(self) -> None:
        super().__init__('formation_manager_node')

        self.declare_parameter('num_followers', 4)
        self.declare_parameter('formation_type', 'v')
        self.declare_parameter('spacing', 2.0)
        self.declare_parameter('v_angle_deg', 60.0)
        self.declare_parameter('max_transition_speed', 1.0)
        self.declare_parameter('min_leader_clearance', 1.4)

        self._num_followers = int(self.get_parameter('num_followers').value)
        self._formation_type = str(self.get_parameter('formation_type').value)
        self._spacing = float(self.get_parameter('spacing').value)
        self._v_angle_deg = float(self.get_parameter('v_angle_deg').value)
        self._max_transition_speed = float(self.get_parameter('max_transition_speed').value)
        self._min_leader_clearance = float(
            self.get_parameter('min_leader_clearance').value
        )

        if self._formation_type not in VALID_FORMATIONS:
            raise ValueError(
                f'formation_type must be one of {VALID_FORMATIONS}, '
                f'got {self._formation_type!r}'
            )
        if not math.isfinite(self._spacing) or self._spacing <= 0.0:
            raise ValueError('spacing must be a finite positive number')

        self._epoch = 1
        self._current_term = 0
        self._current_leader_id = 0
        self._transition_end_s = 0.0
        self._odom: dict[int, tuple[np.ndarray, float]] = {}
        self._goals_by_id: dict[int, np.ndarray] = {}
        self._startup_done = False

        self._cmd_pub = self.create_publisher(
            FormationCommand, '/swarm/formation_cmd', formation_cmd_qos()
        )
        self.create_service(
            SetFormation, '/swarm/set_formation', self._handle_set_formation
        )

        self.create_subscription(
            Odometry,
            '/leader/odom',
            lambda msg: self._on_odom(0, msg),
            telemetry_qos(),
        )
        for k in range(1, self._num_followers + 1):
            self.create_subscription(
                Odometry,
                f'/uav{k}/odom',
                lambda msg, uid=k: self._on_odom(uid, msg),
                telemetry_qos(),
            )
        self.create_subscription(
            LeaderStatus,
            '/swarm/leader_status',
            self._on_leader_status,
            status_qos(),
        )

        self._startup_timer = self.create_timer(0.1, self._on_startup_timer)

    def _on_odom(self, uid: int, msg: Odometry) -> None:
        pos = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._odom[uid] = (
            np.array([float(pos.x), float(pos.y)], dtype=float),
            yaw_from_quat(float(q.x), float(q.y), float(q.z), float(q.w)),
        )

    def _active_ids(self) -> list[int]:
        return [
            k
            for k in range(1, self._num_followers + 1)
            if k != self._current_leader_id
        ]

    def _stored_offsets(self, active_ids: list[int]) -> np.ndarray:
        offsets = np.zeros((len(active_ids), 2), dtype=float)
        for i, uid in enumerate(active_ids):
            goal = self._goals_by_id.get(uid)
            if goal is not None:
                offsets[i] = goal
        return offsets

    def _measure_offsets(self, active_ids: list[int]) -> np.ndarray:
        leader = self._odom.get(self._current_leader_id)
        if leader is not None and all(uid in self._odom for uid in active_ids):
            leader_pos, leader_yaw = leader
            rot = rotation_matrix_2d(-leader_yaw)
            offsets = np.zeros((len(active_ids), 2), dtype=float)
            for i, uid in enumerate(active_ids):
                pos, _ = self._odom[uid]
                offsets[i] = rot @ (pos - leader_pos)
            return offsets
        return self._stored_offsets(active_ids)

    @staticmethod
    def _points(offsets: np.ndarray) -> list[Point]:
        return [
            Point(x=float(offset[0]), y=float(offset[1]), z=0.0)
            for offset in offsets
        ]

    def _publish_formation_command(
        self,
        *,
        epoch: int,
        term: int,
        leader_id: int,
        formation_type: str,
        spacing: float,
        active_ids: list[int],
        start_offsets: np.ndarray,
        goal_offsets: np.ndarray,
        start_time_ns: int,
        duration: float,
        now_msg,
    ) -> None:
        cmd = FormationCommand()
        cmd.header.stamp = now_msg
        cmd.epoch = int(epoch)
        cmd.term = int(term)
        cmd.leader_id = int(leader_id)
        cmd.formation_type = str(formation_type)
        cmd.spacing = float(spacing)
        cmd.start_time = Time(nanoseconds=int(start_time_ns)).to_msg()
        cmd.duration = float(duration)
        cmd.uav_ids = [int(uid) for uid in active_ids]
        cmd.start_offsets = self._points(start_offsets)
        cmd.goal_offsets = self._points(goal_offsets)
        self._cmd_pub.publish(cmd)

    def _on_startup_timer(self) -> None:
        if self._startup_done:
            return
        self._startup_done = True
        self._startup_timer.cancel()

        now = self.get_clock().now()
        now_s = now.nanoseconds * 1e-9
        active_ids = self._active_ids()
        goal_offsets = compute_local_offsets(
            self._formation_type,
            len(active_ids),
            self._spacing,
            self._v_angle_deg,
        )
        self._epoch = 1
        self._goals_by_id = {
            uid: goal_offsets[i].copy() for i, uid in enumerate(active_ids)
        }
        self._transition_end_s = now_s
        self._publish_formation_command(
            epoch=self._epoch,
            term=self._current_term,
            leader_id=self._current_leader_id,
            formation_type=self._formation_type,
            spacing=self._spacing,
            active_ids=active_ids,
            start_offsets=goal_offsets,
            goal_offsets=goal_offsets,
            start_time_ns=now.nanoseconds,
            duration=0.0,
            now_msg=now.to_msg(),
        )

    def _handle_set_formation(self, request, response):
        response.success = False
        response.message = ''
        response.epoch = int(self._epoch)
        response.transition_duration = 0.0

        formation_type = str(request.formation_type)
        if formation_type not in VALID_FORMATIONS:
            response.message = (
                f'Invalid formation_type {formation_type!r}; '
                f'expected one of {VALID_FORMATIONS}'
            )
            return response

        req_spacing = float(request.spacing)
        if not math.isfinite(req_spacing) or (
            req_spacing != 0.0 and req_spacing < 2.0
        ):
            response.message = 'spacing must be 0.0 (keep current) or >= 2.0'
            return response

        now = self.get_clock().now()
        now_s = now.nanoseconds * 1e-9
        if now_s < self._transition_end_s:
            response.message = (
                f'Transition in progress until {self._transition_end_s:.3f}s'
            )
            return response

        new_spacing = self._spacing if req_spacing == 0.0 else req_spacing
        active_ids = self._active_ids()
        current_offsets = self._measure_offsets(active_ids)
        goal_offsets = compute_local_offsets(
            formation_type,
            len(active_ids),
            new_spacing,
            self._v_angle_deg,
        )
        perm = assign_slots_min_sq_dist(current_offsets, goal_offsets)
        assigned_goals = (
            goal_offsets[perm]
            if perm
            else np.zeros((0, 2), dtype=float)
        )

        if not check_transition_leader_clearance(
            current_offsets, assigned_goals, self._min_leader_clearance
        ):
            response.message = 'Rejected: transition violates leader clearance'
            return response

        duration = compute_transition_duration(
            current_offsets, assigned_goals, self._max_transition_speed
        )
        self._epoch += 1
        start_time_ns = now.nanoseconds + 200_000_000
        self._formation_type = formation_type
        self._spacing = new_spacing
        self._goals_by_id = {
            uid: assigned_goals[i].copy() for i, uid in enumerate(active_ids)
        }
        self._transition_end_s = start_time_ns * 1e-9 + duration
        self._publish_formation_command(
            epoch=self._epoch,
            term=self._current_term,
            leader_id=self._current_leader_id,
            formation_type=self._formation_type,
            spacing=self._spacing,
            active_ids=active_ids,
            start_offsets=current_offsets,
            goal_offsets=assigned_goals,
            start_time_ns=start_time_ns,
            duration=duration,
            now_msg=now.to_msg(),
        )

        response.success = True
        response.message = 'Formation transition scheduled'
        response.epoch = int(self._epoch)
        response.transition_duration = float(duration)
        return response

    def _on_leader_status(self, msg: LeaderStatus) -> None:
        term = int(msg.term)
        if term <= self._current_term:
            return

        self._current_term = term
        self._current_leader_id = int(msg.leader_id)

        active_ids = self._active_ids()
        start_offsets = self._measure_offsets(active_ids)
        goal_offsets = compute_local_offsets(
            self._formation_type,
            len(active_ids),
            self._spacing,
            self._v_angle_deg,
        )
        perm = assign_slots_min_sq_dist(start_offsets, goal_offsets)
        assigned_goals = (
            goal_offsets[perm]
            if perm
            else np.zeros((0, 2), dtype=float)
        )
        duration = compute_transition_duration(
            start_offsets, assigned_goals, self._max_transition_speed
        )

        now = self.get_clock().now()
        self._epoch += 1
        start_time_ns = now.nanoseconds + 100_000_000
        self._goals_by_id = {
            uid: assigned_goals[i].copy() for i, uid in enumerate(active_ids)
        }
        self._transition_end_s = start_time_ns * 1e-9 + duration
        self._publish_formation_command(
            epoch=self._epoch,
            term=self._current_term,
            leader_id=self._current_leader_id,
            formation_type=self._formation_type,
            spacing=self._spacing,
            active_ids=active_ids,
            start_offsets=start_offsets,
            goal_offsets=assigned_goals,
            start_time_ns=start_time_ns,
            duration=duration,
            now_msg=now.to_msg(),
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FormationManagerNode()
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


if __name__ == '__main__':
    main()
