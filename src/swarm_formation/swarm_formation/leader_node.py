"""Leader UAV node: follows waypoints and publishes status/cmd_vel."""

from __future__ import annotations

import time

import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from swarm_interfaces.msg import LeaderStatus

from .core.kinematics import compute_leader_waypoint_cmd
from .qos import status_qos, telemetry_qos, yaw_from_quat


class LeaderNode(Node):
    """Leader waypoint follower and status broadcaster."""

    def __init__(self) -> None:
        super().__init__('leader_node')

        default_wps = [0.0, 0.0, 25.0, 0.0, 45.0, 12.0, 45.0, 32.0, 20.0, 35.0, 0.0, 18.0]
        self.declare_parameter('waypoints_flat', default_wps)
        self.declare_parameter('leader_speed', 1.0)
        self.declare_parameter('yaw_rate_max', 0.2)
        self.declare_parameter('yaw_accel_max', 0.3)
        self.declare_parameter('acceptance_radius', 1.5)
        self.declare_parameter('k_yaw', 1.5)
        self.declare_parameter('dt', 0.02)
        self.declare_parameter('loop', True)
        self.declare_parameter('num_followers', 4)
        self.declare_parameter('wait_for_followers', True)
        self.declare_parameter('wait_timeout_s', 5.0)

        flat = [float(v) for v in self.get_parameter('waypoints_flat').value]
        self._waypoints = np.array(flat, dtype=float).reshape(-1, 2) if flat else np.empty((0, 2))
        self._leader_speed = float(self.get_parameter('leader_speed').value)
        self._yaw_rate_max = float(self.get_parameter('yaw_rate_max').value)
        self._yaw_accel_max = float(self.get_parameter('yaw_accel_max').value)
        self._acceptance_radius = float(self.get_parameter('acceptance_radius').value)
        self._k_yaw = float(self.get_parameter('k_yaw').value)
        self._dt = float(self.get_parameter('dt').value)
        self._loop = bool(self.get_parameter('loop').value)
        self._num_followers = int(self.get_parameter('num_followers').value)
        self._wait_for_followers = bool(self.get_parameter('wait_for_followers').value)
        self._wait_timeout_s = float(self.get_parameter('wait_timeout_s').value)

        self._wp_index = 0
        self._superseded = False
        self._odom_received = False
        self._pos_xy = np.zeros(2, dtype=float)
        self._yaw = 0.0
        self._yaw_rate = 0.0

        self._start_time = time.monotonic()
        self._ready = not self._wait_for_followers

        self.cmd_pub = self.create_publisher(TwistStamped, '/leader/cmd_vel', telemetry_qos())
        self.status_pub = self.create_publisher(LeaderStatus, '/swarm/leader_status', status_qos())

        self.create_subscription(Odometry, '/leader/odom', self._on_odom, telemetry_qos())
        self.create_subscription(
            LeaderStatus, '/swarm/leader_status', self._on_status, status_qos()
        )

        self.create_timer(self._dt, self._control_step)
        self.create_timer(0.1, self._publish_status)

    def _on_status(self, msg: LeaderStatus) -> None:
        if int(msg.term) > 0 or (int(msg.leader_id) != 0 and int(msg.term) >= 0):
            self._superseded = True

    def _on_odom(self, msg: Odometry) -> None:
        pos = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._pos_xy = np.array([float(pos.x), float(pos.y)], dtype=float)
        self._yaw = yaw_from_quat(float(q.x), float(q.y), float(q.z), float(q.w))
        self._yaw_rate = float(msg.twist.twist.angular.z)
        self._odom_received = True

    def _check_ready(self) -> bool:
        if self._ready:
            return True
        if not self._wait_for_followers:
            self._ready = True
            return True
        if time.monotonic() - self._start_time >= self._wait_timeout_s:
            self._ready = True
            return True
        self._ready = all(
            self.count_publishers(f'/uav{i}/cmd_vel') >= 1
            for i in range(self._num_followers)
        )
        return self._ready

    def _publish_cmd(self, x: float, y: float, yaw_rate: float, stamp) -> None:
        msg = TwistStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = 'map'
        msg.twist.linear.x = float(x)
        msg.twist.linear.y = float(y)
        msg.twist.linear.z = 0.0
        msg.twist.angular.x = 0.0
        msg.twist.angular.y = 0.0
        msg.twist.angular.z = float(yaw_rate)
        self.cmd_pub.publish(msg)

    def _control_step(self) -> None:
        if self._superseded:
            return
        now = self.get_clock().now().to_msg()
        if not self._odom_received or not self._check_ready():
            self._publish_cmd(0.0, 0.0, 0.0, now)
            return

        cmd_vel_xy, cmd_yaw_rate, new_wp_index, finished = compute_leader_waypoint_cmd(
            self._pos_xy,
            self._yaw,
            self._yaw_rate,
            self._waypoints,
            self._wp_index,
            speed=self._leader_speed,
            yaw_rate_max=self._yaw_rate_max,
            yaw_accel_max=self._yaw_accel_max,
            acceptance_radius=self._acceptance_radius,
            loop=self._loop,
            dt=self._dt,
            k_yaw=self._k_yaw,
        )
        self._wp_index = int(new_wp_index)

        if finished and not self._loop:
            cmd_vel_xy = np.zeros(2, dtype=float)
            cmd_yaw_rate = 0.0

        self._publish_cmd(cmd_vel_xy[0], cmd_vel_xy[1], cmd_yaw_rate, now)

    def _publish_status(self) -> None:
        if self._superseded:
            return
        msg = LeaderStatus()
        msg.term = 0
        msg.leader_id = 0
        msg.waypoint_index = int(self._wp_index)
        self.status_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LeaderNode()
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
