"""ROS 2 plant simulator for the leader-follower swarm formation."""

from __future__ import annotations

import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from swarm_interfaces.msg import LeaderStatus

from .core.formation import compute_local_offsets
from .core.kinematics import step_first_order_plant, world_to_body_vel
from .qos import marker_qos, quat_from_yaw, status_qos, telemetry_qos


class _Vehicle:
    """Mutable per-vehicle plant state and ROS interfaces."""

    def __init__(self, vehicle_id: int, pos: np.ndarray) -> None:
        self.id = int(vehicle_id)
        self.is_leader = self.id == 0
        self.name = "leader" if self.is_leader else f"uav{self.id}"
        self.prefix = "/leader" if self.is_leader else f"/uav{self.id}"
        self.child_frame = self.name

        self.pos = np.asarray(pos, dtype=float).copy()
        self.vel = np.zeros(3, dtype=float)
        self.yaw = 0.0
        self.yaw_rate = 0.0

        self.cmd_vel = np.zeros(3, dtype=float)
        self.cmd_yaw_rate = 0.0
        self.last_cmd_mono = 0.0
        self.active = False
        self.landed = False

        self.odom_pub = None
        self.cmd_sub = None


class SimNode(Node):
    """Fixed-step kinematic simulator publishing odometry, TF and markers."""

    def __init__(self) -> None:
        super().__init__("sim_node")

        self.declare_parameter("num_followers", 4)
        self.declare_parameter("dt", 0.02)
        self.declare_parameter("tau", 0.25)
        self.declare_parameter("tau_yaw", 0.15)
        self.declare_parameter("v_max", 3.0)
        self.declare_parameter("a_max", 4.0)
        self.declare_parameter("yaw_rate_max", 1.5)
        self.declare_parameter("spacing", 2.0)
        self.declare_parameter("v_angle_deg", 60.0)
        self.declare_parameter("formation_type", "v")
        self.declare_parameter("cmd_timeout_s", 0.3)
        self.declare_parameter("start_offset_xy", [0.0, 0.0])
        self.declare_parameter("initial_offset_m", 0.0)

        self.num_followers = int(
            self.get_parameter("num_followers").get_parameter_value().integer_value
        )
        self.dt = float(self.get_parameter("dt").value)
        self.tau = float(self.get_parameter("tau").value)
        self.tau_yaw = float(self.get_parameter("tau_yaw").value)
        self.v_max = float(self.get_parameter("v_max").value)
        self.a_max = float(self.get_parameter("a_max").value)
        self.yaw_rate_max = float(self.get_parameter("yaw_rate_max").value)
        self.spacing = float(self.get_parameter("spacing").value)
        self.v_angle_deg = float(self.get_parameter("v_angle_deg").value)
        self.formation_type = str(self.get_parameter("formation_type").value)
        self.cmd_timeout_s = float(self.get_parameter("cmd_timeout_s").value)
        self.initial_offset_m = float(self.get_parameter("initial_offset_m").value)
        start_offset_xy = list(
            self.get_parameter("start_offset_xy").value
        )

        self.active_leader_id = 0
        self._tick = 0

        offsets = compute_local_offsets(
            self.formation_type,
            self.num_followers,
            self.spacing,
            self.v_angle_deg,
        )

        # Optional flat initial positions (x0, y0, x1, y1, ...) or common XY offset.
        flat_positions: np.ndarray | None = None
        xy_start_offset = np.zeros(2, dtype=float)
        if len(start_offset_xy) == 2 * self.num_followers and self.num_followers > 0:
            flat_positions = np.asarray(start_offset_xy, dtype=float).reshape(
                self.num_followers, 2
            )
        elif len(start_offset_xy) == 2:
            xy_start_offset = np.asarray(start_offset_xy, dtype=float)

        follower_xy = np.zeros((self.num_followers, 2), dtype=float)
        if flat_positions is not None:
            follower_xy[:, :] = flat_positions
        else:
            follower_xy[:, :] = offsets + xy_start_offset[None, :]
            if self.initial_offset_m > 0.0:
                rng = np.random.default_rng(0)
                perturb = rng.uniform(
                    -self.initial_offset_m,
                    self.initial_offset_m,
                    size=(self.num_followers, 2),
                )
                follower_xy += perturb

        telemetry = telemetry_qos()
        self.vehicles: list[_Vehicle] = []

        leader = _Vehicle(0, np.array([0.0, 0.0, 1.5], dtype=float))
        self.vehicles.append(leader)
        for i in range(self.num_followers):
            pos = np.array(
                [follower_xy[i, 0], follower_xy[i, 1], 1.5], dtype=float
            )
            self.vehicles.append(_Vehicle(i + 1, pos))

        for vehicle in self.vehicles:
            vehicle.odom_pub = self.create_publisher(
                Odometry, f"{vehicle.prefix}/odom", telemetry
            )
            vehicle.cmd_sub = self.create_subscription(
                TwistStamped,
                f"{vehicle.prefix}/cmd_vel",
                lambda msg, v=vehicle: self._on_cmd_vel(v, msg),
                telemetry,
            )

        self.status_sub = self.create_subscription(
            LeaderStatus,
            "/swarm/leader_status",
            self._on_leader_status,
            status_qos(),
        )

        self.tf_broadcaster = TransformBroadcaster(self)
        self.marker_pub = self.create_publisher(
            MarkerArray, "/swarm/uav_markers", marker_qos()
        )

        self.timer = self.create_timer(self.dt, self._on_timer)

    def _on_leader_status(self, msg: LeaderStatus) -> None:
        self.active_leader_id = int(msg.leader_id)

    def _on_cmd_vel(self, vehicle: _Vehicle, msg: TwistStamped) -> None:
        # Explicitly ignore header stamp: timeout is strictly local monotonic time.
        vehicle.cmd_vel = np.array(
            [msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z],
            dtype=float,
        )
        vehicle.cmd_yaw_rate = float(msg.twist.angular.z)
        vehicle.last_cmd_mono = time.monotonic()
        vehicle.active = True
        vehicle.landed = False

    def _on_timer(self) -> None:
        now_mono = time.monotonic()

        for vehicle in self.vehicles:
            if vehicle.active and (
                now_mono - vehicle.last_cmd_mono
            ) >= self.cmd_timeout_s:
                vehicle.active = False
                vehicle.landed = True
                vehicle.cmd_vel = np.zeros(3, dtype=float)
                vehicle.cmd_yaw_rate = 0.0

            pos, vel, yaw, yaw_rate = step_first_order_plant(
                vehicle.pos,
                vehicle.vel,
                vehicle.yaw,
                vehicle.yaw_rate,
                vehicle.cmd_vel,
                vehicle.cmd_yaw_rate,
                self.dt,
                tau_v=self.tau,
                tau_yaw=self.tau_yaw,
                v_max=self.v_max,
                a_max=self.a_max,
                yaw_rate_max=self.yaw_rate_max,
            )
            vehicle.pos = pos
            vehicle.vel = vel
            vehicle.yaw = yaw
            vehicle.yaw_rate = yaw_rate

        # Publish non-active-leader (non-landed) vehicles first.
        publishable = [v for v in self.vehicles if not v.landed]
        active_leader = next(
            (v for v in publishable if v.id == self.active_leader_id), None
        )
        ordered = [v for v in publishable if v is not active_leader]
        if active_leader is not None:
            ordered.append(active_leader)

        for vehicle in ordered:
            self._publish_odom(vehicle)

        self._publish_tf()

        if self._tick % 5 == 0:
            self._publish_markers()
        self._tick += 1

    def _publish_odom(self, vehicle: _Vehicle) -> None:
        msg = Odometry()
        msg.header.frame_id = "map"
        msg.child_frame_id = vehicle.child_frame

        msg.pose.pose.position.x = float(vehicle.pos[0])
        msg.pose.pose.position.y = float(vehicle.pos[1])
        msg.pose.pose.position.z = float(vehicle.pos[2])
        qx, qy, qz, qw = quat_from_yaw(vehicle.yaw)
        msg.pose.pose.orientation.x = qx
        msg.pose.pose.orientation.y = qy
        msg.pose.pose.orientation.z = qz
        msg.pose.pose.orientation.w = qw

        vel_body = world_to_body_vel(vehicle.vel, vehicle.yaw)
        msg.twist.twist.linear.x = float(vel_body[0])
        msg.twist.twist.linear.y = float(vel_body[1])
        msg.twist.twist.linear.z = float(vel_body[2])
        msg.twist.twist.angular.z = float(vehicle.yaw_rate)

        msg.header.stamp = self.get_clock().now().to_msg()
        vehicle.odom_pub.publish(msg)

    def _publish_tf(self) -> None:
        stamp = self.get_clock().now().to_msg()
        transforms = []
        for vehicle in self.vehicles:
            t = TransformStamped()
            t.header.stamp = stamp
            t.header.frame_id = "map"
            t.child_frame_id = vehicle.child_frame
            t.transform.translation.x = float(vehicle.pos[0])
            t.transform.translation.y = float(vehicle.pos[1])
            t.transform.translation.z = float(vehicle.pos[2])
            qx, qy, qz, qw = quat_from_yaw(vehicle.yaw)
            t.transform.rotation.x = qx
            t.transform.rotation.y = qy
            t.transform.rotation.z = qz
            t.transform.rotation.w = qw
            transforms.append(t)
        self.tf_broadcaster.sendTransform(transforms)

    def _publish_markers(self) -> None:
        marker_array = MarkerArray()
        for idx, vehicle in enumerate(self.vehicles):
            if vehicle.is_leader:
                r, g, b = 1.0, 0.75, 0.0  # gold
            elif idx % 2 == 1:
                r, g, b = 0.0, 0.85, 1.0  # cyan
            else:
                r, g, b = 0.2, 1.0, 0.4  # green
            a = 0.25 if vehicle.landed else 1.0

            qx, qy, qz, qw = quat_from_yaw(vehicle.yaw)

            sphere = Marker()
            sphere.header.frame_id = "map"
            sphere.header.stamp = self.get_clock().now().to_msg()
            sphere.ns = "swarm_vehicles"
            sphere.id = 2 * idx
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose.position.x = float(vehicle.pos[0])
            sphere.pose.position.y = float(vehicle.pos[1])
            sphere.pose.position.z = float(vehicle.pos[2])
            sphere.pose.orientation.w = 1.0
            sphere.scale.x = 0.35
            sphere.scale.y = 0.35
            sphere.scale.z = 0.35
            sphere.color.r = r
            sphere.color.g = g
            sphere.color.b = b
            sphere.color.a = a
            marker_array.markers.append(sphere)

            arrow = Marker()
            arrow.header.frame_id = "map"
            arrow.header.stamp = sphere.header.stamp
            arrow.ns = "swarm_headings"
            arrow.id = 2 * idx + 1
            arrow.type = Marker.ARROW
            arrow.action = Marker.ADD
            arrow.pose.position.x = float(vehicle.pos[0])
            arrow.pose.position.y = float(vehicle.pos[1])
            arrow.pose.position.z = float(vehicle.pos[2])
            arrow.pose.orientation.x = qx
            arrow.pose.orientation.y = qy
            arrow.pose.orientation.z = qz
            arrow.pose.orientation.w = qw
            arrow.scale.x = 0.9
            arrow.scale.y = 0.12
            arrow.scale.z = 0.12
            arrow.color.r = r
            arrow.color.g = g
            arrow.color.b = b
            arrow.color.a = a
            marker_array.markers.append(arrow)

        self.marker_pub.publish(marker_array)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = SimNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError as exc:
        if rclpy.ok() and "Unable to convert call argument" not in str(exc):
            raise
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
