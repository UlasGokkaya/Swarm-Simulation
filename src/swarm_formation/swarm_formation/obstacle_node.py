import math
import time

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from visualization_msgs.msg import Marker, MarkerArray
from swarm_interfaces.msg import Obstacle, ObstacleArray
from swarm_formation.qos import telemetry_qos, marker_qos
from swarm_formation.core.kinematics import body_to_world_vel

try:
    from rclpy.executors import ExternalShutdownException
except ImportError:  # pragma: no cover
    try:
        from rclpy._rclpy_pybind11 import ExternalShutdownException
    except ImportError:
        ExternalShutdownException = KeyboardInterrupt


def _resolve_qos(qos):
    return qos() if callable(qos) else qos


def _yaw_from_quaternion(q):
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


class ObstacleNode(Node):
    def __init__(self):
        super().__init__('obstacle_node')

        self.declare_parameter('scenario', 'default')
        self.declare_parameter('rate_hz', 20.0)
        self.declare_parameter('obstacle_radius', 0.5)
        self.declare_parameter('safety_radius', 0.5)

        self.scenario = str(self.get_parameter('scenario').value)
        self.rate_hz = float(self.get_parameter('rate_hz').value)
        self.obstacle_radius = float(self.get_parameter('obstacle_radius').value)
        self.safety_radius = float(self.get_parameter('safety_radius').value)

        if self.rate_hz <= 0.0:
            self.rate_hz = 20.0

        self.motion_start = None

        self.odom_sub = self.create_subscription(
            Odometry,
            '/leader/odom',
            self._on_leader_odom,
            _resolve_qos(telemetry_qos),
        )

        self.obstacle_pub = self.create_publisher(
            ObstacleArray,
            '/obstacles',
            _resolve_qos(telemetry_qos),
        )
        self.marker_pub = self.create_publisher(
            MarkerArray,
            '/obstacles/markers',
            _resolve_qos(marker_qos),
        )

        self.timer = self.create_timer(1.0 / self.rate_hz, self._publish)

    def _on_leader_odom(self, msg):
        twist = msg.twist.twist
        vx = float(twist.linear.x)
        vy = float(twist.linear.y)
        yaw = _yaw_from_quaternion(msg.pose.pose.orientation)
        try:
            world = body_to_world_vel(vx, vy, yaw)
            wx, wy = float(world[0]), float(world[1])
        except Exception:
            wx, wy = vx, vy

        speed = math.hypot(wx, wy)
        if self.motion_start is None and speed > 0.1:
            self.motion_start = time.monotonic()

    def _t_motion(self):
        if self.motion_start is None:
            return None
        return max(0.0, time.monotonic() - self.motion_start)

    def _parked_obstacles(self):
        if self.scenario == 'collision':
            return [(1, 6.0, -12.0), (2, 8.0, 12.0)]
        return [(1, 7.0, -12.0), (2, 14.0, 12.0)]

    def _compute_obstacles(self):
        if self.scenario == 'none':
            return []

        t = self._t_motion()
        if t is None:
            return [(oid, x, y, 0.0, 0.0) for oid, x, y in self._parked_obstacles()]

        if self.scenario == 'collision':
            y1 = min(-5.5 + 0.55 * t, 6.5)
            vy1 = 0.55 if y1 < 6.5 else 0.0
            y2 = max(6.5 - 0.55 * t, -6.5)
            vy2 = -0.55 if y2 > -6.5 else 0.0
            return [
                (1, 6.0, y1, 0.0, vy1),
                (2, 8.0, y2, 0.0, vy2),
            ]

        # default scenario
        y1 = min(-6.0 + 0.55 * t, 6.0)
        vy1 = 0.55 if -6.0 <= y1 < 6.0 else 0.0

        cx, cy, orbit_r, omega = 14.0, 3.6, 1.8, 0.35
        angle = math.pi / 2.0 + omega * t
        x2 = cx + orbit_r * math.cos(angle)
        y2 = cy + orbit_r * math.sin(angle)
        vx2 = -orbit_r * omega * math.sin(angle)
        vy2 = orbit_r * omega * math.cos(angle)

        return [
            (1, 7.0, y1, 0.0, vy1),
            (2, x2, y2, vx2, vy2),
        ]

    def _publish(self):
        now = self.get_clock().now().to_msg()
        obstacles = self._compute_obstacles()

        array = ObstacleArray()
        array.header.stamp = now
        array.header.frame_id = 'map'

        markers = MarkerArray()

        for oid, x, y, vx, vy in obstacles:
            obs = Obstacle()
            obs.id = int(oid)
            obs.position.x = float(x)
            obs.position.y = float(y)
            obs.position.z = 1.5
            obs.velocity.x = float(vx)
            obs.velocity.y = float(vy)
            obs.velocity.z = 0.0
            obs.radius = float(self.obstacle_radius)
            array.obstacles.append(obs)

            body = Marker()
            body.header.stamp = now
            body.header.frame_id = 'map'
            body.ns = 'obstacle_body'
            body.id = int(oid) * 2
            body.type = Marker.CYLINDER
            body.action = Marker.ADD
            body.pose.position.x = float(x)
            body.pose.position.y = float(y)
            body.pose.position.z = 0.05
            body.scale.x = 2.0 * self.obstacle_radius
            body.scale.y = 2.0 * self.obstacle_radius
            body.scale.z = 0.1
            body.color.r = 1.0
            body.color.g = 0.0
            body.color.b = 0.0
            body.color.a = 0.9
            markers.markers.append(body)

            safety = Marker()
            safety.header.stamp = now
            safety.header.frame_id = 'map'
            safety.ns = 'obstacle_safety'
            safety.id = int(oid) * 2 + 1
            safety.type = Marker.CYLINDER
            safety.action = Marker.ADD
            safety.pose.position.x = float(x)
            safety.pose.position.y = float(y)
            safety.pose.position.z = 0.01
            safety.scale.x = 2.0 * self.safety_radius
            safety.scale.y = 2.0 * self.safety_radius
            safety.scale.z = 0.02
            safety.color.r = 1.0
            safety.color.g = 1.0
            safety.color.b = 0.0
            safety.color.a = 0.25
            markers.markers.append(safety)

        self.obstacle_pub.publish(array)
        self.marker_pub.publish(markers)


def main(args=None):
    node = None
    try:
        rclpy.init(args=args)
        node = ObstacleNode()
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


if __name__ == '__main__':
    main()
