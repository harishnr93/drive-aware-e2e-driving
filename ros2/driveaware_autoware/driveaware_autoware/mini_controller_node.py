"""ROS 2 node: Autoware-style trajectory follower of the mini stack (not Autoware code).

Stands in for ``autoware_trajectory_follower_node`` with the same topic names (remapped by
``scripts/run_autoware_demo.sh --mini``):

  ~/input/reference_trajectory  autoware_planning_msgs/Trajectory  (the safety gate's output)
  ~/input/current_odometry      nav_msgs/Odometry
  ~/output/control_cmd          autoware_control_msgs/Control      (steering, speed, accel)

Lateral: pure pursuit on the pose predicted 0.2 s ahead (actuator delay compensation, as
Autoware's MPC); longitudinal: PID on the nearest point's speed with its acceleration as
feedforward (see ``driveaware.interop.mini_stack``). Runs at 30 Hz like Autoware's controller.
"""

from __future__ import annotations

import math

import numpy as np
import rclpy
from autoware_control_msgs.msg import Control
from autoware_planning_msgs.msg import Trajectory
from nav_msgs.msg import Odometry
from rclpy._rclpy_pybind11 import RCLError
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from driveaware.interop.mini_stack import TrajectoryTracker

CONTROL_PERIOD = 1.0 / 30.0


class MiniController(Node):
    def __init__(self) -> None:
        super().__init__("mini_controller")
        self.tracker = TrajectoryTracker()
        self.ref: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.odom: Odometry | None = None
        self.pub = self.create_publisher(Control, "~/output/control_cmd", 1)
        self.create_subscription(Trajectory, "~/input/reference_trajectory", self._on_traj, 1)
        self.create_subscription(Odometry, "~/input/current_odometry", self._on_odom, 1)
        self.create_timer(CONTROL_PERIOD, self._tick)

    def _on_traj(self, msg: Trajectory) -> None:
        pts = msg.points
        if not pts:
            return
        xy = np.array([[p.pose.position.x, p.pose.position.y] for p in pts])
        v = np.array([p.longitudinal_velocity_mps for p in pts])
        a = np.array([p.acceleration_mps2 for p in pts])
        self.ref = (xy, v, a)

    def _on_odom(self, msg: Odometry) -> None:
        self.odom = msg

    def _tick(self) -> None:
        if self.ref is None or self.odom is None:
            return
        p, q = self.odom.pose.pose.position, self.odom.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y**2 + q.z**2))
        v = float(self.odom.twist.twist.linear.x)
        wz = float(self.odom.twist.twist.angular.z)
        cmd = self.tracker.step(p.x, p.y, yaw, v, *self.ref, dt=CONTROL_PERIOD, yaw_rate=wz)
        stamp = self.get_clock().now().to_msg()
        out = Control()
        out.stamp = out.control_time = stamp
        out.lateral.stamp = out.lateral.control_time = stamp
        out.lateral.steering_tire_angle = cmd.steering
        out.longitudinal.stamp = out.longitudinal.control_time = stamp
        out.longitudinal.velocity = cmd.speed
        out.longitudinal.acceleration = cmd.acceleration
        out.longitudinal.is_defined_acceleration = True
        self.pub.publish(out)


def main() -> None:
    rclpy.init()
    node = MiniController()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, RCLError):  # shutdown by signal
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
