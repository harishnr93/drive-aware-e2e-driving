"""ROS 2 node: vehicle simulator of the mini stack (not Autoware code).

Stands in for ``autoware_simple_planning_simulator`` (``DELAY_STEER_ACC_GEARED``) with the same
topic names after the remaps in ``scripts/run_autoware_demo.sh --mini``:

  input/initialpose                 geometry_msgs/PoseWithCovarianceStamped  (resets the car)
  input/initialtwist                geometry_msgs/TwistStamped               (initial speed)
  input/ackermann_control_command   autoware_control_msgs/Control
  output/odometry                   nav_msgs/Odometry                        (map -> base_link)
  output/acceleration               geometry_msgs/AccelWithCovarianceStamped
  output/steering                   autoware_vehicle_msgs/SteeringReport
  TF map -> base_link

Delays, time constants and limits are read as parameters with the names of Autoware's
simulator, so the same ``simulator.param.yaml`` configures both.
"""

from __future__ import annotations

import math

import rclpy
from autoware_control_msgs.msg import Control
from autoware_vehicle_msgs.msg import SteeringReport
from geometry_msgs.msg import (
    AccelWithCovarianceStamped,
    PoseWithCovarianceStamped,
    TransformStamped,
    TwistStamped,
)
from nav_msgs.msg import Odometry
from rclpy._rclpy_pybind11 import RCLError
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from tf2_ros import TransformBroadcaster

from driveaware.interop.autoware import yaw_to_quaternion
from driveaware.interop.mini_stack import DelayedVehicle, VehicleModelParams

PARAMS = (
    "vel_lim",
    "steer_lim",
    "steer_rate_lim",
    "acc_time_delay",
    "acc_time_constant",
    "steer_time_delay",
    "steer_time_constant",
)


class MiniVehicle(Node):
    def __init__(self) -> None:
        super().__init__(
            "mini_vehicle",
            allow_undeclared_parameters=True,
            automatically_declare_parameters_from_overrides=True,
        )
        defaults = VehicleModelParams()
        kw = {k: float(self._param(k, getattr(defaults, k))) for k in PARAMS}
        kw["wheelbase"] = float(self._param("wheel_base", defaults.wheelbase))
        dt = float(self._param("timer_sampling_time_ms", 25)) / 1000.0
        self.vehicle = DelayedVehicle(VehicleModelParams(**kw), dt=dt)
        self.initialized = False
        self.steer_cmd = 0.0
        self.acc_cmd = 0.0
        self.init_v = 0.0
        self.tf = TransformBroadcaster(self)
        self.pub_odom = self.create_publisher(Odometry, "output/odometry", 1)
        self.pub_acc = self.create_publisher(AccelWithCovarianceStamped, "output/acceleration", 1)
        self.pub_steer = self.create_publisher(SteeringReport, "output/steering", 1)
        self.create_subscription(PoseWithCovarianceStamped, "input/initialpose", self._on_pose, 1)
        self.create_subscription(TwistStamped, "input/initialtwist", self._on_twist, 1)
        self.create_subscription(Control, "input/ackermann_control_command", self._on_cmd, 1)
        self.create_timer(dt, self._tick)
        self.get_logger().info(f"mini vehicle: {kw}, dt {dt:.3f} s")

    def _param(self, name: str, default):
        if self.has_parameter(name):
            v = self.get_parameter(name).value
            return default if v is None else v
        return default

    def _on_pose(self, msg: PoseWithCovarianceStamped) -> None:
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y**2 + q.z**2))
        self.vehicle.reset(p.x, p.y, yaw, self.init_v)
        self.steer_cmd = self.acc_cmd = 0.0
        self.initialized = True

    def _on_twist(self, msg: TwistStamped) -> None:
        self.init_v = float(msg.twist.linear.x)

    def _on_cmd(self, msg: Control) -> None:
        self.steer_cmd = float(msg.lateral.steering_tire_angle)
        self.acc_cmd = float(msg.longitudinal.acceleration)

    def _tick(self) -> None:
        if not self.initialized:
            return
        s = self.vehicle.step(self.steer_cmd, self.acc_cmd)
        stamp = self.get_clock().now().to_msg()
        q = yaw_to_quaternion(s.yaw)
        od = Odometry()
        od.header.stamp, od.header.frame_id, od.child_frame_id = stamp, "map", "base_link"
        od.pose.pose.position.x, od.pose.pose.position.y = s.x, s.y
        o = od.pose.pose.orientation
        o.x, o.y, o.z, o.w = q
        od.twist.twist.linear.x = s.v
        od.twist.twist.angular.z = self.vehicle.yaw_rate
        self.pub_odom.publish(od)
        tf = TransformStamped()
        tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp, "map", "base_link"
        tf.transform.translation.x, tf.transform.translation.y = s.x, s.y
        r = tf.transform.rotation
        r.x, r.y, r.z, r.w = q
        self.tf.sendTransform(tf)
        acc = AccelWithCovarianceStamped()
        acc.header.stamp, acc.header.frame_id = stamp, "base_link"
        acc.accel.accel.linear.x = s.acc
        self.pub_acc.publish(acc)
        self.pub_steer.publish(SteeringReport(stamp=stamp, steering_tire_angle=s.steer))


def main() -> None:
    rclpy.init()
    node = MiniVehicle()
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
