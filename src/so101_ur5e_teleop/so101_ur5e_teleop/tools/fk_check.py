#!/usr/bin/env python3
"""Live readout of the leader FK -- bring-up and sanity-check tool.

Subscribes to the leader's JointState and prints the resulting TCP pose plus the
displacement from wherever the arm was when this started. Nothing is commanded,
so this is safe to run with the UR5e powered off or absent.

Use it to answer, in order:

  1. Are the joint angles sane? Move one joint at a time and watch that only the
     expected angle changes, in the expected direction.
  2. Is the FK chain right? Move the arm in a straight line by hand and check the
     TCP moves in a straight line in the printout.
  3. Which way is which? Note which TCP axis moves when you move your hand
     "forward" -- that determines FRAME_ROTATION_RAD and the direction signs in
     config/IK.py.

    ros2 run so101_ur5e_teleop fk_check --ros-args -p leader_urdf:=/path/to.urdf
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

try:
    from ..config.FK import SO101LeaderFK, SO101_ARM_JOINTS
except ImportError:
    from config.FK import SO101LeaderFK, SO101_ARM_JOINTS


def _rpy_from_matrix(R):
    """Inverse of the URDF rpy convention, for human-readable output."""
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(pitch)) > 1e-6:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        yaw = 0.0
    return roll, pitch, yaw


class FkCheck(Node):

    def __init__(self):
        super().__init__('fk_check')
        self.declare_parameter('leader_urdf', '')
        self.declare_parameter('joint_states_topic', '/so101_leader/joint_states')
        self.declare_parameter('print_rate_hz', 5.0)

        urdf = self.get_parameter('leader_urdf').value or None
        self.fk = SO101LeaderFK(urdf)
        print(self.fk.describe(), flush=True)

        self.positions = {}
        self.origin = None
        self.create_subscription(
            JointState, self.get_parameter('joint_states_topic').value,
            self._cb, 10)
        self.create_timer(
            1.0 / float(self.get_parameter('print_rate_hz').value), self._print)

    def _cb(self, msg):
        for name, pos in zip(msg.name, msg.position):
            self.positions[name] = pos

    def _print(self):
        if not all(j in self.positions for j in SO101_ARM_JOINTS):
            missing = [j for j in SO101_ARM_JOINTS if j not in self.positions]
            self.get_logger().warn(f'Waiting for joints: {missing}', throttle_duration_sec=2.0)
            return
        angles = [self.positions[j] for j in SO101_ARM_JOINTS]
        T = self.fk.fk(angles)
        p = T[:3, 3]
        if self.origin is None:
            self.origin = p.copy()
            print(f'\nOrigin captured at [{p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f}]\n', flush=True)
        d = p - self.origin
        roll, pitch, yaw = _rpy_from_matrix(T[:3, :3])
        joints = '  '.join(f'{n[:9]}={a:+.3f}' for n, a in zip(SO101_ARM_JOINTS, angles))
        print(
            f'{joints}\n'
            f'   TCP  [{p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f}]   '
            f'rpy [{roll:+.3f}, {pitch:+.3f}, {yaw:+.3f}]\n'
            f'   d    [{d[0]:+.4f}, {d[1]:+.4f}, {d[2]:+.4f}]   '
            f'|d| {np.linalg.norm(d):.4f} m\n',
            flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = FkCheck()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
