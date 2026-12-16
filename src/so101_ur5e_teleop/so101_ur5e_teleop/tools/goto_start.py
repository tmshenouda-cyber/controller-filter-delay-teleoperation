#!/usr/bin/env python3
"""Move the UR5e to a non-singular start pose before servoing.

Why this exists: the mock hardware boots at
    [0.0, -1.57, 0.0, -1.57, 0.0, 0.0]
(ur_description/config/initial_positions.yaml). elbow_joint = 0 means the arm is
fully extended, which is exactly the elbow singularity -- the Jacobian condition
number there is ~3e16. MoveIt Servo correctly refuses to move and spams
"Very close to a singularity, emergency stop" forever.

ur_control.launch.py does not expose initial_positions_file as a launch
argument, so the description cannot be overridden from our launch files. Moving
the arm after startup is the practical fix, and it is what you want on real
hardware anyway.

Condition numbers of the default start pose vs. this one:
    mock default (elbow=0) : 3.3e16   -> emergency stop
    DEFAULT_START below    : 8.3      -> clear

Motion is ramped, never a position jump. On real hardware a step command to
forward_position_controller would be violent; the ramp keeps it tame, but you
should still watch the arm the first time.
"""
import math
import sys
import time

import numpy as np
import rclpy
from controller_manager_msgs.srv import ListControllers, SwitchController
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

try:
    from ..config.IK import UR5E_JOINTS
except ImportError:
    from config.IK import UR5E_JOINTS

# Classic UR "ready" pose: elbow bent 90 deg, wrist_2 at +90 deg to stay clear
# of the wrist singularity. cond(J) = 8.3.
DEFAULT_START = [0.0, -1.57, -1.57, -1.57, 1.57, 0.0]

POSITION_CONTROLLER = 'forward_position_controller'
# The teleop bridge runs under this one; restore it so the next launch is happy.
VELOCITY_CONTROLLER = 'forward_velocity_controller'

DEFAULT_DURATION_SEC = 4.0
RATE_HZ = 100.0
SETTLE_TOLERANCE_RAD = 0.02


class GotoStart(Node):

    def __init__(self):
        super().__init__('goto_start')
        self.declare_parameter('target', DEFAULT_START)
        self.declare_parameter('duration_sec', DEFAULT_DURATION_SEC)
        self.declare_parameter('command_topic', '/forward_position_controller/commands')

        self.target = list(self.get_parameter('target').value)
        self.duration = float(self.get_parameter('duration_sec').value)
        if len(self.target) != 6:
            raise ValueError(f'target must have 6 values, got {len(self.target)}')

        self.positions = {}
        self.create_subscription(JointState, '/joint_states', self._cb, 10)
        self.pub = self.create_publisher(
            Float64MultiArray, self.get_parameter('command_topic').value, 10)
        self.switch_client = self.create_client(
            SwitchController, '/controller_manager/switch_controller')
        self.list_client = self.create_client(
            ListControllers, '/controller_manager/list_controllers')
        self.restore_velocity = False

    def _state(self, name):
        if not self.list_client.wait_for_service(timeout_sec=5.0):
            return None
        fut = self.list_client.call_async(ListControllers.Request())
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        res = fut.result()
        if res is None:
            return None
        for c in res.controller:
            if c.name == name:
                return c.state
        return None

    def _switch(self, activate, deactivate):
        if not self.switch_client.wait_for_service(timeout_sec=5.0):
            return False
        req = SwitchController.Request()
        req.activate_controllers = activate
        req.deactivate_controllers = deactivate
        req.strictness = SwitchController.Request.BEST_EFFORT
        fut = self.switch_client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        return True

    def ensure_position_controller(self):
        """Position commands need forward_position_controller active.

        The teleop bridge leaves forward_velocity_controller active, which holds
        the velocity command interfaces. Publishing positions then does nothing
        at all, silently -- so switch, and remember to switch back.
        """
        if self._state(POSITION_CONTROLLER) == 'active':
            return True
        self.restore_velocity = self._state(VELOCITY_CONTROLLER) == 'active'
        self._switch([POSITION_CONTROLLER], [VELOCITY_CONTROLLER])
        if self._state(POSITION_CONTROLLER) == 'active':
            self.get_logger().info(f'Switched to {POSITION_CONTROLLER}.')
            return True
        self.get_logger().error(
            f'Could not activate {POSITION_CONTROLLER}; cannot command a pose.')
        return False

    def restore_controller(self):
        if self.restore_velocity:
            self._switch([VELOCITY_CONTROLLER], [POSITION_CONTROLLER])
            self.get_logger().info(f'Restored {VELOCITY_CONTROLLER}.')

    def _cb(self, msg):
        for name, pos in zip(msg.name, msg.position):
            self.positions[name] = pos

    def _current(self):
        return [self.positions[j] for j in UR5E_JOINTS]

    def wait_for_state(self, timeout=15.0):
        deadline = time.time() + timeout
        while rclpy.ok() and time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            if all(j in self.positions for j in UR5E_JOINTS):
                return True
        return False

    def run(self):
        if not self.wait_for_state():
            self.get_logger().error('No /joint_states. Is the driver up?')
            return 1

        if not self.ensure_position_controller():
            return 1

        start = np.array(self._current())
        goal = np.array(self.target)
        delta = goal - start
        self.get_logger().info(
            f'Ramping to {[round(v, 3) for v in self.target]} over {self.duration:g}s '
            f'(max joint move {np.max(np.abs(delta)):.3f} rad).')

        steps = max(1, int(self.duration * RATE_HZ))
        for i in range(steps + 1):
            # Smoothstep in time: zero velocity at both ends, so the arm eases
            # out of rest and into the goal rather than stepping.
            s = i / steps
            blend = s * s * (3.0 - 2.0 * s)
            cmd = start + delta * blend
            self.pub.publish(Float64MultiArray(data=cmd.tolist()))
            rclpy.spin_once(self, timeout_sec=0.0)
            time.sleep(1.0 / RATE_HZ)

        for _ in range(30):
            rclpy.spin_once(self, timeout_sec=0.05)
        err = np.max(np.abs(np.array(self._current()) - goal))
        self.restore_controller()
        if err <= SETTLE_TOLERANCE_RAD:
            self.get_logger().info(f'At start pose (max error {err:.4f} rad).')
            return 0
        self.get_logger().warn(
            f'Did not fully reach start pose: max error {err:.4f} rad.')
        return 1


def main(args=None):
    rclpy.init(args=args)
    node = None
    code = 1
    try:
        node = GotoStart()
        code = node.run()
    except KeyboardInterrupt:
        code = 130
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()
