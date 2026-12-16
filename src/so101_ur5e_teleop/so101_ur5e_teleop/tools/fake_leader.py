#!/usr/bin/env python3
"""Synthetic SO-101 leader: continuous sinusoid so the retargeting is always
tracking live motion rather than a settled step.

Publishes the same topic and joint names as so101_leader_publisher, so the
bridge cannot tell the difference. Run with the real leader node stopped.
"""
import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex',
          'wrist_flex', 'wrist_roll', 'gripper']
AMPLITUDE = 0.15   # rad -- see tools/sim_kinematics.py --amplitude.
# WORKSPACE_SCALE multiplies this before it reaches the follower. At the
# previous 0.35 the UR5e travelled ~69 cm, ran the Jacobian condition number
# to 89, pulled singularity scaling to 0.69 and saturated the velocity clamp,
# which makes every recorded tick a measurement of the safety layers rather
# than of the retargeting. 0.15 stays well clear (cond 3.6, nothing engages).
PERIOD = 10.0      # s -- slow enough that the spring-damper filter tracks it


class FakeLeader(Node):
    """Synthetic leader. Parameters: waveform (sine|step), amplitude, period.

    `sine` is the continuous sweep, used for the pipeline comparison: both
    pipelines see a bit-identical input, so any difference in the output is the
    pipeline's rather than the operator's.

    `step` is a square wave, and exists for the latency measurement. Latency is
    estimated from the peak of a cross-correlation, and that peak's width scales
    inversely with the bandwidth of the signals being correlated -- a hand cannot
    produce an edge sharp enough to localise it better than a few hundred
    milliseconds, which is what limited both the earlier study and the first runs
    here. A square wave has a genuinely sharp edge, so the peak collapses and the
    lag is well determined.

    The dwell must be long enough for the follower to settle before the next
    edge; at the default 3 s it is many times the prefilter's ~160 ms group
    delay, so each edge is independent.
    """

    def __init__(self):
        super().__init__('fake_leader')
        self.declare_parameter('waveform', 'sine')
        self.declare_parameter('amplitude', AMPLITUDE)
        self.declare_parameter('period', PERIOD)
        self.declare_parameter('dwell', 3.0)

        self.waveform = self.get_parameter('waveform').value
        self.amp = float(self.get_parameter('amplitude').value)
        self.period = float(self.get_parameter('period').value)
        self.dwell = float(self.get_parameter('dwell').value)
        if self.waveform not in ('sine', 'step'):
            raise ValueError(f"waveform must be 'sine' or 'step', got {self.waveform!r}")

        self.pub = self.create_publisher(JointState, '/so101_leader/joint_states', 10)
        self.t = 0.0
        self.create_timer(0.01, self.tick)
        if self.waveform == 'sine':
            self.get_logger().info(
                f'Fake leader: sine, +/-{self.amp} rad, {self.period}s period.')
        else:
            self.get_logger().info(
                f'Fake leader: step, +/-{self.amp} rad, {self.dwell}s dwell '
                f'(latency measurement -- sharp edges).')

    def _shape(self):
        if self.waveform == 'sine':
            phase = 2.0 * math.pi * self.t / self.period
            return math.sin(phase), 0.2 * math.sin(phase * 0.5)
        # Square wave: alternate sign every `dwell` seconds. The second joint is
        # held still so the edge appears on one axis only and the correlation is
        # unambiguous about which motion it is measuring.
        return (1.0 if int(self.t / self.dwell) % 2 == 0 else -1.0), 0.0

    def tick(self):
        self.t += 0.01
        a, b = self._shape()
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = JOINTS
        msg.position = [self.amp * a, b, 0.0, 0.0, 0.0, 0.0]
        self.pub.publish(msg)


def main():
    rclpy.init()
    try:
        rclpy.spin(FakeLeader())
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
