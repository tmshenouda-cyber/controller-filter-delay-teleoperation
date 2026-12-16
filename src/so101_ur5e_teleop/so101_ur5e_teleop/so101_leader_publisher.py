#!/usr/bin/env python3
"""Reads the SO-101 leader's Feetech STS3215 servos and publishes JointState.

Analogous to the earlier dynamixel_joint_publisher.py, with three differences
that come from the hardware rather than from preference:

1. Feetech STS, not Dynamixel. Different SDK (scservo_sdk), different control
   table, 1 Mbaud instead of 57600. The protocol is otherwise a close relative
   of Dynamixel Protocol 1.0.

2. No homing and no gravity compensation. The SO-101 leader is designed to be
   backdriven by hand, so the right startup behaviour is simply to disable
   torque on every servo and read. There is no motor to drive to a home
   position and no holding current to cancel.

3. One GroupSyncRead per cycle instead of N individual reads. At 100 Hz with six
   servos, sequential reads would spend most of the period waiting on bus
   round-trips.

Joint angles are published in radians using the URDF's sign and zero
conventions; see JOINT_ZERO_OFFSET_TICKS and DIRECTION_SIGN below.
"""
import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

from scservo_sdk import PortHandler, PacketHandler, GroupSyncRead, COMM_SUCCESS

# --- BUS CONFIGURATION -------------------------------------------------------
# Stable by-id path; /dev/ttyACMn ordering is not stable across reboots or when
# a second arm is plugged in.
DEFAULT_PORT = '/dev/ttyACM0'
DEFAULT_BAUDRATE = 1000000
PROTOCOL_END = 0        # 0 = STS series (little-endian). 1 = SCS (big-endian).

# --- STS3215 CONTROL TABLE ---------------------------------------------------
ADDR_TORQUE_ENABLE = 40      # 1 byte
ADDR_GOAL_POSITION = 42      # 2 bytes
ADDR_PRESENT_POSITION = 56   # 2 bytes
ADDR_PRESENT_VOLTAGE = 62    # 1 byte
ADDR_PRESENT_TEMPERATURE = 63  # 1 byte

TORQUE_DISABLE = 0
TORQUE_ENABLE = 1

TICKS_PER_REV = 4096
TICKS_CENTER = 2048
RAD_PER_TICK = 2.0 * math.pi / TICKS_PER_REV

# --- JOINT MAP ---------------------------------------------------------------
# Servo ID -> URDF joint name, base outward. Verified against the physical arm:
# IDs 1-6 all responded at 1 Mbaud reporting model 777 (STS3215).
JOINT_MAP = [
    (1, 'shoulder_pan'),
    (2, 'shoulder_lift'),
    (3, 'elbow_flex'),
    (4, 'wrist_flex'),
    (5, 'wrist_roll'),
    (6, 'gripper'),      # the leader's trigger, not an arm joint
]

TRIGGER_ID = 6
TRIGGER_JOINT = 'gripper'

# Raw tick value each joint reads when the arm is at the URDF zero pose.
# Measure these with:  ros2 run so101_ur5e_teleop leader_calibrate
#
# For a joint whose URDF limits are symmetric, park it against each mechanical
# stop and take the midpoint of the two tick readings -- the stops straddle
# zero, so their midpoint IS the zero pose. That needs no eyeballing of a zero
# posture and does not depend on DIRECTION_SIGN. `leader_calibrate --midpoint`
# does the arithmetic and cross-checks measured travel against the URDF.
#
# A joint left to hang does NOT settle on a stop -- it settles wherever gravity
# parks it, which reads like a stable limit and is not one. shoulder_lift sat at
# 858 all morning and looked like a stop; its real lower stop is 848. Trust the
# travel cross-check, not the stillness of a reading.
#
# 2026-08-28, measured on this arm. Travel is measured vs URDF travel:
#   elbow_flex     stops 1041 / 3240  -> 2139.  193.6 deg vs 193.7. Held-stop
#                  measurement and a later full sweep agreed to within 1 tick.
#   shoulder_lift  stops  848 / 3221  -> 2034.  208.6 deg vs 200.0
#   wrist_flex     stops  841 / 3069  -> 1955.  195.8 deg vs 190.0. A second
#                  sweep gave 1957, 2 ticks away.
#   wrist_roll     stops  180 / 3978  -> 2079.  333.8 deg vs 320.0
# Those exceed their URDF travel rather than falling short, so both stops were
# genuinely reached; the URDF limits are the conservative software ones.
#
#   shoulder_pan   stops  897 / 3260  -> 2078.  207.7 deg vs 220.0
# shoulder_pan is the one exception: it measures SHORT of the URDF. Two separate
# sweeps agreed on the travel (208.4 and 207.7 deg) and on each end individually
# (min 900/897, max 3271/3260), and an end that repeats to a few ticks across
# sweeps is a mechanical stop rather than a sweep that gave up early. Read that
# as the URDF's +/-110 deg being optimistic for this build. If the twin ever
# looks rotated about the base, this offset is the first thing to re-measure.
#
#   gripper (trigger)  stops 1635 / 2790 -> 1749.  101.5 deg vs 110.0
# The trigger cannot use the midpoint method: its URDF limits are asymmetric
# (-10 .. +100 deg), so the stops do not straddle zero and their midpoint is not
# the zero pose. It is anchored on the RELEASED end instead, which a spring
# returns to and is therefore the repeatable reference; the offset is
# open_ticks - lower_limit/RAD_PER_TICK.
#
# Its travel measures 8.5 deg SHORT of the URDF, so the two possible anchors
# disagree by 97 ticks and only one can be honoured. Anchored open, a fully
# squeezed trigger renders ~8.5 deg shy of the URDF's upper limit. Fixing that
# properly means correcting the URDF limit to the measured travel, not moving
# this offset -- moving it would just shift the error to the released end, where
# it is more visible because that is where the trigger sits at rest.
JOINT_ZERO_OFFSET_TICKS = {
    'shoulder_pan':  2078,
    'shoulder_lift': 2034,
    'elbow_flex':    2139,
    'wrist_flex':    1955,
    'wrist_roll':    2079,
    'gripper':       1749,
}

# Flip to -1 where increasing ticks rotates opposite to the URDF <axis>.
DIRECTION_SIGN = {
    'shoulder_pan':   1,
    'shoulder_lift':  1,
    'elbow_flex':     1,
    'wrist_flex':     1,
    'wrist_roll':     1,
    'gripper':        1,
}

# Trigger travel, in raw ticks, from fully open to fully squeezed. Normalises
# the trigger to 0.0-1.0 for the gripper bridge.
#
# 2026-08-31, measured on this arm by cycling the trigger through its full
# travel for 21 s and taking the extremes of 2118 samples. The previous values
# (2048 / 2900) were placeholders and both wrong: with open assumed at 2048, a
# fully RELEASED trigger already normalised to ~0.36, so the Robotiq sat a third
# closed at rest and could never be commanded fully open.
TRIGGER_OPEN_TICKS = 1635
TRIGGER_CLOSED_TICKS = 2790

PUBLISH_RATE_HZ = 100.0
# Only warn about read failures this often, so a flaky bus does not flood logs.
READ_FAIL_LOG_PERIOD_SEC = 1.0


def _port_error_help(port, exc):
    """Turn a serial open failure into something actionable.

    Permission denied here is almost always the dialout group not being active
    in the *current login session* rather than missing membership: usermod
    records it immediately, but a running process keeps the group set it was
    given at login. A new terminal tab inherits from its parent (your editor or
    desktop session), so it does not help either.
    """
    import os

    detail = f'{type(exc).__name__}: {exc}' if isinstance(exc, Exception) else str(exc)
    lines = [f'Could not open {port}', f'  {detail}', '']

    if not os.path.exists(port):
        lines += [
            'The port does not exist. Check the USB cable, and confirm the',
            'by-id path with:  ls -l /dev/serial/by-id/',
        ]
        return '\n'.join(lines)

    in_group = 'dialout' in os.popen('id -nG').read().split()
    if in_group:
        lines += [
            'You are in the dialout group and the port exists, so this is not',
            'the usual permissions problem. Check whether another process holds',
            'the port:  fuser -v ' + port,
        ]
    else:
        lines += [
            'This session is NOT in the dialout group.',
            '',
            'Best fix: log out and back in (restarting only the terminal is not',
            'enough -- it inherits its group set from its parent process).',
            '',
            'If the group was never granted:  sudo usermod -aG dialout $USER',
            '',
            'Per-terminal shortcut, but RE-SOURCE ROS afterwards:',
            '    newgrp dialout',
            '    source /opt/ros/jazzy/setup.bash',
            '    source ~/teleop_ws/install/setup.bash',
            '',
            'The re-source is not optional. newgrp is setuid root, and the',
            'dynamic linker strips LD_LIBRARY_PATH from setuid processes. PATH',
            'survives, so ros2 still launches, but every ROS shared library goes',
            'missing -- you get "librcl_action.so: cannot open shared object',
            'file" from a completely unrelated-looking traceback.',
        ]
    return '\n'.join(lines)


class SO101LeaderPublisher(Node):

    def __init__(self):
        super().__init__('so101_leader_publisher')

        self.declare_parameter('port', DEFAULT_PORT)
        self.declare_parameter('baudrate', DEFAULT_BAUDRATE)
        self.declare_parameter('publish_rate_hz', PUBLISH_RATE_HZ)
        self.declare_parameter('joint_states_topic', '/so101_leader/joint_states')
        self.declare_parameter('trigger_topic', '/so101_leader/trigger')

        port = self.get_parameter('port').value
        baud = int(self.get_parameter('baudrate').value)
        rate = float(self.get_parameter('publish_rate_hz').value)

        self.joint_pub = self.create_publisher(
            JointState, self.get_parameter('joint_states_topic').value, 10)
        self.trigger_pub = self.create_publisher(
            Float64, self.get_parameter('trigger_topic').value, 10)

        self.port_handler = PortHandler(port)
        self.packet_handler = PacketHandler(PROTOCOL_END)

        # openPort() raises SerialException rather than returning False on a
        # permission error, so the friendly message has to come from an except
        # block -- a bare "if not openPort()" never runs and the user gets a raw
        # pyserial traceback instead.
        try:
            opened = self.port_handler.openPort()
        except Exception as exc:
            raise RuntimeError(_port_error_help(port, exc)) from exc
        if not opened:
            raise RuntimeError(_port_error_help(port, 'openPort() returned False'))
        self.get_logger().info(f'Opened {port}')

        if not self.port_handler.setBaudRate(baud):
            raise RuntimeError(f'Failed to set baudrate {baud}.')
        self.get_logger().info(f'Baudrate {baud}')

        self._verify_servos()
        self._disable_all_torque()

        # One sync-read covering every servo's 2-byte present position.
        self.sync_read = GroupSyncRead(
            self.port_handler, self.packet_handler, ADDR_PRESENT_POSITION, 2)
        for sid, _ in JOINT_MAP:
            if not self.sync_read.addParam(sid):
                raise RuntimeError(f'GroupSyncRead.addParam failed for ID {sid}')

        self._last_fail_log = self.get_clock().now()
        self.create_timer(1.0 / rate, self._timer_callback)
        self.get_logger().info(
            f'SO-101 leader publisher up at {rate:g} Hz. Arm is backdriveable.')

    # ------------------------------------------------------------------ setup

    def _verify_servos(self):
        """Ping every expected servo up front, so a missing or mis-ID'd motor
        fails loudly here instead of silently producing a wrong TCP later."""
        missing = []
        for sid, name in JOINT_MAP:
            model, comm, err = self.packet_handler.ping(self.port_handler, sid)
            if comm != COMM_SUCCESS:
                missing.append(f'ID {sid} ({name})')
            else:
                self.get_logger().info(f'  ID {sid:>2} {name:<14} model={model} err={err}')
        if missing:
            raise RuntimeError(
                'Servos did not respond: ' + ', '.join(missing) +
                '. Check arm power -- the USB adapter enumerates even with the '
                'servo bus unpowered.'
            )

    def _disable_all_torque(self):
        """Leader must be freely backdriveable."""
        for sid, name in JOINT_MAP:
            comm, err = self.packet_handler.write1ByteTxRx(
                self.port_handler, sid, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
            if comm != COMM_SUCCESS:
                self.get_logger().warn(f'Could not disable torque on {name} (ID {sid}).')
        self.get_logger().info('Torque disabled on all servos.')

    # ------------------------------------------------------------- conversion

    @staticmethod
    def _ticks_to_rad(ticks, name):
        offset = JOINT_ZERO_OFFSET_TICKS.get(name, TICKS_CENTER)
        return DIRECTION_SIGN.get(name, 1) * (ticks - offset) * RAD_PER_TICK

    @staticmethod
    def _trigger_normalised(ticks):
        """Trigger position as 0.0 (open) to 1.0 (fully squeezed)."""
        span = TRIGGER_CLOSED_TICKS - TRIGGER_OPEN_TICKS
        if span == 0:
            return 0.0
        return max(0.0, min(1.0, (ticks - TRIGGER_OPEN_TICKS) / span))

    # ---------------------------------------------------------------- streaming

    def _timer_callback(self):
        comm = self.sync_read.txRxPacket()
        if comm != COMM_SUCCESS:
            self._throttled_warn(
                f'Sync read failed: {self.packet_handler.getTxRxResult(comm)}')
            return

        names, positions = [], []
        trigger_ticks = None
        for sid, name in JOINT_MAP:
            if not self.sync_read.isAvailable(sid, ADDR_PRESENT_POSITION, 2):
                self._throttled_warn(f'No data for ID {sid} ({name}).')
                continue
            ticks = self.sync_read.getData(sid, ADDR_PRESENT_POSITION, 2)
            names.append(name)
            positions.append(self._ticks_to_rad(ticks, name))
            if sid == TRIGGER_ID:
                trigger_ticks = ticks

        if not names:
            return

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = names
        msg.position = positions
        self.joint_pub.publish(msg)

        if trigger_ticks is not None:
            self.trigger_pub.publish(
                Float64(data=self._trigger_normalised(trigger_ticks)))

    def _throttled_warn(self, text):
        now = self.get_clock().now()
        if (now - self._last_fail_log).nanoseconds * 1e-9 >= READ_FAIL_LOG_PERIOD_SEC:
            self.get_logger().warn(text)
            self._last_fail_log = now

    def destroy_node(self):
        self.get_logger().info('Closing serial port.')
        try:
            self.port_handler.closePort()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SO101LeaderPublisher()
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
