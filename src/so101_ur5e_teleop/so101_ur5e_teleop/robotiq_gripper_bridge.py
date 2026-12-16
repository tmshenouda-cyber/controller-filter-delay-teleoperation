#!/usr/bin/env python3
"""SO-101 leader trigger -> Robotiq 2F-85, speaking Modbus RTU directly.

    /so101_leader/trigger  (Float64, 0.0 released .. 1.0 squeezed)
              |
              v
    this node   deadband + rate limit + 0..255 position
              |
              v
    /tmp/ttyUR  (Modbus RTU, slave 9)  ->  UR wrist RS-485  ->  gripper

Why no action server
--------------------
The previous version of this file was an action client for GripperCommand on
/robotiq_2f_85_controller/gripper_cmd. Nothing served that: robotiq_driver has
no Jazzy apt package, and the ancestor Dynamixel rig had used a *different*
action type (ParallelGripperCommand) on a different name -- so the client sat in
"waiting for server" forever, which looks like a harmless retry loop and is not.

Rather than build ros2_robotiq_gripper from source and then reconcile which
action type it happens to serve, this talks the gripper's own protocol. That
protocol was verified against this exact hardware before this file was written:
an FC04 read of 0x07D0 returned a clean status block, no fault. It is the same
register interface the ROS 1 robotiq_modbus_rtu tutorial documents.

The cost is that no /gripper_cmd action exists for other tools (MoveIt grasping,
say) to drive. For trigger teleop that costs nothing.

The keep-alive is not optional
------------------------------
The UR's RS-485 is reached through the ToolCommForwarder URCap over TCP 54321,
bridged to a PTY by socat. That session drops when the client goes idle, and
socat exits with it -- taking /tmp/ttyUR with it, so the next open() fails with
ENOENT rather than anything descriptive. Measured on this rig: a client that
opened the port and only listened for 8 s lost the link.

So this node polls status continuously (STATUS_POLL_HZ) whether or not the
trigger is moving. The poll doubles as the source of gripper feedback.

Recovering from a dropped link needs the UR driver relaunched, not just this
node -- ur_tool_comm does not restart socat on its own. The node says so
explicitly instead of retrying into a void.
"""
import sys
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from std_srvs.srv import Trigger

try:
    import serial
except ImportError:      # pragma: no cover - surfaced at runtime with advice
    serial = None

# --- Modbus / Robotiq register map -------------------------------------------
# Robotiq 2F control block. Verified against the gripper on this rig.
SLAVE_ID = 9
STATUS_ADDR = 0x07D0      # FC04, 3 registers -> 6 bytes of status
COMMAND_ADDR = 0x03E8     # FC16, 3 registers -> action / position / speed+force

# Status byte fields (first byte of the FC04 payload).
#   bit0 gACT   activated
#   bit3 gGTO   go-to requested
#   bit4-5 gSTA 3 = activation complete
#   bit6-7 gOBJ 0 moving, 1/2 stopped on an object, 3 reached target
STA_ACTIVATION_COMPLETE = 3

# gFLT values, from the 2F instruction manual. Printing the hex alone sends you
# to the manual; 0x05 in particular is self-inflicted and worth naming.
FAULT_TEXT = {
    0x00: 'no fault',
    0x05: 'action delayed -- activation must complete before a position command',
    0x07: 'the activation bit was not set before commanding motion',
    0x09: 'communication chip not ready',
    0x0B: 'automatic release in progress',
    0x0D: 'activation fault -- check for interference with the fingers',
    0x0E: 'overcurrent protection triggered',
    0x0F: 'automatic release completed',
}

# Action byte of the command block: rACT bit0, rGTO bit3.
ACTION_ACTIVATE = 0x01
ACTION_GO = 0x09          # rACT | rGTO

# FC04 reply: slave, fc, count, 6 data, crc16 = 11 bytes.
# FC16 reply: slave, fc, addr(2), qty(2), crc16 = 8 bytes.
STATUS_REPLY_LEN = 11
WRITE_REPLY_LEN = 8

POSITION_OPEN = 0         # 0 is fully open, 255 fully closed
POSITION_CLOSED = 255

# --- defaults ----------------------------------------------------------------
DEFAULT_PORT = '/tmp/ttyUR'
DEFAULT_BAUD = 115200
DEFAULT_TRIGGER_TOPIC = '/so101_leader/trigger'

# The 2F-85 accepts commands far slower than the 100 Hz teleop loop, and
# flooding it makes it unresponsive. Only send when the target has moved enough
# or enough time has passed.
COMMAND_DEADBAND = 4          # counts, out of 255
MIN_COMMAND_PERIOD_SEC = 0.1

STATUS_POLL_HZ = 10.0         # also the keep-alive; see module docstring

# Gentle by default. This is a teleop trigger, not a calibrated grasp: a
# squeeze that closes on a finger should not do damage. Raise for real work.
DEFAULT_SPEED = 0x40          # ~25 % of maximum
DEFAULT_FORCE = 0x20          # ~12 %, near the 2F-85's ~20 N minimum

# For the digital twin: the 2F-85's driven knuckle travels 0 (open) to 0.8 rad.
#
# The name must match robotiq_description's 2F-85 macro, where this is the one
# driven joint and five others mimic it. It is NOT 'finger_joint' -- that is the
# newer ros2_robotiq_gripper convention, and publishing it here animates
# nothing while looking perfectly healthy on the topic.
GRIPPER_JOINT_NAME = 'robotiq_85_left_knuckle_joint'
KNUCKLE_CLOSED_RAD = 0.8

# gPO is a raw encoder count whose endpoints are NOT 0 and 255. Measured on this
# gripper by cycling the trigger through its full travel and recording the
# extremes: 3 fully open, 227 fully closed. Dividing by 255 instead drew a fully
# closed gripper at 0.712 rad rather than 0.800 -- visibly still open in RViz.
#
# Re-measure per unit; the endpoints are a property of the individual gripper.
# Command values are unaffected: the trigger still sends 0..255 and the hardware
# saturates, so only the displayed angle depended on this.
GRIPPER_COUNTS_OPEN = 3
GRIPPER_COUNTS_CLOSED = 227


def crc16(data):
    """Modbus RTU CRC, low byte first."""
    crc = 0xFFFF
    for ch in data:
        crc ^= ch
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return bytes([crc & 0xFF, (crc >> 8) & 0xFF])


def _read_request():
    body = bytes([SLAVE_ID, 0x04,
                  STATUS_ADDR >> 8, STATUS_ADDR & 0xFF, 0x00, 0x03])
    return body + crc16(body)


def _write_request(action, position, speed, force):
    body = bytes([SLAVE_ID, 0x10,
                  COMMAND_ADDR >> 8, COMMAND_ADDR & 0xFF, 0x00, 0x03, 0x06,
                  action, 0x00, 0x00, position, speed, force])
    return body + crc16(body)


def _closed_fraction(gpo):
    """gPO count -> 0.0 fully open .. 1.0 fully closed, on the measured range.

    Clamped, because gPO can sit a count or two outside the endpoints recorded
    during calibration and an out-of-range joint angle makes RViz complain
    rather than just look slightly wrong.
    """
    span = GRIPPER_COUNTS_CLOSED - GRIPPER_COUNTS_OPEN
    if span == 0:
        return 0.0
    return max(0.0, min(1.0, (gpo - GRIPPER_COUNTS_OPEN) / span))


def parse_status(buf):
    """First well-formed FC04 payload in buf, or None.

    Scans rather than assuming the reply starts at byte 0: the PTY can hand
    back a partial frame or leftovers from a previous exchange, and indexing
    blindly turns that into silently wrong status.
    """
    i = 0
    while i < len(buf) - 4:
        if buf[i] == SLAVE_ID and buf[i + 1] == 0x04:
            n = buf[i + 2]
            if n >= 6 and i + 3 + n <= len(buf):
                return buf[i + 3:i + 3 + n]
        i += 1
    return None


class RobotiqGripperBridge(Node):

    def __init__(self):
        super().__init__('robotiq_gripper_bridge')

        self.declare_parameter('port', DEFAULT_PORT)
        self.declare_parameter('baudrate', DEFAULT_BAUD)
        self.declare_parameter('trigger_topic', DEFAULT_TRIGGER_TOPIC)
        self.declare_parameter('speed', DEFAULT_SPEED)
        self.declare_parameter('force', DEFAULT_FORCE)
        self.declare_parameter('invert', False)
        self.declare_parameter('activate_on_start', True)
        self.declare_parameter('publish_joint_state', True)

        self.port_name = self.get_parameter('port').value
        self.baud = int(self.get_parameter('baudrate').value)
        self.speed = int(self.get_parameter('speed').value) & 0xFF
        self.force = int(self.get_parameter('force').value) & 0xFF
        self.invert = bool(self.get_parameter('invert').value)
        self.publish_js = bool(self.get_parameter('publish_joint_state').value)

        if serial is None:
            raise StartupError(
                'pyserial is not importable. Install it into the SAME '
                'interpreter that runs rclpy (system python3), e.g.\n'
                '    pip install --user --break-system-packages pyserial')

        self.ser = None
        self._open_port()

        self.target = None          # last commanded position, 0..255
        self.last_sent = None
        self.last_send_time = self.get_clock().now()
        self.position = None        # last reported gPO
        self.link_lost_logged = False

        self.state_pub = self.create_publisher(Float64, '~/position', 10)
        self.js_pub = (self.create_publisher(JointState, '~/joint_states', 10)
                       if self.publish_js else None)

        self.create_subscription(
            Float64, self.get_parameter('trigger_topic').value,
            self._trigger_cb, 10)
        self.create_service(Trigger, '~/activate', self._activate_srv)
        self.create_service(Trigger, '~/open', self._open_srv)

        if bool(self.get_parameter('activate_on_start').value):
            self.ensure_activated()

        self.create_timer(1.0 / STATUS_POLL_HZ, self._poll)
        self.get_logger().info(
            f'Gripper bridge up on {self.port_name} '
            f'(speed=0x{self.speed:02X}, force=0x{self.force:02X}).')

    # ------------------------------------------------------------------ serial

    def _open_port(self, wait_sec=5.0):
        """Open the PTY, retrying briefly while it appears.

        socat creates the symlink at driver startup, but this node and the
        driver race on launch. Retrying costs nothing and removes a failure
        whose message ("no such file") points at the URCap rather than at
        ordering, which sends you looking in the wrong place.
        """
        deadline = time.time() + wait_sec
        exc = None
        while time.time() < deadline:
            try:
                # exclusive=True so a second instance fails loudly here rather
                # than quietly corrupting the bus. Two masters on one
                # half-duplex line consume each other's replies, and the
                # symptom is a gripper that answers intermittently and never
                # finishes activating -- which reads like broken hardware.
                # teleop.launch.py already starts this node, so the usual way
                # to get two is running it by hand as well.
                self.ser = serial.Serial(
                    self.port_name, self.baud, bytesize=8, parity='N',
                    stopbits=1, timeout=0.3, exclusive=True)
                return
            except Exception as err:
                exc = err
                time.sleep(0.25)
        if isinstance(exc, Exception) and 'ould not exclusive' in str(exc):
            raise StartupError(
                f'{self.port_name} is already open by another process.\n\n'
                f'teleop.launch.py starts robotiq_gripper_bridge itself when '
                f'use_gripper:=true, so running it again by hand gives two '
                f'Modbus masters on one bus. They eat each other\'s replies and '
                f'the gripper never finishes activating.\n\n'
                f'Use the one the launch started, or stop the launch first.') from exc

        raise StartupError(
                f'Could not open {self.port_name} after {wait_sec:g}s: {exc}\n\n'
                f'If the file does not exist, the UR driver\'s tool '
                f'communication is not running. It must be launched with:\n'
                f'    use_tool_communication:=true tool_voltage:=24 \\\n'
                f'    tool_baud_rate:=115200 tool_parity:=0 tool_stop_bits:=1 \\\n'
                f'    tool_device_name:=/tmp/ttyUR\n'
                f'and the RS-485 (ToolCommForwarder) URCap must be installed on '
                f'the robot. Note it will NOT coexist with the Robotiq URCap -- '
                f'both claim the tool port.') from exc

    def _txrx(self, request, expect=STATUS_REPLY_LEN):
        """Send a frame and block for `expect` bytes, up to the port timeout.

        Blocking on a length rather than sleeping a fixed interval matters here:
        the round trip is PC -> TCP 54321 -> URCap -> RS-485 -> gripper and back,
        which is far slower and less predictable than a local serial line. A
        fixed 0.1 s sleep read an empty buffer and looked exactly like a gripper
        that was not answering. Reading to length returns as soon as the reply
        lands and still bounds the wait by the timeout.
        """
        if self.ser is None:
            return None
        try:
            self.ser.reset_input_buffer()
            self.ser.write(request)
            self.ser.flush()
            data = self.ser.read(expect)
            # Anything else already queued (the bus echoes more than our reply)
            # is worth having for the parser to scan through.
            extra = self.ser.read(self.ser.in_waiting or 0)
            return data + extra
        except Exception as exc:
            self._note_link_lost(exc)
            return None

    def _note_link_lost(self, exc):
        """Say the one thing that actually fixes it, once."""
        if self.link_lost_logged:
            return
        self.link_lost_logged = True
        try:
            self.ser.close()
        except Exception:
            pass
        self.ser = None
        self.get_logger().error(
            f'Lost the gripper link ({exc}).\n'
            f'socat exits when the URCap TCP session drops, and ur_tool_comm '
            f'does not restart it, so {self.port_name} is gone. Relaunching '
            f'THIS node will not help -- the UR driver has to be relaunched.')

    def read_status(self, attempts=3):
        """Status block, retrying briefly.

        The first exchange after the PTY appears often comes back empty while
        the URCap session settles, so a single miss is not evidence the gripper
        is absent -- which is what the old single-shot read concluded.
        """
        for _ in range(attempts):
            st = parse_status(self._txrx(_read_request()) or b'')
            if st is not None:
                return st
            if self.ser is None:
                return None
            time.sleep(0.1)
        return None

    # ------------------------------------------------------------- activation

    def ensure_activated(self, timeout_sec=15.0):
        """Activation is required before the gripper accepts any position.

        It performs a full open/close calibration stroke, which is a larger
        motion than anything teleop will ask for -- worth knowing before it
        happens rather than after.
        """
        st = self.read_status()
        if st is None:
            self.get_logger().warn('No status from gripper; skipping activation.')
            return False
        if ((st[0] >> 4) & 0x03) == STA_ACTIVATION_COMPLETE:
            self.get_logger().info('Gripper already activated.')
            return True

        # rACT is edge-triggered, not level-triggered. A gripper sitting at
        # gACT=1 with gSTA=0 -- activation started and never finished -- will
        # ignore another rACT=1 forever, because the bit is already high. It
        # has to be driven low first so the next rising edge is a real one.
        # Without this the node reports "activation did not complete" on every
        # start and nothing ever changes, which looks like dead hardware.
        if st[0] & 0x01:
            self.get_logger().info(
                'gACT already set with activation incomplete; clearing rACT '
                'first so the next set is a rising edge.')
            self._txrx(_write_request(0x00, 0, self.speed, self.force),
                       expect=WRITE_REPLY_LEN)
            clear_deadline = time.time() + 5.0
            while time.time() < clear_deadline:
                time.sleep(0.2)
                s = self.read_status()
                if s is not None and not (s[0] & 0x01):
                    break
            else:
                self.get_logger().warn('rACT did not clear within 5 s.')

        self.get_logger().warn(
            'Activating gripper -- it will perform a full open/close '
            'calibration stroke now.')
        self._txrx(_write_request(ACTION_ACTIVATE, 0, self.speed, self.force),
                   expect=WRITE_REPLY_LEN)

        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            time.sleep(0.3)
            st = self.read_status()
            if st and ((st[0] >> 4) & 0x03) == STA_ACTIVATION_COMPLETE:
                self.get_logger().info('Activation complete.')
                return True
        self.get_logger().error(
            f'Activation did not complete within {timeout_sec:g} s.')
        return False

    # ---------------------------------------------------------------- commands

    def _trigger_cb(self, msg):
        t = max(0.0, min(1.0, float(msg.data)))
        if self.invert:
            t = 1.0 - t
        self.target = int(round(
            POSITION_OPEN + t * (POSITION_CLOSED - POSITION_OPEN)))

    def _send_target(self):
        if self.target is None or self.ser is None:
            return
        now = self.get_clock().now()
        elapsed = (now - self.last_send_time).nanoseconds * 1e-9
        moved = self.last_sent is None or abs(self.target - self.last_sent) >= COMMAND_DEADBAND
        if not moved or elapsed < MIN_COMMAND_PERIOD_SEC:
            return
        self._txrx(_write_request(ACTION_GO, self.target, self.speed, self.force),
                   expect=WRITE_REPLY_LEN)
        self.last_sent = self.target
        self.last_send_time = now

    def _activate_srv(self, request, response):
        response.success = self.ensure_activated()
        response.message = 'Activated.' if response.success else 'Activation failed.'
        return response

    def _open_srv(self, request, response):
        self.target = POSITION_OPEN
        self._txrx(_write_request(ACTION_GO, POSITION_OPEN, self.speed, self.force),
                   expect=WRITE_REPLY_LEN)
        response.success = True
        response.message = 'Opening.'
        return response

    # ------------------------------------------------------------------- loop

    def _poll(self):
        """Status read + command send, at STATUS_POLL_HZ.

        The read runs every tick even when the trigger is still: it is what
        keeps the URCap session from going idle and tearing the link down.
        """
        st = self.read_status()
        if st is None:
            return
        self.position = st[4]

        closed_fraction = _closed_fraction(self.position)
        self.state_pub.publish(Float64(data=closed_fraction))
        if self.js_pub is not None:
            js = JointState()
            js.header.stamp = self.get_clock().now().to_msg()
            js.name = [GRIPPER_JOINT_NAME]
            js.position = [closed_fraction * KNUCKLE_CLOSED_RAD]
            self.js_pub.publish(js)

        fault = st[2]
        if fault:
            self.get_logger().warn(
                f'Gripper fault 0x{fault:02X}: '
                f'{FAULT_TEXT.get(fault, "see the 2F manual gFLT table")}',
                throttle_duration_sec=5.0)

        # Hold every position command until gSTA actually reads 3.
        #
        # Without this the node talks over its own activation: the trigger
        # arrives at ~80 Hz, so self.target is set within milliseconds of
        # startup, and this poll then fires a position command every 100 ms
        # while activation still needs about a second of quiet. The gripper
        # refuses each one with fault 0x05 ("action delayed"), activation never
        # finishes, and the fingers never move -- a loop the node inflicts on
        # itself and then reports as a gripper fault.
        activated = ((st[0] >> 4) & 0x03) == STA_ACTIVATION_COMPLETE
        if not activated:
            self.get_logger().warn(
                'Gripper not activated (gSTA=%d); holding commands. Activate '
                'with:  ros2 service call /robotiq_gripper_bridge/activate '
                'std_srvs/srv/Trigger' % ((st[0] >> 4) & 0x03),
                throttle_duration_sec=10.0)
            return

        self._send_target()


class StartupError(RuntimeError):
    """A startup problem whose message is the whole point.

    main() prints these bare and exits. Letting them propagate buries the
    actionable text under three chained tracebacks (pyserial's FileNotFound ->
    SerialException -> ours), which is exactly when a reader stops reading.
    """


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = RobotiqGripperBridge()
        rclpy.spin(node)
    except StartupError as exc:
        print(f'\n{exc}\n', file=sys.stderr)
        if rclpy.ok():
            rclpy.shutdown()
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            # Deliberately does NOT open the gripper on exit: releasing
            # whatever it is holding is the more dangerous default.
            if node.ser is not None:
                try:
                    node.ser.close()
                except Exception:
                    pass
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
