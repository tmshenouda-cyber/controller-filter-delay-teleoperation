#!/usr/bin/env python3
"""Read the SO-101 leader's RAW servo ticks and turn them into calibration.

so101_leader_publisher converts ticks to radians using JOINT_ZERO_OFFSET_TICKS
and DIRECTION_SIGN, both of which ship as placeholders (2048 and +1 for every
joint). Until they are measured, every published angle carries an unknown
constant error: the twin renders poses the arm cannot physically reach, and the
teleop bridge tares against a leader TCP that is not where it thinks it is.

The README says to read the raw values "this node logs at startup". It does not
log them -- it only pings for model and error codes -- so there was no way to
carry out the documented procedure. This tool is that missing step.

Read-only on the bus. It never enables torque and never writes a goal position,
so it is safe to run with the arm in any pose, and it will not disturb a pose
you are holding.

The bus allows one owner at a time. Stop leader_only.launch.py (or any running
so101_leader_publisher) first, or opening the port here fails.


Usage
-----
Live tick readout -- move the arm and watch which direction ticks travel:

    ros2 run so101_ur5e_teleop leader_calibrate

Capture the offsets. Park the arm so you KNOW each joint's true angle, then name
those angles. The classic reference is the URDF zero pose:

    ros2 run so101_ur5e_teleop leader_calibrate --capture zero

A mechanical hard stop is easier to hit repeatably than a pose you eyeball, and
the URDF records where the stops are. Park a joint against its stop and say
which one:

    ros2 run so101_ur5e_teleop leader_calibrate --capture elbow_flex=upper
    ros2 run so101_ur5e_teleop leader_calibrate --capture elbow_flex=1.69

Named references are `upper`, `lower` (from the URDF <limit>) and `zero`. Bare
`--capture zero` is shorthand for every joint at 0.

Each capture prints a JOINT_ZERO_OFFSET_TICKS block to paste into
so101_leader_publisher.py. Joints you did not name are left untouched, so you
can calibrate one joint at a time across several runs.
"""
import argparse
import os
import sys
import time
import xml.etree.ElementTree as ET

# Constants come from the driver rather than being retyped, so a control-table
# or joint-map correction there cannot silently desynchronise from this tool.
try:
    from ..so101_leader_publisher import (
        JOINT_MAP, RAD_PER_TICK, TICKS_CENTER,
        ADDR_PRESENT_POSITION, PROTOCOL_END,
        JOINT_ZERO_OFFSET_TICKS, DIRECTION_SIGN,
        DEFAULT_PORT, DEFAULT_BAUDRATE, _port_error_help,
    )
except ImportError:
    from so101_leader_publisher import (
        JOINT_MAP, RAD_PER_TICK, TICKS_CENTER,
        ADDR_PRESENT_POSITION, PROTOCOL_END,
        JOINT_ZERO_OFFSET_TICKS, DIRECTION_SIGN,
        DEFAULT_PORT, DEFAULT_BAUDRATE, _port_error_help,
    )

from scservo_sdk import PortHandler, PacketHandler, GroupSyncRead, COMM_SUCCESS

DEFAULT_URDF = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    'urdf', 'so101_leader.urdf')


def read_urdf_limits(path):
    """{joint: (lower, upper)} in radians, for resolving `upper` / `lower`."""
    limits = {}
    for j in ET.parse(path).getroot().findall('joint'):
        lim = j.find('limit')
        if lim is not None and lim.get('lower') is not None:
            limits[j.get('name')] = (float(lim.get('lower')), float(lim.get('upper')))
    return limits


def other_owners(port):
    """PIDs (other than ours) holding the serial device open.

    pyserial does not open exclusively, so a running so101_leader_publisher does
    NOT stop this tool from opening the same port -- both then transmit onto one
    half-duplex bus and interleave each other's replies. The reads still appear
    to succeed, which is the dangerous part: you get plausible ticks that are
    silently wrong, and bake them into a calibration constant.
    """
    found = []
    try:
        real = os.path.realpath(port)
        for pid in os.listdir('/proc'):
            if not pid.isdigit() or int(pid) == os.getpid():
                continue
            fd_dir = f'/proc/{pid}/fd'
            try:
                for fd in os.listdir(fd_dir):
                    if os.path.realpath(os.path.join(fd_dir, fd)) == real:
                        found.append(int(pid))
                        break
            except (PermissionError, FileNotFoundError, ProcessLookupError):
                continue
    except Exception:
        pass
    return found


class Bus:
    """Minimal read-only sync-read over the Feetech bus."""

    def __init__(self, port, baud):
        self.port_handler = PortHandler(port)
        self.packet_handler = PacketHandler(PROTOCOL_END)
        try:
            opened = self.port_handler.openPort()
        except Exception as exc:
            raise SystemExit(_port_error_help(port, exc))
        if not opened:
            raise SystemExit(_port_error_help(port, 'openPort() returned False'))
        if not self.port_handler.setBaudRate(baud):
            raise SystemExit(f'Failed to set baudrate {baud}.')

        self.sync_read = GroupSyncRead(
            self.port_handler, self.packet_handler, ADDR_PRESENT_POSITION, 2)
        for sid, _ in JOINT_MAP:
            if not self.sync_read.addParam(sid):
                raise SystemExit(f'GroupSyncRead.addParam failed for ID {sid}')

    def read(self):
        """{joint: ticks}, or None if the bus round-trip failed."""
        if self.sync_read.txRxPacket() != COMM_SUCCESS:
            return None
        out = {}
        for sid, name in JOINT_MAP:
            if self.sync_read.isAvailable(sid, ADDR_PRESENT_POSITION, 2):
                out[name] = self.sync_read.getData(sid, ADDR_PRESENT_POSITION, 2)
        return out or None

    def read_settled(self, samples=10, period=0.02):
        """Median tick per joint, to shrug off single-sample bus noise.

        A calibration constant taken from one noisy read is wrong forever, and
        the error is invisible afterwards -- worth 0.2 s to avoid.
        """
        gathered = {}
        for _ in range(samples):
            got = self.read()
            if got:
                for name, ticks in got.items():
                    gathered.setdefault(name, []).append(ticks)
            time.sleep(period)
        if not gathered:
            raise SystemExit('No successful reads. Is the arm powered?')
        return {n: sorted(v)[len(v) // 2] for n, v in gathered.items()}

    def close(self):
        try:
            self.port_handler.closePort()
        except Exception:
            pass


def offset_for(ticks, angle_rad, sign):
    """Ticks the joint would read at the URDF zero pose.

    Inverts the driver's own conversion,
        rad = sign * (ticks - offset) * RAD_PER_TICK
    so that the angle you report for the current pose comes out exactly.
    """
    return int(round(ticks - angle_rad / (sign * RAD_PER_TICK)))


def parse_capture(specs, limits):
    """--capture arguments -> {joint: target angle in radians}."""
    if specs == ['zero']:
        return {name: 0.0 for _, name in JOINT_MAP}

    known = [name for _, name in JOINT_MAP]
    targets = {}
    for spec in specs:
        if '=' not in spec:
            raise SystemExit(
                f'Bad --capture {spec!r}. Use joint=angle, joint=upper, '
                f'joint=lower, or the bare word "zero".')
        name, value = spec.split('=', 1)
        if name not in known:
            raise SystemExit(f'Unknown joint {name!r}. Known: {", ".join(known)}')
        if value in ('upper', 'lower'):
            if name not in limits:
                raise SystemExit(f'URDF has no <limit> for {name}; give a number.')
            targets[name] = limits[name][1 if value == 'upper' else 0]
        else:
            try:
                targets[name] = float(value)
            except ValueError:
                raise SystemExit(f'Bad angle {value!r} for {name}.')
    return targets


def print_live(bus, limits):
    print('Raw ticks. Move a joint and watch the direction ticks travel:\n'
          '  ticks RISING while the joint moves the way the URDF <axis> calls\n'
          '  positive  ->  DIRECTION_SIGN +1, otherwise -1.\n'
          'Ctrl-C to stop.\n')
    header = f'{"joint":<15}{"ticks":>7}{"rad now":>10}{"deg now":>9}   limits (deg)'
    try:
        while True:
            got = bus.read()
            if not got:
                time.sleep(0.05)
                continue
            print('\033[H\033[J' + header)
            for _, name in JOINT_MAP:
                if name not in got:
                    continue
                ticks = got[name]
                sign = DIRECTION_SIGN.get(name, 1)
                offset = JOINT_ZERO_OFFSET_TICKS.get(name, TICKS_CENTER)
                rad = sign * (ticks - offset) * RAD_PER_TICK
                lo, hi = limits.get(name, (None, None))
                if lo is None:
                    flag = ''
                else:
                    from math import degrees
                    flag = f'[{degrees(lo):+.0f}, {degrees(hi):+.0f}]'
                    if not lo <= rad <= hi:
                        flag += '  OUT OF RANGE'
                from math import degrees
                print(f'{name:<15}{ticks:>7}{rad:>10.3f}{degrees(rad):>9.1f}   {flag}')
            time.sleep(0.1)
    except KeyboardInterrupt:
        print('\nStopped.')


def main(args=None):
    parser = argparse.ArgumentParser(
        description='Read raw SO-101 leader ticks and compute zero offsets.')
    parser.add_argument('--port', default=DEFAULT_PORT)
    parser.add_argument('--baudrate', type=int, default=DEFAULT_BAUDRATE)
    parser.add_argument('--urdf', default=DEFAULT_URDF)
    parser.add_argument(
        '--snapshot', action='store_true',
        help='Print raw ticks for every joint once and exit. Take one at each '
             'mechanical stop, then feed both to --midpoint.')
    parser.add_argument(
        '--midpoint', nargs=3, metavar=('JOINT', 'TICKS_A', 'TICKS_B'),
        help='Offset from two hard-stop readings, for a joint whose URDF limits '
             'are symmetric: the stops straddle zero, so their midpoint IS the '
             'zero pose. Needs no bus access and does not depend on '
             'DIRECTION_SIGN. Also reports measured travel against the URDF.')
    parser.add_argument(
        '--capture', nargs='+', metavar='JOINT=ANGLE',
        help='Record offsets for the named joints, whose true angles you are '
             'asserting. ANGLE may be a number in radians, or "upper"/"lower" '
             'to use the URDF limit. Bare "zero" means every joint at 0.')
    # ROS passes --ros-args through even to plain console scripts.
    opts, _ = parser.parse_known_args(args if args is not None else sys.argv[1:])

    limits = read_urdf_limits(opts.urdf) if os.path.isfile(opts.urdf) else {}
    if not limits:
        print(f'WARNING: no limits read from {opts.urdf}; '
              f'"upper"/"lower" will not resolve.\n', file=sys.stderr)

    # Pure arithmetic on numbers you already recorded -- no bus, so it works
    # with the twin running.
    if opts.midpoint:
        from math import degrees
        name, a_s, b_s = opts.midpoint
        try:
            a, b = int(a_s), int(b_s)
        except ValueError:
            raise SystemExit('TICKS_A and TICKS_B must be integers.')
        if name not in [n for _, n in JOINT_MAP]:
            raise SystemExit(f'Unknown joint {name!r}.')
        lo, hi = limits.get(name, (None, None))
        if lo is None:
            raise SystemExit(f'URDF has no <limit> for {name}.')
        if abs(abs(lo) - abs(hi)) > 1e-6:
            raise SystemExit(
                f'{name} limits are not symmetric ([{lo:+.4f}, {hi:+.4f}]), so '
                f'the stops do not straddle zero. Use --capture instead.')

        offset = (a + b) // 2
        travel_ticks = abs(a - b)
        travel_rad = travel_ticks * RAD_PER_TICK
        urdf_rad = hi - lo
        print(f'{name}: stops at {a} and {b} ticks')
        print(f'  midpoint (URDF zero)  = {offset} ticks   '
              f'[old: {JOINT_ZERO_OFFSET_TICKS.get(name, TICKS_CENTER)}]')
        print(f'  measured travel       = {travel_ticks} ticks '
              f'= {travel_rad:.4f} rad ({degrees(travel_rad):.1f} deg)')
        print(f'  URDF travel           = {urdf_rad / RAD_PER_TICK:.0f} ticks '
              f'= {urdf_rad:.4f} rad ({degrees(urdf_rad):.1f} deg)')
        err = travel_rad - urdf_rad
        if abs(err) > 0.09:   # ~5 deg
            print(f'  MISMATCH of {degrees(err):+.1f} deg. Either a stop was not '
                  f'reached,\n  or the URDF limits do not describe this arm.')
        else:
            print(f'  agreement within {degrees(err):+.1f} deg -- limits look right.')
        print(f"\n    '{name}': {offset},")
        return

    owners = other_owners(opts.port)
    if owners:
        cmds = []
        for pid in owners:
            try:
                with open(f'/proc/{pid}/comm') as fh:
                    cmds.append(f'{fh.read().strip()} (pid {pid})')
            except OSError:
                cmds.append(f'pid {pid}')
        raise SystemExit(
            f'{opts.port} is already open by: {", ".join(cmds)}\n\n'
            'Two readers share one half-duplex bus and corrupt each other\'s\n'
            'replies without any error -- the ticks would look fine and be\n'
            'wrong. Stop leader_only.launch.py (or the running\n'
            'so101_leader_publisher) and try again.')

    bus = Bus(opts.port, opts.baudrate)
    try:
        if opts.snapshot:
            ticks = bus.read_settled()
            print(f'{"joint":<15}{"ticks":>8}')
            for _, name in JOINT_MAP:
                if name in ticks:
                    print(f'{name:<15}{ticks[name]:>8}')
            return

        if not opts.capture:
            print_live(bus, limits)
            return

        targets = parse_capture(opts.capture, limits)
        ticks = bus.read_settled()
        missing = [n for n in targets if n not in ticks]
        if missing:
            raise SystemExit(f'No data for: {", ".join(missing)}')

        from math import degrees
        print('Captured:\n')
        print(f'{"joint":<15}{"ticks":>7}{"asserted rad":>14}{"deg":>8}'
              f'{"old offset":>12}{"new offset":>12}')
        new = dict(JOINT_ZERO_OFFSET_TICKS)
        for _, name in JOINT_MAP:
            if name not in targets:
                continue
            sign = DIRECTION_SIGN.get(name, 1)
            old = JOINT_ZERO_OFFSET_TICKS.get(name, TICKS_CENTER)
            new[name] = offset_for(ticks[name], targets[name], sign)
            print(f'{name:<15}{ticks[name]:>7}{targets[name]:>14.4f}'
                  f'{degrees(targets[name]):>8.1f}{old:>12}{new[name]:>12}')

        print('\nPaste into so101_leader_publisher.py:\n')
        print('JOINT_ZERO_OFFSET_TICKS = {')
        for _, name in JOINT_MAP:
            mark = '' if name in targets else '   # unchanged, not captured'
            # Keys must be quoted -- this is pasted as Python, and a bare
            # shoulder_pan is a NameError at import time.
            key = f"'{name}':"
            print(f'    {key:<18}{new[name]},{mark}')
        print('}')

        untouched = [n for _, n in JOINT_MAP if n not in targets]
        if untouched:
            print(f'\nStill uncalibrated: {", ".join(untouched)}')
        print('\nDIRECTION_SIGN is NOT measured here -- a single pose cannot '
              'reveal it.\nRun without --capture and watch which way ticks '
              'move as you drive each joint.')
    finally:
        bus.close()


if __name__ == '__main__':
    main()
