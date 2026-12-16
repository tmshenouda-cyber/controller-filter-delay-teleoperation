#!/usr/bin/env python3
"""Forward kinematics: SO-101 *leader* joint angles -> tracked TCP pose.

Leader side only -- computes where the SO-101 leader's tracked end point actually
is, in the leader's own base frame. Fully self-contained (does not import from
IK.py). Edit this file to correct anything about where the leader's joints
physically are: link offsets, joint axes, mounting geometry.

Difference from the earlier 2-DOF exo version: that one hardcoded two joints'
worth of constants transcribed by hand from the URDF. The SO-101 leader has five
arm joints plus a trigger, so hand-transcription is both tedious and easy to get
subtly wrong. This module instead parses the leader URDF once at startup and
builds the same Trans(xyz) * Rot(rpy) * Rot(axis, theta) chain a URDF parser
would -- so the URDF stays the single source of truth.

Measured corrections still win: anything in CALIBRATION_OVERRIDES is applied on
top of the URDF values, which is where tape-measure fixes belong (the earlier rig
needed exactly this when CAD drifted from the as-built hardware).

Unlike the 2-DOF version, this returns a full 4x4 pose, not just a position. A
5-DOF arm cannot *reach* every pose, but its FK still yields a complete SE(3)
transform, so there is no missing-DOF problem to work around downstream.
"""
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

# --- Leader chain definition -------------------------------------------------
# Joint names for the SO-101 leader, base outward. These are the lerobot
# convention; if your URDF names them differently, override with the
# `joint_names` argument to SO101LeaderFK or edit here.
SO101_ARM_JOINTS = [
    'shoulder_pan',
    'shoulder_lift',
    'elbow_flex',
    'wrist_flex',
    'wrist_roll',
]
# The trigger. Not part of the arm chain -- it drives the gripper, not the pose.
SO101_TRIGGER_JOINT = 'gripper'

# Link the pose is reported for. None means "follow any fixed joints off the end
# of the arm chain", which on this URDF lands on gripper_frame_link -- the frame
# the handle assembly defines as the tracked point. Set explicitly to override.
SO101_TIP_LINK = None

# Base link the pose is expressed in. Reporting only: the chain itself is built
# from the joint list, so this does not affect the maths.
SO101_BASE_LINK = 'base_link'

# Applied on top of URDF values. Keyed by joint name; each entry may set
# any of 'xyz', 'rpy', 'axis'. Use for measured corrections to as-built hardware.
#   CALIBRATION_OVERRIDES = {'shoulder_lift': {'xyz': (0.0, -0.0321, 0.0)}}
CALIBRATION_OVERRIDES = {}

# Default URDF search locations, tried in order. The launch file passes an
# explicit path, so this is only a convenience for running the module directly.
_PKG_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_URDF_CANDIDATES = [
    os.path.join(_PKG_DIR, 'urdf', 'so101_leader.urdf'),
    os.path.join(_PKG_DIR, 'urdf', 'so101_new_calib.urdf'),
]


def _rpy_to_matrix(rpy):
    """URDF rpy convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
        [-sp,   cp*sr,            cp*cr           ],
    ])


def _axis_angle_matrix(axis, theta):
    """Rodrigues' formula: rotation by theta about an arbitrary unit axis."""
    axis = np.asarray(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n == 0.0:
        return np.eye(3)
    x, y, z = axis / n
    c, s = math.cos(theta), math.sin(theta)
    C = 1 - c
    return np.array([
        [x*x*C + c,   x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s, y*y*C + c,   y*z*C - x*s],
        [z*x*C - y*s, z*y*C + x*s, z*z*C + c  ],
    ])


def _joint_transform(xyz, rpy, axis, theta):
    """Parent link frame -> child link frame, URDF convention: fixed origin
    (xyz, rpy) first, then rotation by theta about the joint's own axis."""
    T = np.eye(4)
    T[:3, :3] = _rpy_to_matrix(rpy)
    T[:3, 3] = xyz
    R = np.eye(4)
    R[:3, :3] = _axis_angle_matrix(axis, theta)
    return T @ R


def _parse_floats(text, default):
    if text is None:
        return default
    return tuple(float(v) for v in text.split())


class SO101LeaderFK:
    """Forward kinematics for the SO-101 leader arm, built from its URDF.

    Parses the URDF once at construction; `fk()` is then pure arithmetic and
    cheap enough to call at the streaming rate.
    """

    def __init__(self, urdf_path=None, joint_names=None,
                 base_link=SO101_BASE_LINK, tip_link=SO101_TIP_LINK,
                 overrides=None):
        self.urdf_path = self._resolve_urdf(urdf_path)
        self.joint_names = list(joint_names or SO101_ARM_JOINTS)
        self.overrides = dict(overrides if overrides is not None else CALIBRATION_OVERRIDES)

        joints = self._read_urdf_joints(self.urdf_path)
        missing = [j for j in self.joint_names if j not in joints]
        if missing:
            raise ValueError(
                f'URDF {self.urdf_path} has no joint(s) {missing}. '
                f'Available: {sorted(joints)}'
            )

        # Ordered chain data, one entry per actuated joint.
        self.chain = []
        for name in self.joint_names:
            j = dict(joints[name])
            ov = self.overrides.get(name, {})
            j['xyz'] = tuple(ov.get('xyz', j['xyz']))
            j['rpy'] = tuple(ov.get('rpy', j['rpy']))
            j['axis'] = tuple(ov.get('axis', j['axis']))
            self.chain.append(j)

        # Fixed transform from the last actuated joint's child link out to the
        # tip. Walks any fixed joints hanging off the end of the chain.
        self.T_tip = self._fixed_tail(joints, self.chain[-1]['child'], tip_link)
        self.base_link = base_link
        self.tip_link = tip_link or self._tail_link

    @staticmethod
    def _resolve_urdf(urdf_path):
        if urdf_path:
            if not os.path.isfile(urdf_path):
                raise FileNotFoundError(f'Leader URDF not found: {urdf_path}')
            return urdf_path
        for cand in DEFAULT_URDF_CANDIDATES:
            if os.path.isfile(cand):
                return cand
        raise FileNotFoundError(
            'No SO-101 leader URDF found. Place it at '
            f'{DEFAULT_URDF_CANDIDATES[0]} or pass urdf_path explicitly.'
        )

    @staticmethod
    def _read_urdf_joints(path):
        root = ET.parse(path).getroot()
        joints = {}
        for j in root.findall('joint'):
            name = j.get('name')
            origin = j.find('origin')
            axis = j.find('axis')
            limit = j.find('limit')
            joints[name] = {
                'name': name,
                'type': j.get('type'),
                'parent': j.find('parent').get('link') if j.find('parent') is not None else None,
                'child': j.find('child').get('link') if j.find('child') is not None else None,
                'xyz': _parse_floats(origin.get('xyz') if origin is not None else None, (0.0, 0.0, 0.0)),
                'rpy': _parse_floats(origin.get('rpy') if origin is not None else None, (0.0, 0.0, 0.0)),
                'axis': _parse_floats(axis.get('xyz') if axis is not None else None, (1.0, 0.0, 0.0)),
                'lower': float(limit.get('lower')) if limit is not None and limit.get('lower') else None,
                'upper': float(limit.get('upper')) if limit is not None and limit.get('upper') else None,
            }
        return joints

    def _fixed_tail(self, joints, from_link, tip_link):
        """Accumulate fixed joints from `from_link` outward, stopping at
        `tip_link` if given, otherwise at the end of the fixed run."""
        T = np.eye(4)
        current = from_link
        by_parent = {}
        for j in joints.values():
            by_parent.setdefault(j['parent'], []).append(j)
        while True:
            if tip_link is not None and current == tip_link:
                break
            nxt = [j for j in by_parent.get(current, []) if j['type'] == 'fixed']
            if not nxt:
                break
            j = nxt[0]
            Tj = np.eye(4)
            Tj[:3, :3] = _rpy_to_matrix(j['rpy'])
            Tj[:3, 3] = j['xyz']
            T = T @ Tj
            current = j['child']
        self._tail_link = current
        return T

    def joint_limits(self):
        """[(lower, upper), ...] in chain order; entries may be None."""
        return [(j['lower'], j['upper']) for j in self.chain]

    def fk(self, thetas):
        """Full 4x4 TCP pose in the leader base frame.

        thetas: iterable of joint angles [rad], in SO101_ARM_JOINTS order.
        """
        if len(thetas) != len(self.chain):
            raise ValueError(f'Expected {len(self.chain)} angles, got {len(thetas)}')
        T = np.eye(4)
        for theta, j in zip(thetas, self.chain):
            T = T @ _joint_transform(j['xyz'], j['rpy'], j['axis'], theta)
        return T @ self.T_tip

    def fk_position(self, thetas):
        """Convenience: just the 3D TCP position."""
        return self.fk(thetas)[:3, 3]

    def describe(self):
        """Human-readable dump of the parsed chain -- use this to sanity-check
        that the URDF was read the way you expect."""
        lines = [f'SO-101 leader FK from {self.urdf_path}',
                 f'  base: {self.base_link}   tip: {self.tip_link}']
        for j in self.chain:
            ov = ' (overridden)' if j['name'] in self.overrides else ''
            lines.append(
                f"  {j['name']:<16} xyz={tuple(round(v, 6) for v in j['xyz'])} "
                f"rpy={tuple(round(v, 6) for v in j['rpy'])} "
                f"axis={tuple(round(v, 4) for v in j['axis'])}{ov}"
            )
        tip_xyz = tuple(round(v, 6) for v in self.T_tip[:3, 3])
        lines.append(f'  fixed tail translation: {tip_xyz}')
        return '\n'.join(lines)


if __name__ == '__main__':
    import sys
    fk = SO101LeaderFK(sys.argv[1] if len(sys.argv) > 1 else None)
    print(fk.describe())
    zero = [0.0] * len(fk.chain)
    print('\nTCP at zero pose:')
    print(np.array2string(fk.fk(zero), precision=5, suppress_small=True))
