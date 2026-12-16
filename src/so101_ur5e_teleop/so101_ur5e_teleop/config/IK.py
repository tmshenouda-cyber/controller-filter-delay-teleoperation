#!/usr/bin/env python3
"""Inverse kinematics side: UR5e model + every tuning constant for the
retargeting/control loop.

Everything UR5e-related lives here -- the DH table, the forward kinematics used
to get the UR5e's own current TCP for the error term, and the pose-error-to-twist
conversion -- plus all tuning. Fully self-contained (does not import from FK.py).
Edit this file to correct anything about how the UR5e is controlled: gains,
filter tuning, velocity limits, workspace scaling, frame alignment.

Two deliberate differences from the earlier UR5 version of this file:

1. The DH table is UR5e, not UR5. Five of the six link parameters differ between
   the two -- d1 alone is off by 73 mm (0.089159 -> 0.1625). Values below are
   cross-checked against ur_description/config/ur5e/default_kinematics.yaml.
   For real hardware you should prefer the robot's *calibrated* kinematics; see
   USE_CALIBRATED_KINEMATICS below.

2. The damped-least-squares solve lives here, not in MoveIt Servo. Servo was
   tried and abandoned: on this install it cost a stale parameter schema, an
   empty robot_description, a planning-scene monitor that never initialised, an
   undocumented switch_command_type handshake, and finally a follower that
   crawled and drifted. This is the architecture that already worked on the
   Dynamixel/UR5 rig, extended with the two protections Servo was providing and
   the original bridge lacked: joint POSITION limit avoidance, and a
   condition-number check so a near-singular configuration scales motion down
   instead of demanding enormous joint rates.
"""
import math

import numpy as np

UR5E_JOINTS = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]

# UR5e DH parameters: [a (m), d (m), alpha (rad)] for joints 1-6.
# Source: ur_description/config/ur5e/default_kinematics.yaml (nominal).
#   shoulder z=0.1625 -> d1        forearm  x=-0.425  -> a2
#   wrist_1  x=-0.3922 -> a3       wrist_1  z=0.1333  -> d4
#   wrist_2  y=-0.0997 -> d5       wrist_3  y=0.0996  -> d6
UR5E_DH_TABLE = [
    [0,       0.1625,  math.pi/2],   # shoulder_pan
    [-0.425,  0,       0        ],   # shoulder_lift
    [-0.3922, 0,       0        ],   # elbow
    [0,       0.1333,  math.pi/2],   # wrist_1
    [0,       0.0997, -math.pi/2],   # wrist_2
    [0,       0.0996,  0        ],   # wrist_3
]

# Every physical UR5e ships with per-unit calibration that deviates from nominal
# by up to a few mm. If you have run `ur_calibration` and have the resulting
# YAML, point the launch file at it and the node will override the table above.
# Leaving this False uses nominal values, which is fine for getting moving but
# will bias the TCP error term slightly.
USE_CALIBRATED_KINEMATICS = False
CALIBRATED_KINEMATICS_PATH = ''   # e.g. '~/ur5e_calib.yaml'


# The DH chain above ends at the DH flange frame, which is NOT tool0. The two
# differ by a fixed rotation of pi about X. Verified numerically against
# ur_description's own URDF over 300 random configurations: applying this offset
# brings both position and orientation into agreement to ~2e-10 m / 6e-10 rad,
# whereas omitting it leaves position exact but orientation wrong by pi.
#
# This matters because the whole pipeline works in tool0/base_link, so the
# orientation error term must be computed in the same convention. Position-only
# control would not have noticed -- which is likely why the earlier UR5 bridge
# never hit it.
TOOL_FRAME_OFFSET = np.array([
    [1.0,  0.0,  0.0, 0.0],
    [0.0, -1.0,  0.0, 0.0],
    [0.0,  0.0, -1.0, 0.0],
    [0.0,  0.0,  0.0, 1.0],
])


def _dh(theta, d, a, alpha):
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array([
        [ct, -st*ca,  st*sa, a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [0,   sa,     ca,    d   ],
        [0,   0,      0,     1   ],
    ])


def ur5e_fk(q, dh_table=None, apply_tool_offset=True):
    """4x4 tool0 transform in the UR5e base_link frame. q = [q1..q6] in radians.

    With apply_tool_offset=True (the default) this matches ur_description's
    base_link -> tool0 exactly. Pass False to get the raw DH flange frame.
    """
    T = np.eye(4)
    for qi, (a, d, alpha) in zip(q, dh_table or UR5E_DH_TABLE):
        T = T @ _dh(qi, d, a, alpha)
    return T @ TOOL_FRAME_OFFSET if apply_tool_offset else T


def load_calibrated_dh(path):
    """Build a DH table from a ur_calibration YAML.

    The calibration file stores per-link origin offsets in the same layout as
    ur_description's default_kinematics.yaml, so the same mapping applies.
    Returns None if the file cannot be read, so the caller can fall back.
    """
    try:
        import yaml
        with open(path) as fh:
            k = yaml.safe_load(fh)['kinematics']
        return [
            [0,                     k['shoulder']['z'], math.pi/2],
            [k['forearm']['x'],     0,                  0        ],
            [k['wrist_1']['x'],     0,                  0        ],
            [0,                     k['wrist_1']['z'],  math.pi/2],
            [0,                     k['wrist_2']['y'], -math.pi/2],
            [0,                     k['wrist_3']['y'],  0        ],
        ]
    except Exception:
        return None


# --- pose error -> twist -----------------------------------------------------

def rotation_error(R_actual, R_target):
    """Orientation error as a rotation vector (axis * angle) in the base frame.

    R_err = R_target @ R_actual^T, converted to axis-angle. This is the standard
    small-rotation error used to drive an angular velocity term; it is exact for
    any angle up to pi, which is well beyond anything a teleop loop should see.
    """
    R_err = R_target @ R_actual.T
    # Robust axis-angle extraction; guards the numerically nasty angle ~ 0 and
    # angle ~ pi cases rather than dividing by a vanishing sin(angle).
    cos_angle = (np.trace(R_err) - 1.0) / 2.0
    cos_angle = max(-1.0, min(1.0, cos_angle))
    angle = math.acos(cos_angle)
    if angle < 1e-9:
        return np.zeros(3)
    if angle > math.pi - 1e-6:
        # Near pi: axis from the symmetric part, sign is ambiguous but the
        # magnitude dominates and the loop converges either way.
        w, V = np.linalg.eigh(R_err)
        axis = V[:, np.argmax(w)]
        return axis * angle
    axis = np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ]) / (2.0 * math.sin(angle))
    return axis * angle



def ur5e_jacobian(q, dh_table=None, position_only=False):
    """Geometric Jacobian in the UR5e base frame.

    6x6 by default (linear rows then angular rows). With position_only=True
    returns the 3x6 linear block, which leaves three redundant DOF and is far
    better conditioned -- that is what the earlier UR5 rig used.

    Computed from the same DH chain as ur5e_fk, so the two cannot disagree.
    The tool offset is a fixed rotation and does not move the TCP origin, so it
    does not enter the linear rows; it also does not change angular velocity.
    """
    table = dh_table or UR5E_DH_TABLE
    T = np.eye(4)
    z = [np.array([0.0, 0.0, 1.0])]
    p = [np.zeros(3)]
    for qi, (a, d, alpha) in zip(q, table):
        T = T @ _dh(qi, d, a, alpha)
        z.append(T[:3, 2].copy())
        p.append(T[:3, 3].copy())
    p_tcp = p[-1]

    J = np.zeros((6, 6))
    for i in range(6):
        J[:3, i] = np.cross(z[i], p_tcp - p[i])
        J[3:, i] = z[i]
    return J[:3, :] if position_only else J


def damped_pinv(J, damping):
    """J^T (J J^T + lambda^2 I)^-1 -- damped least squares pseudo-inverse."""
    m = J.shape[0]
    return J.T @ np.linalg.inv(J @ J.T + (damping ** 2) * np.eye(m))


# UR5e joint position limits [rad], from
# ur_description/config/ur5e/joint_limits.yaml. Note elbow_joint is
# deliberately restricted to +/-pi there (half its mechanical range) because the
# arm cannot rotate through itself; keeping that restriction here means the
# limit avoidance agrees with what MoveIt and the driver expect.
UR5E_JOINT_LIMITS = [
    (-2.0 * math.pi, 2.0 * math.pi),   # shoulder_pan
    (-2.0 * math.pi, 2.0 * math.pi),   # shoulder_lift
    (-math.pi,       math.pi),         # elbow  (restricted)
    (-2.0 * math.pi, 2.0 * math.pi),   # wrist_1
    (-2.0 * math.pi, 2.0 * math.pi),   # wrist_2
    (-2.0 * math.pi, 2.0 * math.pi),   # wrist_3
]

# --- damped least squares / safety tuning ------------------------------------

# Regularisation in J^T (J J^T + lambda^2 I)^-1. Prevents singularity
# amplification. Raise if motion is jerky near the edge of the workspace.
DLS_DAMPING = 0.05

# Biases redundant DOF back toward the tare configuration without disturbing the
# TCP, so the arm does not slowly wander into awkward poses. 0 disables it.
# Only has an effect when the Jacobian has a null space, i.e. position-only mode.
NULL_SPACE_GAIN = 0.5

# Hard clamp on any commanded joint velocity.
MAX_JOINT_VEL_RAD_S = 0.5

# Slew-rate limit on commanded joint velocity, i.e. a bound on commanded
# acceleration. The velocity clamp above bounds speed but not the step to get
# there: a command can go 0 -> MAX_JOINT_VEL_RAD_S inside one 10 ms tick, and
# what absorbs that discontinuity is the arm's own dynamics. Anything that
# suddenly changes the solve -- a singularity guard releasing, a joint-limit
# scale snapping back, a leader sample arriving after a gap -- shows up as
# exactly that step.
#
# 2.0 rad/s^2 reaches the full velocity clamp in 0.25 s, which is quick enough
# to feel responsive in teleop and slow enough that no single tick can ask the
# arm for a jolt. Lower it if the arm feels harsh; raise it only with a reason.
#
# Deliberately NOT applied to stopping: publish_zero_velocity() bypasses this
# and commands zero immediately, because a safety stop that ramps is not a
# safety stop.
MAX_JOINT_ACCEL_RAD_S2 = 2.0

# --- protections MoveIt Servo used to provide --------------------------------
# The original UR5 bridge had neither of these. They matter more here because a
# 6x6 Jacobian has no redundancy to absorb a bad configuration.

# Start scaling motion down when the Jacobian condition number exceeds this,
# and refuse to move above the halt value. For reference: the UR5e fully
# extended (elbow = 0) is ~3e16; a normal working pose is under 20.
SINGULARITY_WARN_COND = 40.0
SINGULARITY_HALT_COND = 200.0

# Joint position limit avoidance. Within this margin of a limit, velocity that
# would push the joint further into it is scaled to zero. Motion away from the
# limit is never restricted.
JOINT_LIMIT_MARGIN_RAD = 0.20


def joint_limit_scaling(q, q_dot, limits=None, margin=JOINT_LIMIT_MARGIN_RAD):
    """Scale per-joint velocity to zero as a joint approaches its limit.

    Returns a modified copy of q_dot. Only motion *toward* a nearby limit is
    attenuated, so the arm can always drive itself back out of trouble.
    """
    limits = limits or UR5E_JOINT_LIMITS
    out = np.array(q_dot, dtype=float)
    for i, (lo, hi) in enumerate(limits):
        if out[i] > 0.0 and hi is not None:
            room = hi - q[i]
            if room < margin:
                out[i] *= max(0.0, room / margin)
        elif out[i] < 0.0 and lo is not None:
            room = q[i] - lo
            if room < margin:
                out[i] *= max(0.0, room / margin)
    return out


def singularity_scaling(J):
    """(scale, condition_number) for the current configuration.

    scale is 1.0 when well conditioned, ramps linearly to 0.0 between
    SINGULARITY_WARN_COND and SINGULARITY_HALT_COND, and is 0.0 beyond.
    """
    cond = float(np.linalg.cond(J))
    if not np.isfinite(cond) or cond >= SINGULARITY_HALT_COND:
        return 0.0, cond
    if cond <= SINGULARITY_WARN_COND:
        return 1.0, cond
    span = SINGULARITY_HALT_COND - SINGULARITY_WARN_COND
    return max(0.0, 1.0 - (cond - SINGULARITY_WARN_COND) / span), cond


# --- retargeting / control tuning -------------------------------------------

# Control orientation as well as position.
#
# Defaults to False, matching the earlier UR5 rig. With a 3x6 Jacobian the arm
# keeps three redundant DOF, which makes it dramatically better conditioned and
# lets the null-space term hold a sane posture -- important now that there is no
# Servo underneath catching bad configurations. The SO-101 wrist joints still
# move the leader TCP and therefore still affect the commanded position.
#
# Set True (or pass enable_orientation:=true) for full 6-DOF pose tracking once
# position tracking is behaving. Expect to lower MAX_JOINT_VEL_RAD_S when you do.
ENABLE_ORIENTATION = False

# The SO-101 leader has roughly 0.3 m reach; the UR5e has about 0.85 m. Feeding
# leader deltas through 1:1 confines you to a small shell. This scales leader
# TCP *displacement from tare* before it becomes a UR5e target. Start near 1.0
# while validating directions, then raise it. Above ~2.5 small hand tremors get
# amplified into visible arm motion.
WORKSPACE_SCALE = 2.0

# Orientation is NOT scaled -- a 30 degree wrist twist should be 30 degrees on
# the UR5e regardless of the position scale. Set below 1.0 only if you want
# damped, less twitchy wrist response.
ORIENTATION_SCALE = 1.0

# Flip if motion comes out mirrored along an axis.
LEADER_DIRECTION_SIGN = -1.0           # applies to x and y
LEADER_VERTICAL_DIRECTION_SIGN = 1.0  # applies to z

# Rotation (radians) about the shared vertical axis to align the leader's frame
# with the UR5e base frame. Tune until UR5e TCP motion matches your hand motion.
# Start at 0.0, then try pi/2 increments if an axis is wrong.
# 2026-08-31, measured. A 31.7 cm forward push of the leader (straightness 0.93)
# headed +7.6 deg off the leader's own +x axis, so pointing it at the UR5e's -x
# -- the direction this robot faces -- wants 172.4 deg. Rounded to pi: the 7.6
# deg residual is inside the error of a hand push, and there is no achievable
# experiment on this leader that could resolve it.
#
# The cross-check that would normally settle it is not available here. The
# leader's geometry only permits "pan, then extend", so extension is the only
# motion tracing a straight TCP path; lateral travel is about 6 cm and arcs.
# A lateral measurement is therefore noise-dominated and was discarded rather
# than averaged in -- averaging a good measurement with a bad one produces a
# plausible wrong answer.
#
# This constrains the OPERATOR, not the retargeting: the bridge works from the
# leader's TCP displacement in its own base frame, so a delta produced by
# panning is as valid as one produced by extending.
# Set to 0 to match the 2026-08-31 measurement above: that push test wanted
# ~pi, and LEADER_DIRECTION_SIGN = -1 on x and y already supplies exactly a
# pi rotation about z, so 0 here reproduces the measured alignment. Verify
# by hand before recording -- push the leader forward and check the follower
# TCP goes the way you expect. If it tracks sideways, this is the constant.
FRAME_ROTATION_RAD = 0.0

STREAM_RATE_HZ = 100.0   # Control-loop rate. Also the dt the spring-damper
                         # filter integrates with, so changing it retunes the
                         # filter; re-check FILTER_NATURAL_FREQ_HZ if you do.

# Spring-damper filter on the leader signal. filtered velocity doubles as a
# clean feedforward term, so the leader signal is never differentiated directly.
FILTER_NATURAL_FREQ_HZ = 2.0
FILTER_DAMPING_RATIO = 1.0

# twist = feedforward + gain * pose_error. The correction term anchors the TCP
# to the leader target and prevents drift. Too high - jittery; too low - lags.
TCP_CORRECTION_GAIN = 3.0          # 1/s, linear
ORIENTATION_CORRECTION_GAIN = 2.0  # 1/s, angular

# Hard clamps on the commanded twist. Servo also enforces its own limits, but
# clamping here keeps the commands sane and makes the bridge safe on its own.
MAX_LINEAR_VEL_M_S = 0.25
MAX_ANGULAR_VEL_RAD_S = 1.0

# Deadband: ignore leader motion below this, so a resting hand does not creep
# the arm. Applied to the displacement from tare, before scaling.
POSITION_DEADBAND_M = 0.002
ORIENTATION_DEADBAND_RAD = 0.01

# Stop the arm if the leader signal goes stale (comms drop / leader node dies).
LEADER_WATCHDOG_TIMEOUT_SEC = 0.2

# Refuse to start streaming if the leader is further than this from its tare
# pose -- guards against a tare captured while the arm was being moved.
MAX_TARE_SETTLE_M = 0.01

# --- frames ------------------------------------------------------------------
BASE_FRAME = 'base_link'
EE_FRAME = 'tool0'

# --- topics ------------------------------------------------------------------
LEADER_JOINT_STATES_TOPIC = '/so101_leader/joint_states'
# Joint velocity commands go straight to the UR driver's velocity controller.
VELOCITY_COMMAND_TOPIC = '/forward_velocity_controller/commands'
UR5E_JOINT_STATES_TOPIC = '/joint_states'
GRIPPER_COMMAND_TOPIC = '/robotiq_2f_85/command'
