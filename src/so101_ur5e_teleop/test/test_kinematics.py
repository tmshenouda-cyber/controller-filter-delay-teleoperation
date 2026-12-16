#!/usr/bin/env python3
"""Kinematics tests for the SO-101 -> UR5e teleop package.

The UR5e tests are the load-bearing ones: they check the DH table in config/IK.py
against ur_description's own URDF, parsed independently by config/FK.py's chain
walker. If ur_description is not installed the UR5e tests skip rather than fail.

The SO-101 tests use a synthetic 5-DOF URDF rather than the real leader file,
so they exercise the parser, the override mechanism, and the chain maths without
depending on an asset that ships separately.
"""
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'so101_ur5e_teleop'))

from config.FK import SO101LeaderFK, _rpy_to_matrix, _axis_angle_matrix  # noqa: E402
from config.IK import (  # noqa: E402
    UR5E_JOINTS, UR5E_DH_TABLE, ur5e_fk, rotation_error, TOOL_FRAME_OFFSET,
)

SYNTHETIC_LEADER_URDF = """<?xml version="1.0"?>
<robot name="so101_leader_synthetic">
  <link name="base"/>
  <link name="shoulder"/>
  <link name="upper_arm"/>
  <link name="lower_arm"/>
  <link name="wrist"/>
  <link name="hand"/>
  <link name="tcp"/>
  <joint name="shoulder_pan" type="revolute">
    <parent link="base"/><child link="shoulder"/>
    <origin xyz="0 0 0.0542" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.92" upper="1.92" effort="10" velocity="3"/>
  </joint>
  <joint name="shoulder_lift" type="revolute">
    <parent link="shoulder"/><child link="upper_arm"/>
    <origin xyz="0 -0.0304 0.0" rpy="1.5708 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.75" upper="1.75" effort="10" velocity="3"/>
  </joint>
  <joint name="elbow_flex" type="revolute">
    <parent link="upper_arm"/><child link="lower_arm"/>
    <origin xyz="0.1127 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.69" upper="1.69" effort="10" velocity="3"/>
  </joint>
  <joint name="wrist_flex" type="revolute">
    <parent link="lower_arm"/><child link="wrist"/>
    <origin xyz="0.1347 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.66" upper="1.66" effort="10" velocity="3"/>
  </joint>
  <joint name="wrist_roll" type="revolute">
    <parent link="wrist"/><child link="hand"/>
    <origin xyz="0.0524 0 0" rpy="0 -1.5708 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-2.79" upper="2.79" effort="10" velocity="3"/>
  </joint>
  <joint name="tcp_fixed" type="fixed">
    <parent link="hand"/><child link="tcp"/>
    <origin xyz="0 0 0.0316" rpy="0 0 0"/>
  </joint>
</robot>
"""


@pytest.fixture(scope='module')
def leader_urdf():
    fd, path = tempfile.mkstemp(suffix='.urdf')
    with os.fdopen(fd, 'w') as fh:
        fh.write(SYNTHETIC_LEADER_URDF)
    yield path
    os.unlink(path)


@pytest.fixture(scope='module')
def ur5e_urdf():
    """Generate the UR5e URDF from ur_description via xacro."""
    xacro = '/opt/ros/jazzy/share/ur_description/urdf/ur.urdf.xacro'
    if not os.path.isfile(xacro):
        pytest.skip('ur_description not installed')
    fd, path = tempfile.mkstemp(suffix='.urdf')
    os.close(fd)
    try:
        out = subprocess.run(
            ['xacro', xacro, 'ur_type:=ur5e', 'name:=ur5e'],
            capture_output=True, text=True, timeout=120)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        os.unlink(path)
        pytest.skip('xacro unavailable')
    if out.returncode != 0:
        os.unlink(path)
        pytest.skip(f'xacro failed: {out.stderr[:200]}')
    with open(path, 'w') as fh:
        fh.write(out.stdout)
    yield path
    os.unlink(path)


# --------------------------------------------------------------- helper maths

def test_rpy_matrix_is_orthonormal():
    R = _rpy_to_matrix((0.3, -0.7, 1.1))
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0)


def test_axis_angle_matches_known_rotation():
    R = _axis_angle_matrix((0, 0, 1), math.pi / 2)
    assert np.allclose(R @ np.array([1.0, 0, 0]), [0, 1, 0], atol=1e-12)


def test_axis_angle_handles_zero_axis():
    assert np.allclose(_axis_angle_matrix((0, 0, 0), 1.0), np.eye(3))


def test_rotation_error_zero_for_identical():
    R = _rpy_to_matrix((0.2, 0.4, -0.6))
    assert np.allclose(rotation_error(R, R), np.zeros(3), atol=1e-12)


def test_rotation_error_recovers_known_angle():
    R1 = np.eye(3)
    R2 = _axis_angle_matrix((0, 0, 1), 0.7)
    err = rotation_error(R1, R2)
    assert np.isclose(np.linalg.norm(err), 0.7, atol=1e-9)
    assert np.allclose(err / np.linalg.norm(err), [0, 0, 1], atol=1e-9)


def test_rotation_error_near_pi_is_finite():
    """The angle ~ pi branch must not divide by a vanishing sin()."""
    R2 = _axis_angle_matrix((0, 1, 0), math.pi - 1e-9)
    err = rotation_error(np.eye(3), R2)
    assert np.all(np.isfinite(err))
    assert np.isclose(np.linalg.norm(err), math.pi, atol=1e-6)


def test_rotation_error_drives_toward_target():
    """Applying the error as a rotation should reduce the remaining error."""
    R_actual = _axis_angle_matrix((0.3, 0.5, 0.8), 0.4)
    R_target = _axis_angle_matrix((0.1, -0.7, 0.2), 0.9)
    err0 = np.linalg.norm(rotation_error(R_actual, R_target))
    step = rotation_error(R_actual, R_target) * 0.5
    angle = np.linalg.norm(step)
    R_step = _axis_angle_matrix(step / angle, angle)
    err1 = np.linalg.norm(rotation_error(R_step @ R_actual, R_target))
    assert err1 < err0


# ------------------------------------------------------------------ SO-101 FK

def test_leader_fk_parses_chain(leader_urdf):
    fk = SO101LeaderFK(leader_urdf)
    assert len(fk.chain) == 5
    assert [j['name'] for j in fk.chain] == [
        'shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']


def test_leader_fk_follows_fixed_tail(leader_urdf):
    """The fixed tcp joint past wrist_roll must be included in the pose."""
    fk = SO101LeaderFK(leader_urdf)
    assert np.isclose(np.linalg.norm(fk.T_tip[:3, 3]), 0.0316)
    assert fk.tip_link == 'tcp'


def test_leader_fk_returns_valid_pose(leader_urdf):
    fk = SO101LeaderFK(leader_urdf)
    T = fk.fk([0.0] * 5)
    assert T.shape == (4, 4)
    assert np.allclose(T[3], [0, 0, 0, 1])
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-12)


def test_leader_fk_pan_rotates_about_base_z(leader_urdf):
    """Rotating only shoulder_pan must keep the TCP at constant height and
    constant distance from the base Z axis."""
    fk = SO101LeaderFK(leader_urdf)
    poses = [fk.fk([a, 0.3, 0.2, 0.1, 0.0]) for a in (-0.5, 0.0, 0.5)]
    heights = [T[2, 3] for T in poses]
    radii = [math.hypot(T[0, 3], T[1, 3]) for T in poses]
    assert np.allclose(heights, heights[0], atol=1e-12)
    assert np.allclose(radii, radii[0], atol=1e-12)


def test_leader_fk_is_deterministic(leader_urdf):
    fk = SO101LeaderFK(leader_urdf)
    q = [0.1, -0.2, 0.3, -0.4, 0.5]
    assert np.allclose(fk.fk(q), fk.fk(q))


def test_leader_fk_rejects_wrong_angle_count(leader_urdf):
    fk = SO101LeaderFK(leader_urdf)
    with pytest.raises(ValueError):
        fk.fk([0.0, 0.0])


def test_leader_fk_reports_missing_joint(leader_urdf):
    with pytest.raises(ValueError, match='no joint'):
        SO101LeaderFK(leader_urdf, joint_names=['shoulder_pan', 'nonexistent'])


def test_leader_fk_missing_urdf_raises():
    with pytest.raises(FileNotFoundError):
        SO101LeaderFK('/nonexistent/leader.urdf')


def test_calibration_override_changes_pose(leader_urdf):
    """An override must actually move the TCP -- this is the tape-measure path."""
    base = SO101LeaderFK(leader_urdf)
    shifted = SO101LeaderFK(
        leader_urdf, overrides={'elbow_flex': {'xyz': (0.2127, 0.0, 0.0)}})
    d = np.linalg.norm(base.fk([0.0] * 5)[:3, 3] - shifted.fk([0.0] * 5)[:3, 3])
    assert np.isclose(d, 0.1, atol=1e-9)


def test_joint_limits_parsed(leader_urdf):
    limits = SO101LeaderFK(leader_urdf).joint_limits()
    assert len(limits) == 5
    assert all(lo is not None and hi is not None for lo, hi in limits)
    assert limits[0] == pytest.approx((-1.92, 1.92))


# -------------------------------------------------------------------- UR5e FK

def test_ur5e_dh_matches_urdf_position(ur5e_urdf):
    """The DH table must reproduce ur_description's base_link->tool0 position."""
    urdf_fk = SO101LeaderFK(
        ur5e_urdf, joint_names=UR5E_JOINTS, base_link='base_link', tip_link='tool0')
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        q = rng.uniform(-math.pi, math.pi, 6)
        worst = max(worst, np.linalg.norm(urdf_fk.fk(q)[:3, 3] - ur5e_fk(q)[:3, 3]))
    assert worst < 1e-9, f'DH position deviates from URDF by {worst:.3e} m'


def test_ur5e_dh_matches_urdf_orientation(ur5e_urdf):
    """With TOOL_FRAME_OFFSET applied, orientation must match too. Without the
    offset the DH flange frame differs from tool0 by pi about X."""
    urdf_fk = SO101LeaderFK(
        ur5e_urdf, joint_names=UR5E_JOINTS, base_link='base_link', tip_link='tool0')
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(200):
        q = rng.uniform(-math.pi, math.pi, 6)
        err = rotation_error(ur5e_fk(q)[:3, :3], urdf_fk.fk(q)[:3, :3])
        worst = max(worst, np.linalg.norm(err))
    assert worst < 1e-8, f'DH orientation deviates from URDF by {worst:.3e} rad'


def test_ur5e_tool_offset_is_required(ur5e_urdf):
    """Guard against someone 'simplifying' TOOL_FRAME_OFFSET away."""
    urdf_fk = SO101LeaderFK(
        ur5e_urdf, joint_names=UR5E_JOINTS, base_link='base_link', tip_link='tool0')
    q = np.array([0.3, -0.9, 1.2, -0.4, 0.7, 0.2])
    without = rotation_error(
        ur5e_fk(q, apply_tool_offset=False)[:3, :3], urdf_fk.fk(q)[:3, :3])
    assert np.linalg.norm(without) > 3.0


def test_tool_frame_offset_is_a_valid_rotation():
    R = TOOL_FRAME_OFFSET[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3))
    assert np.isclose(np.linalg.det(R), 1.0)


def test_ur5e_reach_matches_datasheet():
    """Zero config puts the UR5e fully extended horizontally; the horizontal
    radius there is the datasheet working radius of 850 mm."""
    p = ur5e_fk(np.zeros(6))[:3, 3]
    assert math.hypot(p[0], p[1]) == pytest.approx(0.850, abs=0.002)


def test_ur5e_dh_table_shape():
    assert len(UR5E_DH_TABLE) == 6
    assert all(len(row) == 3 for row in UR5E_DH_TABLE)


def test_ur5e_d1_is_ur5e_not_ur5():
    """Regression guard: the UR5 value 0.089159 silently gives a 73 mm bias."""
    assert UR5E_DH_TABLE[0][1] == pytest.approx(0.1625)


# ------------------------------------------------- real SO-101 leader URDF

REAL_LEADER_URDF = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'urdf', 'so101_leader.urdf')


@pytest.fixture(scope='module')
def real_leader():
    if not os.path.isfile(REAL_LEADER_URDF):
        pytest.skip('real leader URDF not installed')
    return SO101LeaderFK(REAL_LEADER_URDF)


def test_real_leader_is_leader_not_follower(real_leader):
    """Guard against someone swapping in the follower URDF, which has different
    link proportions and would silently produce a wrong TCP."""
    with open(REAL_LEADER_URDF) as fh:
        text = fh.read()
    assert 'so101_leader' in text
    assert 'trigger_so101_v1' in text, 'no trigger mesh -- this looks like the follower'
    assert 'moving_jaw' not in text, 'moving_jaw mesh present -- this IS the follower'


def test_real_leader_chain_and_tip(real_leader):
    assert [j['name'] for j in real_leader.chain] == [
        'shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']
    assert real_leader.tip_link == 'gripper_frame_link'


def test_real_leader_reach_is_plausible(real_leader):
    """SO-101 leader reach is roughly 0.35-0.50 m fully extended. A value far
    outside that means the chain or the fixed tail was misparsed."""
    r = np.linalg.norm(real_leader.fk([0.0] * 5)[:3, 3])
    assert 0.30 < r < 0.55, f'implausible reach {r:.3f} m'


def test_real_leader_pose_is_valid_se3(real_leader):
    for q in ([0.0] * 5, [0.3, -0.5, 0.7, -0.2, 1.0]):
        T = real_leader.fk(q)
        assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-10)
        assert np.isclose(np.linalg.det(T[:3, :3]), 1.0)


def test_real_leader_joint_limits_are_finite(real_leader):
    for lo, hi in real_leader.joint_limits():
        assert lo is not None and hi is not None
        assert lo < hi


def test_real_leader_stays_within_reach_over_limits(real_leader):
    """Sample the reachable joint space; the TCP must never exceed the arm's
    kinematic reach. Catches a bad axis or a duplicated link offset."""
    limits = real_leader.joint_limits()
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(500):
        q = [rng.uniform(lo, hi) for lo, hi in limits]
        worst = max(worst, np.linalg.norm(real_leader.fk(q)[:3, 3]))
    assert worst < 0.60, f'TCP reached {worst:.3f} m, beyond plausible reach'


def test_real_leader_pan_is_vertical_axis_rotation(real_leader):
    """shoulder_pan must rotate the TCP about a vertical axis: constant height,
    constant radius. Best single check that the base transform parsed correctly.

    Note the axis is NOT through the base origin. This URDF offsets shoulder_pan
    to x=0.0388 and flips it (rpy has a pi roll and yaw), so the axis direction
    in base coordinates is (0, 0, -1) and it passes through that offset point.
    Radius therefore has to be measured about the joint origin, not the base
    origin -- measuring from the base makes this look broken when it is not.
    """
    pan = real_leader.chain[0]
    cx, cy = pan['xyz'][0], pan['xyz'][1]

    axis_in_base = _rpy_to_matrix(pan['rpy']) @ np.asarray(pan['axis'], dtype=float)
    assert abs(abs(axis_in_base[2]) - 1.0) < 1e-5, 'shoulder_pan axis is not vertical'

    poses = [real_leader.fk([a, 0.2, -0.3, 0.4, 0.1]) for a in (-0.6, 0.0, 0.6)]
    heights = [T[2, 3] for T in poses]
    radii = [math.hypot(T[0, 3] - cx, T[1, 3] - cy) for T in poses]
    assert np.allclose(heights, heights[0], atol=1e-5)
    assert np.allclose(radii, radii[0], atol=1e-5)


def test_real_leader_mesh_paths_resolve(real_leader):
    """Mesh paths were repointed at this package; make sure the files exist,
    or robot_state_publisher and RViz will fail at runtime."""
    import re
    with open(REAL_LEADER_URDF) as fh:
        refs = set(re.findall(r'package://so101_ur5e_teleop/urdf/(meshes/[^"]+)', fh.read()))
    assert refs, 'no repointed mesh references found'
    base = os.path.dirname(REAL_LEADER_URDF)
    missing = [r for r in refs if not os.path.isfile(os.path.join(base, r))]
    assert not missing, f'missing mesh files: {sorted(missing)[:5]}'


def test_real_leader_no_stale_upstream_mesh_paths():
    with open(REAL_LEADER_URDF) as fh:
        assert 'package://so101_description/' not in fh.read()


# ------------------------------------------- DLS solve and safety functions

from config.IK import (  # noqa: E402
    ur5e_jacobian, damped_pinv, joint_limit_scaling, singularity_scaling,
    UR5E_JOINT_LIMITS, SINGULARITY_HALT_COND,
)

READY_POSE = [0.0, -1.57, -1.57, -1.57, 1.57, 0.0]
SINGULAR_POSE = [0.0, -1.57, 0.0, -1.57, 0.0, 0.0]   # elbow straight


def test_jacobian_shapes():
    assert ur5e_jacobian(READY_POSE).shape == (6, 6)
    assert ur5e_jacobian(READY_POSE, position_only=True).shape == (3, 6)


def test_jacobian_matches_finite_difference():
    """The analytic geometric Jacobian must agree with differentiating the FK."""
    q = np.array([0.3, -0.9, 1.2, -0.4, 0.7, 0.2])
    J = ur5e_jacobian(q)
    eps = 1e-7
    T0 = ur5e_fk(q, apply_tool_offset=False)
    for i in range(6):
        dq = q.copy(); dq[i] += eps
        T1 = ur5e_fk(dq, apply_tool_offset=False)
        num_lin = (T1[:3, 3] - T0[:3, 3]) / eps
        assert np.allclose(J[:3, i], num_lin, atol=1e-4), f'linear col {i}'
        dR = (T1[:3, :3] - T0[:3, :3]) @ T0[:3, :3].T
        num_ang = np.array([dR[2, 1], dR[0, 2], dR[1, 0]]) / eps
        assert np.allclose(J[3:, i], num_ang, atol=1e-4), f'angular col {i}'


def test_damped_pinv_recovers_velocity():
    """J @ (J^+ v) should reproduce v closely when well conditioned."""
    J = ur5e_jacobian(READY_POSE, position_only=True)
    v = np.array([0.05, -0.02, 0.03])
    assert np.allclose(J @ (damped_pinv(J, 0.01) @ v), v, atol=5e-3)


def test_damped_pinv_stays_finite_at_singularity():
    """Damping exists so a singular Jacobian does not produce infinite rates."""
    J = ur5e_jacobian(SINGULAR_POSE)
    q_dot = damped_pinv(J, 0.05) @ np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.all(np.isfinite(q_dot))
    assert np.max(np.abs(q_dot)) < 1e3


def test_singularity_scaling_blocks_singular_pose():
    scale, cond = singularity_scaling(ur5e_jacobian(SINGULAR_POSE))
    assert cond > SINGULARITY_HALT_COND
    assert scale == 0.0


def test_singularity_scaling_allows_good_pose():
    scale, cond = singularity_scaling(ur5e_jacobian(READY_POSE))
    assert cond < 30.0
    assert scale == 1.0


def test_singularity_scaling_is_monotonic():
    """Scale must never increase as conditioning worsens."""
    poses = [READY_POSE,
             [0.0, -1.4, -1.0, -1.6, 1.57, 0.0],
             [0.0, -1.57, -0.3, -1.57, 1.57, 0.0],
             SINGULAR_POSE]
    scored = [(np.linalg.cond(ur5e_jacobian(p)), singularity_scaling(ur5e_jacobian(p))[0])
              for p in poses]
    scored.sort(key=lambda t: t[0])
    scales = [s for _, s in scored]
    assert all(a >= b - 1e-12 for a, b in zip(scales, scales[1:])), scales


def test_position_only_is_better_conditioned():
    """The reason position-only is the default."""
    c6 = np.linalg.cond(ur5e_jacobian(READY_POSE))
    c3 = np.linalg.cond(ur5e_jacobian(READY_POSE, position_only=True))
    assert c3 < c6


def test_joint_limit_scaling_blocks_motion_into_limit():
    q = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    q[2] = UR5E_JOINT_LIMITS[2][1]          # elbow exactly at its upper limit
    q_dot = joint_limit_scaling(q, [0.0, 0.0, 0.5, 0.0, 0.0, 0.0])
    assert q_dot[2] == pytest.approx(0.0)


def test_joint_limit_scaling_allows_motion_away_from_limit():
    q = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    q[2] = UR5E_JOINT_LIMITS[2][1]
    q_dot = joint_limit_scaling(q, [0.0, 0.0, -0.5, 0.0, 0.0, 0.0])
    assert q_dot[2] == pytest.approx(-0.5), 'escaping a limit must not be damped'


def test_joint_limit_scaling_ramps_not_steps():
    lo, hi = UR5E_JOINT_LIMITS[0]
    vals = []
    for frac in (1.0, 0.5, 0.1, 0.0):
        q = [hi - frac * 0.20, 0, 0, 0, 0, 0]
        vals.append(joint_limit_scaling(q, [0.5, 0, 0, 0, 0, 0])[0])
    assert all(a >= b - 1e-12 for a, b in zip(vals, vals[1:])), vals
    assert vals[0] == pytest.approx(0.5)
    assert vals[-1] == pytest.approx(0.0)


def test_joint_limit_scaling_untouched_when_far_from_limits():
    q = [0.0] * 6
    cmd = [0.4, -0.3, 0.2, -0.1, 0.5, -0.5]
    assert np.allclose(joint_limit_scaling(q, cmd), cmd)


# ------------------------------------------------------------------- services

def test_retare_resumes_streaming():
    """~/stop tells you to call ~/retare to resume, so ~/retare must actually
    clear the stop. Source-level check: importing teleop_bridge needs rclpy and
    controller_manager_msgs, which the kinematics suite deliberately avoids."""
    import re
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'so101_ur5e_teleop', 'teleop_bridge.py')
    with open(path) as fh:
        src = fh.read()
    body = re.search(r'def _retare_srv\(.*?\n(.*?)\n    def ', src, re.S)
    assert body, '_retare_srv not found'
    assert 'self.streaming = True' in body.group(1), (
        '_retare_srv must resume streaming; without it ~/stop is permanent')
