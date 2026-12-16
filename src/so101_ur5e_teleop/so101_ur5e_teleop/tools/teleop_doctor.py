#!/usr/bin/env python3
"""End-to-end diagnostic for the SO-101 -> UR5e teleop chain.

Walks every link in order and reports the first one that is broken, so you do
not have to guess which of six stages is at fault:

    leader servos -> /so101_leader/joint_states
                  -> teleop_bridge (FK, retarget)
                  -> /servo_node/delta_twist_cmds
                  -> servo_node (IK, safety)
                  -> /forward_position_controller/commands
                  -> controller -> robot -> /joint_states

Read-only. Publishes nothing and commands no motion; safe with a live arm.

    ros2 run so101_ur5e_teleop teleop_doctor
"""
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from rcl_interfaces.srv import GetParameters
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, Int8

try:
    from ..config.IK import UR5E_JOINTS, ur5e_fk
    from ..config.FK import SO101_ARM_JOINTS
except ImportError:
    from config.IK import UR5E_JOINTS, ur5e_fk
    from config.FK import SO101_ARM_JOINTS

SAMPLE_SEC = 5.0

# moveit_servo StatusCode
SERVO_STATUS = {
    0: 'NO_WARNING - servo is happy',
    1: 'DECELERATE_FOR_APPROACHING_SINGULARITY',
    2: 'HALT_FOR_SINGULARITY - output forced to zero',
    3: 'DECELERATE_FOR_LEAVING_SINGULARITY',
    4: 'DECELERATE_FOR_COLLISION',
    5: 'HALT_FOR_COLLISION - output forced to zero',
    6: 'JOINT_BOUND - a joint hit its limit margin',
    7: 'INVALID',
}

OK, WARN, BAD = 'PASS', 'WARN', 'FAIL'


def numerical_jacobian(q, eps=1e-6):
    J = np.zeros((6, 6))
    T0 = ur5e_fk(q)
    for i in range(6):
        dq = np.array(q, dtype=float); dq[i] += eps
        T1 = ur5e_fk(dq)
        J[:3, i] = (T1[:3, 3] - T0[:3, 3]) / eps
        dR = (T1[:3, :3] - T0[:3, :3]) @ T0[:3, :3].T
        J[3:, i] = np.array([dR[2, 1], dR[0, 2], dR[1, 0]]) / eps
    return J


def main(args=None):
    rclpy.init(args=args)
    node = rclpy.create_node('teleop_doctor')

    ur, leader, twists, cmds, status = [], [], [], [], []
    node.create_subscription(JointState, '/joint_states',
                             lambda m: ur.append((time.time(), dict(zip(m.name, m.position)))), 50)
    node.create_subscription(JointState, '/so101_leader/joint_states',
                             lambda m: leader.append((time.time(), dict(zip(m.name, m.position)))), 50)
    node.create_subscription(TwistStamped, '/servo_node/delta_twist_cmds',
                             lambda m: twists.append(m), 50)
    node.create_subscription(Float64MultiArray, '/forward_position_controller/commands',
                             lambda m: cmds.append(list(m.data)), 50)
    node.create_subscription(Int8, '/servo_node/status', lambda m: status.append(m.data), 10)

    print(f'\nSampling for {SAMPLE_SEC:g}s -- move the leader arm now.\n')
    t0 = time.time()
    while time.time() - t0 < SAMPLE_SEC:
        rclpy.spin_once(node, timeout_sec=0.05)

    results = []

    def rate(buf):
        if len(buf) < 2:
            return 0.0
        return len(buf) / SAMPLE_SEC

    # 1. leader
    lr = rate(leader)
    if lr == 0:
        results.append((BAD, 'leader /so101_leader/joint_states',
                        'no messages -- so101_leader_publisher is not running'))
    else:
        names = leader[-1][1]
        missing = [j for j in SO101_ARM_JOINTS if j not in names]
        if missing:
            results.append((BAD, 'leader joints', f'missing {missing}'))
        else:
            spread = 0.0
            for j in SO101_ARM_JOINTS:
                v = [s[1][j] for s in leader if j in s[1]]
                spread = max(spread, max(v) - min(v))
            note = f'{lr:.0f} Hz, max joint movement {spread:.4f} rad'
            if spread < 1e-3:
                results.append((WARN, 'leader', note + ' -- leader did not move during sampling'))
            else:
                results.append((OK, 'leader', note))

    # 2. bridge output
    tr = rate(twists)
    if tr == 0:
        results.append((BAD, 'bridge -> /servo_node/delta_twist_cmds',
                        'no twists -- bridge not streaming (still waiting for topics? dry_run?)'))
    else:
        mags = [np.linalg.norm([t.twist.linear.x, t.twist.linear.y, t.twist.linear.z]) for t in twists]
        frame = twists[-1].header.frame_id
        peak = max(mags)
        note = f'{tr:.0f} Hz, peak |v| {peak:.4f} m/s, frame_id "{frame}"'
        if peak < 1e-4:
            results.append((WARN, 'bridge twists', note + ' -- all ~zero'))
        else:
            results.append((OK, 'bridge twists', note))
        if not frame:
            results.append((BAD, 'twist frame_id', 'empty -- servo cannot resolve the command frame'))

    # 3. servo status
    if status:
        codes = sorted(set(status))
        worst = max(codes)
        desc = ', '.join(SERVO_STATUS.get(c, str(c)) for c in codes)
        results.append((BAD if worst in (2, 5) else (WARN if worst else OK),
                        'servo status', desc))
    else:
        results.append((WARN, 'servo status', 'no messages on /servo_node/status'))

    # 4. servo output -- the decisive one
    cr = rate(cmds)
    if cr == 0:
        results.append((BAD, 'servo -> /forward_position_controller/commands',
                        'SERVO IS PUBLISHING NOTHING. It receives twists but emits no joint commands.'))
    else:
        arr = np.array(cmds)
        span = float(np.max(arr, axis=0).max() - np.min(arr, axis=0).min()) if len(arr) > 1 else 0.0
        note = f'{cr:.0f} Hz, commanded span {span:.5f} rad'
        results.append((OK if span > 1e-4 else WARN, 'servo output',
                        note + ('' if span > 1e-4 else ' -- commands constant (scaled to zero?)')))

    # 5. robot response
    if not ur:
        results.append((BAD, 'robot /joint_states', 'no messages -- driver not connected'))
    else:
        q = [ur[-1][1][j] for j in UR5E_JOINTS if j in ur[-1][1]]
        if len(q) == 6:
            moved = 0.0
            for j in UR5E_JOINTS:
                v = [s[1][j] for s in ur if j in s[1]]
                moved = max(moved, max(v) - min(v))
            results.append((OK if moved > 5e-3 else WARN, 'robot motion',
                            f'{rate(ur):.0f} Hz, largest joint range {moved:.5f} rad'))
            cond = np.linalg.cond(numerical_jacobian(q))
            results.append((OK if cond < 30 else (WARN if cond < 100 else BAD),
                            'singularity', f'cond(J) = {cond:.1f} (damp >30, halt >100)'))

    # 6. bridge dry_run
    cli = node.create_client(GetParameters, '/so101_ur5e_teleop_bridge/get_parameters')
    if cli.wait_for_service(timeout_sec=3.0):
        req = GetParameters.Request(names=['dry_run', 'workspace_scale'])
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=3.0)
        r = fut.result()
        if r and len(r.values) >= 2:
            dry = r.values[0].bool_value
            scale = r.values[1].double_value
            results.append((BAD if dry else OK, 'bridge dry_run',
                            f'dry_run={dry}' + (' -- NOTHING IS PUBLISHED TO SERVO' if dry else
                                                f', workspace_scale={scale:g}')))
    else:
        results.append((WARN, 'bridge params', 'bridge node not reachable'))

    print('=' * 74)
    for level, name, detail in results:
        print(f'  [{level}] {name}\n         {detail}')
    print('=' * 74)

    fails = [r for r in results if r[0] == BAD]
    if fails:
        print(f'\nFirst broken link: {fails[0][1]}\n  {fails[0][2]}')
    else:
        print('\nEvery link healthy.')

    node.destroy_node()
    rclpy.shutdown()
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
