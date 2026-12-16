#!/usr/bin/env python3
"""Report how close the UR5e currently is to a singularity.

Servo refuses to move near singular configurations, and the failure mode is
opaque: it spams "Very close to a singularity, emergency stop" without telling
you which joint is responsible or how far off you are. This prints the Jacobian
condition number -- the same quantity Servo thresholds on -- next to the limits
from config/so101_ur5e_servo.yaml, so you can see exactly where you stand.

Read-only. Commands nothing, safe with a real arm powered and live.

    ros2 run so101_ur5e_teleop singularity_check
"""
import sys

import numpy as np
import rclpy
from sensor_msgs.msg import JointState

try:
    from ..config.IK import UR5E_JOINTS, ur5e_fk
except ImportError:
    from config.IK import UR5E_JOINTS, ur5e_fk

# Must match config/so101_ur5e_servo.yaml.
LOWER_SINGULARITY_THRESHOLD = 30.0
HARD_STOP_SINGULARITY_THRESHOLD = 100.0


def numerical_jacobian(q, eps=1e-6):
    """6x6 geometric Jacobian by finite differences on the FK."""
    J = np.zeros((6, 6))
    T0 = ur5e_fk(q)
    for i in range(6):
        dq = np.array(q, dtype=float)
        dq[i] += eps
        T1 = ur5e_fk(dq)
        J[:3, i] = (T1[:3, 3] - T0[:3, 3]) / eps
        dR = (T1[:3, :3] - T0[:3, :3]) @ T0[:3, :3].T
        J[3:, i] = np.array([dR[2, 1], dR[0, 2], dR[1, 0]]) / eps
    return J


def main(args=None):
    rclpy.init(args=args)
    node = rclpy.create_node('singularity_check')
    got = {}
    node.create_subscription(
        JointState, '/joint_states',
        lambda m: got.update(zip(m.name, m.position)), 10)

    for _ in range(100):
        rclpy.spin_once(node, timeout_sec=0.1)
        if all(j in got for j in UR5E_JOINTS):
            break
    else:
        print('No /joint_states containing UR5e joints. Is the driver running?')
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(1)

    q = [got[j] for j in UR5E_JOINTS]
    cond = np.linalg.cond(numerical_jacobian(q))

    print('\ncurrent UR5e configuration:')
    for name, v in zip(UR5E_JOINTS, q):
        print(f'  {name:<22} {v:+.4f} rad  ({np.degrees(v):+7.1f} deg)')

    print(f'\nJacobian condition number: {cond:.1f}')
    print(f'  slowdown begins at       {LOWER_SINGULARITY_THRESHOLD}')
    print(f'  emergency stop at        {HARD_STOP_SINGULARITY_THRESHOLD}')

    if cond > HARD_STOP_SINGULARITY_THRESHOLD:
        print('\n  >> SINGULAR. Servo will emergency-stop and refuse to move.')
        elbow = got.get('elbow_joint', 0.0)
        if abs(elbow) < 0.3:
            print(f'     elbow_joint is {elbow:+.3f} rad -- the arm is straight.')
            print('     That is the elbow singularity. Jog the elbow toward')
            print('     -1.57 rad (-90 deg) and re-run this check.')
        if abs(got.get('wrist_2_joint', 1.0)) < 0.1:
            print('     wrist_2_joint is near 0 -- that is the wrist singularity.')
            print('     Move it toward +/-1.57 rad.')
        code = 1
    elif cond > LOWER_SINGULARITY_THRESHOLD:
        print('\n  >> Servo will damp motion here. Usable, but sluggish.')
        code = 0
    else:
        print('\n  >> Clear. Safe to servo from this pose.')
        code = 0

    node.destroy_node()
    rclpy.shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()
