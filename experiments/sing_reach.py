#!/usr/bin/env python3
"""Scripted outward reach toward the elbow singularity.

Start pose = pose_e4.json with the base turned 45 deg to the right. The tool
target slides straight along the forearm direction and back, through the
unmodified control tick of teleop_bridge.py (the SO-101 is bypassed).

  python3 sing_reach.py              # offline numbers and a plot
  python3 sing_reach.py --rehearse   # watch it on the mock UR5e in RViz
  python3 sing_reach.py --live test  # REAL robot, shorter reach (45 cm), once
  python3 sing_reach.py --live near  # REAL robot, 64 cm, 3 runs
  python3 sing_reach.py --live past  # REAL robot, 66 cm, 3 runs
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np

import e3_sensitivity as e3
import e4_envelope as e4
import joint_experiments as je

HERE = os.path.dirname(os.path.abspath(__file__))
TURN = math.radians(-45.0)          # right = clockwise seen from above
REACHES = dict(near=0.64, past=0.66)    # m travelled by the tool target
PEAK_SPEED = 0.04                   # m/s
HOLD = 3.0


def start_pose():
    with open(os.path.join(HERE, 'pose_e4.json')) as f:
        saved = json.load(f)
    q = np.array([saved[j] for j in je.JOINTS])
    q[0] += TURN
    return q


def profile(reach):
    """Distance along the line at 100 Hz: rest, ease out, hold, ease back, rest."""
    t_move = math.pi * reach / (2 * PEAK_SPEED)
    out = reach * 0.5 * (1 - np.cos(np.pi * np.arange(0, t_move, 1 / e3.RATE) / t_move))
    rest = np.zeros(int(e3.SETTLE * e3.RATE))
    return np.concatenate([rest, out, np.full(int(HOLD * e3.RATE), reach), out[::-1], rest])


class DirectTarget:
    """Replaces the leader kinematics: the first three 'angles' are the tip position."""

    def __init__(self):
        self.p = None

    def fk(self, angles):
        T = np.eye(4)
        T[:3, 3] = angles[:3]
        return T


def setup(h, pose):
    h.b.leader_fk = DirectTarget()
    h.b.frame_rot = h.tb._rot_z(e4.forward_rotation(pose))


def leader_values(distance):
    # forward_rotation() makes leader +x the robot's forward direction
    return np.array([distance, 0.0, 0.0, 0.0, 0.0])


def chain(q):
    from so101_ur5e_teleop.config.IK import UR5E_DH_TABLE, _dh
    T, p = np.eye(4), []
    for qi, (a, d, alpha) in zip(q, UR5E_DH_TABLE):
        T = T @ _dh(qi, d, a, alpha)
        p.append(T[:3, 3].copy())
    return np.array(p)


def simulate(h, pose, reach):
    from so101_ur5e_teleop.config.IK import ur5e_fk
    s = profile(reach)
    q = pose.copy()
    h.start(dict(e3.DEFAULT, scale=1.0), leader_values(0.0), q)
    prev = np.zeros(6)
    rows = []
    for d in s:
        u, tgt, act, diag = h.tick(leader_values(d), q)
        q = q + prev / e3.RATE
        prev = u
        P = chain(q)
        tool = ur5e_fk(q)[:3, 3]
        rows.append((d, math.degrees(q[2]), diag[0], diag[1],
                     np.linalg.norm(np.subtract(tgt, act)) if diag[3] == 0 else np.nan,
                     np.abs(u).max(), P[1:, 2].min(), np.hypot(*tool[:2]), *tool, diag[3], diag[4]))
    return np.array(rows)


def offline():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from so101_ur5e_teleop.config.IK import ur5e_fk
    import rclpy
    os.environ['ROS_DOMAIN_ID'] = str(random.randint(150, 230))
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    rclpy.init()
    h = e3.Harness(False)
    pose = start_pose()
    setup(h, pose)
    p0 = ur5e_fk(pose)[:3, 3]
    print('SIMULATION. Start joints (deg):', np.degrees(pose).round(1).tolist())
    print('tool at start (ROS base frame, m):', p0.round(3).tolist())
    fig, ax = plt.subplots(4, 2, figsize=(12, 10), sharex='col')
    for col, (name, reach) in enumerate(REACHES.items()):
        r = simulate(h, pose, reach)
        i = np.argmin(r[:, 1])
        print(f'\n{name}: target travels {100 * reach:.0f} cm, {len(r) / e3.RATE:.0f} s')
        print(f'  smallest elbow bend {r[:, 1].min():.1f} deg | worst cond {np.nanmax(r[:, 2]):.0f} | '
              f'lowest singularity speed scale {np.nanmin(r[:, 3]):.2f} | refused ticks {int(np.sum(r[:, 11] != 0))}')
        print(f'  tool error max {1000 * np.nanmax(r[:, 4]):.0f} mm | peak joint speed {r[:, 5].max():.2f} rad/s '
              f'| speed-limited {100 * np.mean(r[:, 12] > 0):.0f}%')
        print(f'  farthest tool: {100 * r[:, 7].max():.0f} cm from the base column, at '
              f'{r[i, 8:11].round(2).tolist()} | lowest joint or flange {100 * r[:, 6].min():.0f} cm above base')
        print(f'  ends {1000 * np.linalg.norm(r[-1, 8:11] - p0):.0f} mm from where it started')
        t = np.arange(len(r)) / e3.RATE
        for row, (k, label, mul) in enumerate(((1, 'elbow bend [deg]', 1), (2, 'condition number', 1),
                                              (4, 'tool error [mm]', 1000), (5, 'peak joint speed [rad/s]', 1))):
            ax[row, col].plot(t, mul * r[:, k], 'k')
            ax[row, col].set_ylabel(label)
        ax[0, col].set_title(f'{name} ({100 * reach:.0f} cm) - simulated')
        ax[3, col].set_xlabel('Time [s]')
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, 'figs'), exist_ok=True)
    fig.savefig(os.path.join(HERE, 'figs', 'sing_reach_sim.png'), dpi=110)
    rclpy.shutdown()


def rehearse():
    e4.check_target(False)                  # refuses unless only a mock driver is up
    import rclpy
    rclpy.init()
    h = e3.Harness(True)
    pose = start_pose()
    setup(h, pose)
    _, Rig = je.make_node()
    rig = Rig()
    try:
        rig.spin_for(2.0)
        if rig.q is None:
            sys.exit('no /joint_states: is the mock driver running (same ROS_DOMAIN_ID)?')
        for name, reach in REACHES.items():
            je.go_to(rig, pose)
            input(f'Enter to play "{name}" on the mock arm: ')
            rig.activate(je.CONTROLLERS['fvel'])
            rig.spin_for(0.5)
            s = profile(reach)
            h.start(dict(e3.DEFAULT, scale=1.0), leader_values(0.0), rig.q)
            state = dict(k=0)

            def tick():
                if state['k'] < len(s):
                    _, _, _, diag = h.tick(leader_values(s[state['k']]), rig.q)
                    if state['k'] % 50 == 0:
                        print(f"\r   elbow {math.degrees(rig.q[2]):5.1f} deg  cond {diag[0]:6.1f}  "
                              f"scale {diag[1]:.2f}   ", end='', flush=True)
                    state['k'] += 1

            timer = rig.create_timer(1.0 / e3.RATE, tick)
            while rclpy.ok() and state['k'] < len(s):
                rclpy.spin_once(rig, timeout_sec=0.02)
            rig.destroy_timer(timer)
            rig.stop('fvel')
            print()
        je.go_to(rig, pose)
        time.sleep(0.5)
    except KeyboardInterrupt:
        print('\nstopped.')
    finally:
        if rclpy.ok():
            rig.activate(je.SAFE)
            rclpy.shutdown()


# real-robot stops (simulation: peak 0.16 rad/s, elbow >= 5.5 deg, error <= 50 mm)
LIVE_SPEED, LIVE_ELBOW, LIVE_ERR, LIVE_HEIGHT, LIVE_OFF_PATH = 0.35, math.radians(4), 0.08, 0.30, 0.15


def live(which):
    e4.check_target(True)                   # real driver only
    import rclpy
    from rcl_interfaces.msg import Log
    from so101_ur5e_teleop.config.IK import ur5e_fk
    rclpy.init()
    h = e3.Harness(True)
    pose = start_pose()
    setup(h, pose)
    reach = dict(REACHES, test=0.45)[which]
    # simulate first with the command publisher detached; its joints are the reference path
    real, h.cmd.real = h.cmd.real, None
    q, prev, path = pose.copy(), np.zeros(6), []
    h.start(dict(e3.DEFAULT, scale=1.0), leader_values(0.0), q)
    for d in profile(reach):
        u = h.tick(leader_values(d), q)[0]
        q, prev = q + prev / e3.RATE, u
        path.append(q)
    h.cmd.real = real
    path = np.array(path)

    _, Rig = je.make_node()
    rig = Rig()
    rig.warning = None

    def rosout(m):
        if 'ErrorCodeMessage' in m.msg or 'protective stop' in m.msg.lower():
            rig.warning = 'robot controller warning: ' + m.msg

    rig.create_subscription(Log, '/rosout', rosout, 100)
    out = os.path.join(HERE, 'data_sing')
    os.makedirs(out, exist_ok=True)
    try:
        rig.spin_for(2.0)
        if rig.q is None:
            sys.exit('no /joint_states: is the UR driver running?')
        if rig.count_publishers(h.tb.VELOCITY_COMMAND_TOPIC) > 2:
            sys.exit('something else is publishing velocity commands: stop it first')
        for rep_no in range(1, (1 if which == 'test' else 3) + 1):
            je.go_to(rig, pose)
            input(f'[{which} run {rep_no}] the tool will reach {100 * reach:.0f} cm forward and return. '
                  'Line clear, hand on e-stop. Enter to MOVE: ')
            rig.activate(je.CONTROLLERS['fvel'])
            rig.spin_for(0.5)
            run_live(rclpy, rig, h, pose, reach, path, ur5e_fk,
                     os.path.join(out, f'sing_{which}_{time.strftime("%H%M%S")}'))
        je.go_to(rig, pose)
        print('Done. BACK UP the data folder:', out)
    except KeyboardInterrupt:
        print('\nstopped.')
    except RuntimeError as exc:
        print('\nABORTED:', exc)
        sys.exit(1)
    finally:
        if rclpy.ok():
            try:
                rig.activate(je.SAFE)
            except Exception as exc:
                print('could not restore the trajectory controller:', exc)
            rclpy.shutdown()


def run_live(rclpy, rig, h, pose, reach, path, ur5e_fk, name):
    s = profile(reach)
    h.start(dict(e3.DEFAULT, scale=1.0), leader_values(0.0), rig.q)
    state = dict(k=0, error=None)
    log = []

    def tick():
        k = state['k']
        if state['error'] or k >= len(s):
            return
        now = time.monotonic()
        if now - rig.last_rx > je.STALE:
            state['error'] = '/joint_states stale'
        elif np.abs(rig.qd).max() > LIVE_SPEED:
            state['error'] = 'joint faster than expected'
        elif np.abs(rig.q - path[k]).max() > LIVE_OFF_PATH:
            state['error'] = 'arm left the simulated path'
        elif abs(rig.q[2]) < LIVE_ELBOW:
            state['error'] = 'elbow too straight'
        elif ur5e_fk(rig.q)[2, 3] < LIVE_HEIGHT:
            state['error'] = 'tool too low'
        elif rig.speed is not None and rig.speed < 99.0:
            state['error'] = f'speed scaling dropped to {rig.speed:.0f}%'
        elif rig.warning:
            state['error'] = rig.warning
        if state['error']:
            h.b.publish_zero_velocity()
            return
        state['k'] += 1
        u, tgt, act, diag = h.tick(leader_values(s[k]), rig.q)
        log.append((now, s[k], *u, *tgt, *act, *diag))
        if diag[3] != 0:
            state['error'] = f'bridge refused to move (status {diag[3]:g})'
        elif np.linalg.norm(np.subtract(tgt, act)) > LIVE_ERR:
            state['error'] = 'tool too far behind'
        if k % 25 == 0:
            print(f"\r   elbow {math.degrees(rig.q[2]):5.1f} deg  cond {diag[0]:6.1f}  "
                  f"scale {diag[1]:.2f}   ", end='', flush=True)

    rig.log, rig.warning = [], None
    timer = rig.create_timer(1.0 / e3.RATE, tick)
    try:
        while rclpy.ok() and state['k'] < len(s) and not state['error']:
            rclpy.spin_once(rig, timeout_sec=0.02)
            if time.monotonic() - rig.last_rx > je.STALE:
                state['error'] = '/joint_states stale'
    except KeyboardInterrupt:
        state['error'] = 'stopped by user'
        raise
    finally:
        rig.destroy_timer(timer)
        if rclpy.ok():
            rig.stop('fvel')
        js, rig.log = np.array(rig.log), None
        if state['error'] or state['k'] < len(s):
            name += '.ABORTED'
        meta = dict(reach=reach, pose=list(pose), error=state['error'], date=time.strftime('%F %T'),
                    joint_states_columns='stamp, rx_monotonic, q[6], qd[6], effort[6]',
                    command_columns='tick_monotonic, target_distance, qdot_cmd[6], target_xyz[3], '
                                    'actual_xyz[3], cond, sing_scale, qdot_norm, status, '
                                    'n_vel_clamped, n_slew_clamped')
        np.savez_compressed(name + '.npz', joint_states=js, commands=np.array(log),
                            meta=json.dumps(meta))
    print()
    if state['error']:
        raise RuntimeError(state['error'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rehearse', action='store_true', help='mock robot only')
    ap.add_argument('--live', choices=['test', 'near', 'past'], help='MOVE THE REAL ROBOT')
    args = ap.parse_args()
    if args.live:
        live(args.live)
    else:
        rehearse() if args.rehearse else offline()
