#!/usr/bin/env python3
"""E3: parameter sensitivity of the Cartesian retargeting, one factor at a time.

Runs the UNMODIFIED control tick of teleop_bridge.py with a scripted SO-101
motion in place of the real leader. Parameters are overridden in memory only.

  python3 e3_sensitivity.py                 # offline simulation, nothing moves
  python3 e3_sensitivity.py --smoke --live  # one small baseline run  (MOVES)
  python3 e3_sensitivity.py --live          # all runs                (MOVES)

Live mode refuses any condition that fails the offline screen. It starts every
run from pose.json. It does NOT check for collisions. Watch the driver terminal:
stop on any C174 warning (the script also tries to catch it, but may not).
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'src', 'so101_ur5e_teleop'))
import joint_experiments as je                      # noqa: E402

RATE = 100.0
SETTLE = 2.0
F0, F1, DUR, FADE = 0.05, 0.5, 30.0, 3.0
# Leader joint swing [rad]: shoulder_pan, shoulder_lift, elbow, wrist_flex, wrist_roll
LEADER_AMP = np.array([0.09, 0.06, 0.0, 0.0, 0.0])
SMOKE_FACTOR = 0.3

DEFAULT = dict(DLS_DAMPING=0.05, NULL_SPACE_GAIN=0.5, scale=2.0,
               MAX_JOINT_VEL_RAD_S=0.5, TCP_CORRECTION_GAIN=3.0)
LEVELS = dict(DLS_DAMPING=(0.01, 0.05, 0.1, 0.2),
              NULL_SPACE_GAIN=(0.0, 0.25, 0.5, 1.0),
              scale=(0.5, 1.0, 1.5, 2.0),
              MAX_JOINT_VEL_RAD_S=(0.1, 0.2, 0.35, 0.5),
              TCP_CORRECTION_GAIN=(1.0, 2.0, 3.0, 4.0))
SHORT = dict(DLS_DAMPING='dls', NULL_SPACE_GAIN='null', scale='scale',
             MAX_JOINT_VEL_RAD_S='vmax', TCP_CORRECTION_GAIN='kp')

# Offline screen (simulated) and live abort (measured)
OK_SPEED, OK_ACCEL, OK_EXCURSION, OK_COND = 0.6, 2.05, 0.6, 40.0
ABORT_SPEED, ABORT_EXCURSION, ABORT_TCP_ERR = 0.8, 0.75, 0.15


def conditions():
    out = [('baseline', dict(DEFAULT))]
    for key, levels in LEVELS.items():
        out += [(f'{SHORT[key]}{v:g}', dict(DEFAULT, **{key: v}))
                for v in levels if v != DEFAULT[key]]
    return out


def leader_script(factor=1.0):
    wave = je.chirp(RATE, 1.0, F0, F1, DUR, FADE)
    hold = np.zeros(int(SETTLE * RATE))
    s = np.concatenate([hold, wave, hold])
    return np.outer(s, LEADER_AMP * factor)


class Capture:
    """Stands in for a publisher: keeps the last message, optionally forwards."""

    def __init__(self, real=None):
        self.real, self.data = real, None

    def publish(self, msg):
        self.data = list(msg.data)
        if self.real is not None:
            self.real.publish(msg)


class Harness:
    def __init__(self, live):
        from so101_ur5e_teleop import teleop_bridge as tb
        self.tb = tb
        self.b = tb.SO101UR5eTeleopBridge()
        self.b.get_logger().set_level(40)       # errors only
        self.cmd = Capture(self.b.command_pub if live else None)
        self.b.command_pub = self.cmd
        self.b.target_pub = Capture()
        self.b.actual_pub = Capture()
        self.b.diag_pub = Capture()

    def start(self, params, leader0, q):
        for k, v in params.items():
            if k != 'scale':
                assert hasattr(self.tb, k), k
                setattr(self.tb, k, v)
        self.b.scale = params['scale']
        self._feed(leader0, q)
        self.b.tare()
        self.b.last_q_dot = np.zeros(6)
        self.b.needs_reanchor = False
        self.b.streaming = True

    def _feed(self, leader, q):
        self.b.leader_positions = dict(zip(self.tb.SO101_ARM_JOINTS, map(float, leader)))
        self.b.ur5e_positions = dict(zip(self.tb.UR5E_JOINTS, map(float, q)))
        self.b.last_leader_time = self.b.get_clock().now()

    def tick(self, leader, q):
        """Returns command, target xyz, actual xyz, diagnostics."""
        self._feed(leader, q)
        self.b._stream_callback()
        diag = self.b.diag_pub.data
        nan = [math.nan] * 3
        ok = diag[3] == 0
        return (np.array(self.cmd.data), self.b.target_pub.data if ok else nan,
                self.b.actual_pub.data if ok else nan, diag)


def simulate(h, params, pose, factor=1.0):
    """Ideal robot: the joint velocity is executed one tick late."""
    script = leader_script(factor)
    q = pose.copy()
    h.start(params, script[0], q)
    prev = np.zeros(6)
    Q, U, T, A, D = [], [], [], [], []
    for leader in script:
        u, tgt, act, diag = h.tick(leader, q)
        q = q + prev / RATE
        prev = u
        Q.append(q), U.append(u), T.append(tgt), A.append(act), D.append(diag)
    Q, U, T, A, D = map(np.array, (Q, U, T, A, D))
    err = np.linalg.norm(T - A, axis=1)
    return dict(speed=np.abs(U).max(), accel=np.abs(np.diff(U, axis=0)).max() * RATE,
                excursion=np.abs(Q - pose).max(), cond=D[:, 0].max(),
                travel=np.ptp(A[~np.isnan(err)], axis=0).max(),
                err_mm=1000 * math.sqrt(np.nanmean(err ** 2)),
                vclamp=100 * np.mean(D[:, 4] > 0), refused=int(np.sum(D[:, 3] != 0)),
                per_joint=np.abs(Q - pose).max(axis=0))


def screen(r):
    bad = []
    if r['speed'] > OK_SPEED:
        bad.append('speed')
    if r['accel'] > OK_ACCEL:
        bad.append('accel')
    if r['excursion'] > OK_EXCURSION:
        bad.append('excursion')
    if r['cond'] > OK_COND:
        bad.append('near-singular')
    if r['refused']:
        bad.append('bridge refused to move')
    return bad


def dry_run(h, pose):
    print('SIMULATED with an ideal robot. These are checks, not experimental data.')
    print(f"{'condition':10s} {'speed':>6s} {'accel':>6s} {'joint':>6s} {'TCP':>5s} "
          f"{'cond':>5s} {'err':>6s} {'clamped':>7s}")
    print(f"{'':10s} {'rad/s':>6s} {'rad/s2':>6s} {'rad':>6s} {'cm':>5s} "
          f"{'':>5s} {'mm':>6s} {'%':>7s}")
    failed = []
    for name, p in conditions():
        r = simulate(h, p, pose)
        bad = screen(r)
        failed += [name] if bad else []
        print(f"{name:10s} {r['speed']:6.2f} {r['accel']:6.2f} {r['excursion']:6.2f} "
              f"{100 * r['travel']:5.1f} {r['cond']:5.1f} {r['err_mm']:6.1f} "
              f"{r['vclamp']:7.1f}  {'FAIL: ' + ', '.join(bad) if bad else 'ok'}")
    base = simulate(h, DEFAULT, pose)
    print('baseline largest move per joint (deg):',
          dict(zip((j.replace('_joint', '') for j in je.JOINTS),
                   np.degrees(base['per_joint']).round(1).tolist())))
    n = len(conditions())
    print(f'{n} conditions x 3 repeats = {3 * n} runs, '
          f'{3 * n * (DUR + 2 * SETTLE) / 60:.0f} min of motion plus returns. '
          f'Failed screen: {failed or "none"}')


def execute(rclpy, rig, h, name, params, pose, factor, out):
    script = leader_script(factor)
    path = os.path.join(out, name + '.npz')
    je.go_to(rig, pose)
    if rig.speed is not None and rig.speed < 99.0:
        raise RuntimeError(f'speed scaling is {rig.speed:.0f}%; set 100% and check External Control')
    rig.activate(je.CONTROLLERS['fvel'])
    rig.spin_for(0.5)
    h.start(params, script[0], rig.q)
    state = dict(k=0, error=None)
    log = []

    def tick():
        k = state['k']
        if state['error'] or k >= len(script):
            return
        now = time.monotonic()
        if now - rig.last_rx > je.STALE:
            state['error'] = '/joint_states stale'
        elif np.abs(rig.qd).max() > ABORT_SPEED:
            state['error'] = 'joint speed limit exceeded'
        elif np.abs(rig.q - pose).max() > ABORT_EXCURSION:
            state['error'] = 'a joint moved too far from the start pose'
        elif rig.speed is not None and rig.speed < 99.0:
            state['error'] = f'speed scaling dropped to {rig.speed:.0f}%'
        elif rig.warning:
            state['error'] = rig.warning
        if state['error']:
            h.b.publish_zero_velocity()
            return
        state['k'] += 1
        u, tgt, act, diag = h.tick(script[k], rig.q)
        log.append((now, rig.get_clock().now().nanoseconds * 1e-9, *script[k], *u,
                    *tgt, *act, *diag))
        if diag[3] != 0:
            state['error'] = f'bridge refused to move (status {diag[3]:g})'
        elif np.linalg.norm(np.subtract(tgt, act)) > ABORT_TCP_ERR:
            state['error'] = 'tool is not following its target'

    rig.log, rig.warning = [], None
    timer = rig.create_timer(1.0 / RATE, tick)
    try:
        while rclpy.ok() and state['k'] < len(script) and not state['error']:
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
        if state['error'] or state['k'] < len(script):
            path = path[:-4] + f'.ABORTED_{int(time.time())}.npz'
        meta = dict(name=name, params=params, factor=factor, pose=list(pose), rate=RATE,
                    error=state['error'], date=time.strftime('%F %T'),
                    joint_states_columns='stamp, rx_monotonic, q[6], qd[6], effort[6]',
                    command_columns='tick_monotonic, ros_time, leader[5], qdot_cmd[6], '
                                    'target_xyz[3], actual_xyz[3], cond, sing_scale, '
                                    'qdot_norm, status, n_vel_clamped, n_slew_clamped')
        np.savez_compressed(path, joint_states=js, commands=np.array(log),
                            meta=json.dumps(meta))
    if state['error']:
        raise RuntimeError(state['error'])
    print('   saved.')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--live', action='store_true', help='MOVE THE ROBOT')
    ap.add_argument('--smoke', action='store_true', help='baseline only, 30%% size')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()

    with open(os.path.join(HERE, 'pose.json')) as f:
        saved = json.load(f)
    pose = np.array([saved[j] for j in je.JOINTS])

    if not args.live:
        # Private ROS domain so the simulation cannot reach a running robot.
        os.environ['ROS_DOMAIN_ID'] = str(random.randint(150, 230))
        os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    import rclpy
    rclpy.init()
    h = Harness(args.live)
    if not args.live:
        dry_run(h, pose)
        rclpy.shutdown()
        return

    from rcl_interfaces.msg import Log
    _, Rig = je.make_node()
    rig = Rig()
    rig.warning = None

    def rosout(m):
        if 'C1' in m.msg and 'ErrorCodeMessage' in m.msg or 'protective stop' in m.msg.lower():
            rig.warning = 'robot controller warning: ' + m.msg

    rig.create_subscription(Log, '/rosout', rosout, 100)
    try:
        rig.spin_for(2.0)
        if rig.q is None:
            sys.exit('no /joint_states: is the UR driver running?')
        if rig.count_publishers(h.tb.LEADER_JOINT_STATES_TOPIC):
            sys.exit('a leader node is running: stop it first')
        if rig.count_publishers(h.tb.VELOCITY_COMMAND_TOPIC) > 2:
            sys.exit('something else is publishing velocity commands: stop it first')

        factor = SMOKE_FACTOR if args.smoke else 1.0
        conds = [('baseline', dict(DEFAULT))] if args.smoke else conditions()
        for name, p in conds:
            bad = screen(simulate_offline(h, p, pose, factor))
            if bad:
                sys.exit(f'{name} fails the offline screen: {bad}')

        runs = []
        rng = random.Random(args.seed)
        for rep in range(1, (1 if args.smoke else args.repeats) + 1):
            block = list(conds)
            rng.shuffle(block)
            tag = 'e3smoke' if args.smoke else 'e3'
            runs += [(f'{tag}_{n}_rep{rep:02d}', p) for n, p in block]
        out = os.path.join(HERE, 'data_e3')
        os.makedirs(out, exist_ok=True)
        todo = [r for r in runs if not os.path.exists(os.path.join(out, r[0] + '.npz'))]
        print(f'{len(todo)} of {len(runs)} runs to do.')
        if not todo:
            return
        input('Clear the workspace, hand on the e-stop. Enter to MOVE, Ctrl+C to quit: ')
        for i, (name, p) in enumerate(todo, 1):
            print(f'[{i}/{len(todo)}] {name}', flush=True)
            execute(rclpy, rig, h, name, p, pose, factor, out)
            rig.spin_for(1.0)
        je.go_to(rig, pose)
        print('Done. BACK UP the data folder:', out)
    except KeyboardInterrupt:
        print('\nstopped.')
    except RuntimeError as exc:
        print('ABORTED:', exc)
        sys.exit(1)
    finally:
        if rclpy.ok():
            try:
                rig.activate(je.SAFE)
            except Exception as exc:
                print('could not restore the trajectory controller:', exc)
            rclpy.shutdown()


def simulate_offline(h, params, pose, factor):
    """Screen inside a live session: detach the real command publisher first."""
    real, h.cmd.real = h.cmd.real, None
    try:
        return simulate(h, params, pose, factor)
    finally:
        h.cmd.real = real


if __name__ == '__main__':
    main()
