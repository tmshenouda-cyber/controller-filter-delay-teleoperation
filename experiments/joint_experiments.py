#!/usr/bin/env python3
"""Joint-space experiments on the UR5e (E1, E2, E1b). No leader hardware needed.

  smoke  small, short motion in all six controller/filter conditions
  e1     {trajectory, forward position, forward velocity} x {filter on, off}
  e2     forward velocity: filter natural frequency x damping ratio, input
         bandwidth x natural frequency, and tracking gain kp
  e1b    trajectory controller, command-rate sweep
  e1d    the whole sweep, 20 to 500 Hz, in one session (wrist 1, filter off)
  e1c    e1b extended to 250 and 500 Hz (wrist 1, filter off)
  horizon  trajectory controller, time horizon of 1, 2, 4, 8 command cycles
         (wrist 1 only, filter off)

DRY RUN IS THE DEFAULT: it only prints the plan and plots the command.
Nothing is sent to the robot without --live.

  python3 joint_experiments.py smoke              # dry run
  python3 joint_experiments.py --save-pose        # record the current pose
  python3 joint_experiments.py smoke --live       # moves the robot

The arm oscillates one joint at a time about the saved pose. In --live mode it
returns to that pose before every run, slowly, and asks first if the move is
more than a few degrees. It does NOT check for collisions; clear the space
around every joint. `--home --live` only moves to the saved pose.
"""
import argparse
import itertools
import json
import math
import os
import random
import socket
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
CONTROLLERS = {'traj': 'scaled_joint_trajectory_controller',
               'fpos': 'forward_position_controller',
               'fvel': 'forward_velocity_controller'}
SAFE = CONTROLLERS['traj']

KP = 4.0              # 1/s, Eq. (9) of the paper
MAX_CMD_VEL = 1.0     # rad/s, clamp on velocity commands
ABORT_VEL = 1.5       # rad/s, measured
ABORT_TRACK = 0.25    # rad, |reference - measured| on the moving joint
ABORT_HOLD = 0.08     # rad, drift of a joint that should be still
STALE = 0.1           # s without /joint_states
POSE_TOL = 0.02       # rad, how close to the saved pose a run must start
SETTLE = 2.0          # s of hold before and after each joint
RETURN_SPEED = 0.15   # rad/s, used to return to the saved pose
ASK_ABOVE = 0.10      # rad, confirm before returning from farther than this


# ---------------------------------------------------------------- command signal

def chirp(rate, amp, f0, f1, dur, fade=3.0):
    """Linear swept sine, faded in and out so it starts and ends at rest."""
    t = np.arange(int(round(dur * rate))) / rate
    phase = 2 * math.pi * (f0 * t + 0.5 * (f1 - f0) / dur * t * t)
    w = np.ones_like(t)
    edge = np.minimum(t, t[-1] - t)
    m = edge < fade
    w[m] = 0.5 - 0.5 * np.cos(math.pi * edge[m] / fade)
    return amp * w * np.sin(phase)


def build_reference(run):
    """Offsets from the start pose, shape (ticks, 6), and the active joint."""
    rate = run['rate']
    hold = int(SETTLE * rate)
    one = chirp(rate, run['amp'], run['f0'], run['f1'], run['dur'])
    refs, active = [], []
    for j in run['joints']:
        seg = np.zeros((hold + len(one) + hold, 6))
        seg[hold:hold + len(one), j] = one
        refs.append(seg)
        active.append(np.full(len(seg), j))
    return np.vstack(refs), np.concatenate(active)


class Prefilter:
    """Same semi-implicit Euler spring-damper as teleop_bridge.py. With the
    filter off the input passes through and velocity is a backward difference."""

    def __init__(self, on, fn, zeta, rate):
        self.on, self.wn, self.zeta, self.dt = on, 2 * math.pi * fn, zeta, 1.0 / rate
        self.x = np.zeros(6)
        self.v = np.zeros(6)

    def step(self, raw):
        if self.on:
            a = self.wn ** 2 * (raw - self.x) - 2 * self.zeta * self.wn * self.v
            self.v = self.v + a * self.dt
            self.x = self.x + self.v * self.dt
        else:
            self.v = (raw - self.x) / self.dt
            self.x = raw.copy()
        return self.x, self.v


# ---------------------------------------------------------------------- plans

def make_runs(plan, seed, repeats):
    base = dict(rate=100.0, amp=0.10, f0=0.05, f1=1.0, dur=30.0,
                fn=1.5, zeta=1.0, controller='fvel', filter=True, kp=KP)
    if plan == 'smoke':
        cells = [dict(controller=c, filter=f, joints=[0], amp=0.03, dur=12.0)
                 for c in CONTROLLERS for f in (True, False)]
        n = 1
    elif plan == 'e1':
        cells = [dict(controller=c, filter=f, joints=list(range(6)))
                 for c in CONTROLLERS for f in (True, False)]
        n = 10
    elif plan == 'e2':
        cells = [dict(fn=fn, zeta=z, joints=[0, 3])
                 for fn, z in itertools.product((1.0, 1.5, 2.0, 3.0), (0.7, 1.0, 1.4))]
        # Input bandwidth. Smaller amplitude keeps the 2 Hz sweep inside the
        # velocity clamp; all three bandwidths share it so they are comparable.
        cells += [dict(fn=fn, f1=f1, amp=0.06, joints=[0, 3])
                  for fn, f1 in itertools.product((1.0, 1.5, 2.0, 3.0), (0.5, 1.0, 2.0))]
        # Tracking gain; kp = 4 is already in the first grid.
        cells += [dict(kp=kp, joints=[0, 3]) for kp in (1.0, 2.0, 8.0)]
        n = 5
    elif plan == 'e2kp':
        # Tracking gain at the other two filter frequencies (kp = 4 is already
        # in the e2 grid at fn = 1 and 3 Hz).
        cells = [dict(fn=fn, kp=kp, joints=[0, 3])
                 for fn, kp in itertools.product((1.0, 3.0), (1.0, 2.0, 8.0))]
        n = 5
    elif plan == 'e1c':
        # Higher command rates, same cell as e1b. 125 Hz repeats the top e1b
        # rate in the same session as an anchor against drift.
        cells = [dict(controller='traj', filter=False, rate=r, joints=[3])
                 for r in (125.0, 250.0, 500.0)]
        n = 5
    elif plan == 'e1d':
        # The whole command-rate sweep in one session, so no point is pooled
        # across sessions. Same cell as e1b and e1c.
        cells = [dict(controller='traj', filter=False, rate=r, joints=[3])
                 for r in (20.0, 30.0, 50.0, 80.0, 100.0, 125.0, 250.0, 500.0)]
        n = 5
    elif plan == 'horizon':
        # time_from_start of each one-point goal, in command cycles (1 = E1, E1b).
        cells = [dict(controller='traj', filter=False, horizon=h, joints=[3])
                 for h in (1, 2, 4, 8)]
        n = 5
    else:  # e1b
        cells = [dict(controller='traj', filter=False, rate=r, joints=[0, 3])
                 for r in (20.0, 30.0, 50.0, 80.0, 100.0, 125.0)]
        n = 5
    n = repeats or n
    rng = random.Random(seed)
    runs = []
    # Randomized complete blocks: every condition once per repeat, shuffled, so
    # slow drift (temperature, etc.) is not confounded with condition.
    for rep in range(1, n + 1):
        block = [dict(base, **c) for c in cells]
        if plan != 'smoke':
            rng.shuffle(block)
        for r in block:
            r['rep'] = rep
            r['name'] = (f"{plan}_{r['controller']}_filt{int(r['filter'])}"
                         f"_fn{r['fn']:g}_z{r['zeta']:g}_r{r['rate']:g}")
            if plan in ('e2', 'e2kp'):
                r['name'] += f"_bw{r['f1']:g}_a{r['amp']:g}_kp{r['kp']:g}"
            if plan == 'horizon':
                r['name'] += f"_h{r['horizon']}"
            r['name'] += f'_rep{rep:02d}'
            runs.append(r)
    return runs


def run_seconds(r):
    return len(r['joints']) * (r['dur'] + 2 * SETTLE)


def dry_run(plan, runs, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    total = sum(run_seconds(r) for r in runs)
    print(f'{plan}: {len(runs)} runs, {total / 60:.0f} min of motion (plus pauses)')
    for r in runs[:8]:
        print('  ', r['name'])
    if len(runs) > 8:
        print(f'   ... {len(runs) - 8} more')

    worst_v = worst_a = 0.0
    for r in runs:
        ref, _ = build_reference(r)
        pf = Prefilter(r['filter'], r['fn'], r['zeta'], r['rate'])
        filt = np.array([pf.step(x)[0] for x in ref])
        v = np.diff(filt, axis=0) * r['rate']
        worst_v = max(worst_v, np.abs(v).max())
        worst_a = max(worst_a, np.abs(np.diff(v, axis=0)).max() * r['rate'])
    print(f'peak commanded speed {worst_v:.2f} rad/s (clamp {MAX_CMD_VEL}), '
          f'peak acceleration {worst_a:.1f} rad/s^2, amplitude '
          f"{max(r['amp'] for r in runs):.2f} rad = "
          f"{math.degrees(max(r['amp'] for r in runs)):.1f} deg each way")

    r = runs[0]
    ref, _ = build_reference(r)
    pf = Prefilter(r['filter'], r['fn'], r['zeta'], r['rate'])
    filt = np.array([pf.step(x)[0] for x in ref])
    j = r['joints'][0]
    n = int((r['dur'] + 2 * SETTLE) * r['rate'])
    t = np.arange(n) / r['rate']
    plt.figure(figsize=(11, 4))
    plt.plot(t, ref[:n, j], label='input')
    plt.plot(t, filt[:n, j], label=f"after filter ({'on' if r['filter'] else 'off'})")
    plt.xlabel('s'); plt.ylabel('offset from start pose [rad]')
    plt.title(r['name']); plt.legend(); plt.tight_layout()
    os.makedirs(out, exist_ok=True)
    png = os.path.join(out, f'dryrun_{plan}.png')
    plt.savefig(png, dpi=110)
    print('plot:', png)


# ----------------------------------------------------------------------- robot

def check_pose(q):
    bad = []
    if abs(math.sin(q[2])) < 0.3:
        bad.append('elbow is nearly straight (want at least ~20 deg of bend)')
    if abs(math.sin(q[4])) < 0.3:
        bad.append('wrist_2 is near 0/180 deg (wrist singularity)')
    return bad


def make_node():
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64, Float64MultiArray
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from controller_manager_msgs.srv import ListControllers, SwitchController

    class Rig(Node):
        def __init__(self):
            super().__init__('joint_experiments')
            self.q = None
            self.qd = None
            self.last_rx = 0.0
            self.speed = None
            self.log = None
            self.create_subscription(JointState, '/joint_states', self._js, 500)
            self.create_subscription(
                Float64, '/speed_scaling_state_broadcaster/speed_scaling',
                lambda m: setattr(self, 'speed', m.data), 10)
            self.pub_traj = self.create_publisher(
                JointTrajectory, f'/{SAFE}/joint_trajectory', 10)
            self.pub_arr = {k: self.create_publisher(
                Float64MultiArray, f'/{CONTROLLERS[k]}/commands', 10)
                for k in ('fpos', 'fvel')}
            self.cli_list = self.create_client(
                ListControllers, '/controller_manager/list_controllers')
            self.cli_switch = self.create_client(
                SwitchController, '/controller_manager/switch_controller')

        def _js(self, m):
            idx = {n: i for i, n in enumerate(m.name)}
            if not all(j in idx for j in JOINTS):
                return
            order = [idx[j] for j in JOINTS]
            self.q = np.array([m.position[i] for i in order])
            self.qd = np.array([m.velocity[i] for i in order])
            self.last_rx = time.monotonic()
            if self.log is not None:
                eff = [m.effort[i] if m.effort else float('nan') for i in order]
                stamp = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
                self.log.append((stamp, self.last_rx, *self.q, *self.qd, *eff))

        def spin_for(self, seconds):
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                rclpy.spin_once(self, timeout_sec=0.01)

        def call(self, cli, req):
            if not cli.wait_for_service(timeout_sec=5.0):
                raise RuntimeError(f'service {cli.srv_name} unavailable')
            fut = cli.call_async(req)
            rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
            if fut.result() is None:
                raise RuntimeError(f'no reply from {cli.srv_name}')
            return fut.result()

        def states(self):
            res = self.call(self.cli_list, ListControllers.Request())
            return {c.name: c.state for c in res.controller}

        def activate(self, want):
            st = self.states()
            if want not in st:
                raise RuntimeError(f'{want} is not loaded; loaded: {sorted(st)}')
            if st[want] != 'active':
                req = SwitchController.Request()
                req.activate_controllers = [want]
                req.deactivate_controllers = [
                    c for c in CONTROLLERS.values() if c != want and st.get(c) == 'active']
                req.strictness = SwitchController.Request.STRICT
                self.call(self.cli_switch, req)
            if self.states().get(want) != 'active':
                raise RuntimeError(f'could not activate {want}')

        def send(self, kind, values, dt):
            if kind == 'traj':
                msg = JointTrajectory()
                msg.joint_names = list(JOINTS)
                pt = JointTrajectoryPoint()
                pt.positions = [float(v) for v in values]
                pt.time_from_start.nanosec = int(round(dt * 1e9))
                msg.points = [pt]
                self.pub_traj.publish(msg)
            else:
                msg = Float64MultiArray()
                msg.data = [float(v) for v in values]
                self.pub_arr[kind].publish(msg)

        def stop(self, kind):
            """Zero velocity, or hold the present position."""
            if kind == 'fvel':
                for _ in range(10):
                    self.send('fvel', np.zeros(6), 0.01)
                    self.spin_for(0.01)
            elif self.q is not None:
                self.send(kind, self.q, 0.2)
                self.spin_for(0.2)

    return rclpy, Rig


def go_to(rig, pose):
    """Return to the saved pose on a straight joint-space path, slowly."""
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    rig.spin_for(0.5)
    if rig.q is None or time.monotonic() - rig.last_rx > STALE:
        raise RuntimeError('no fresh /joint_states')
    delta = pose - rig.q
    far = np.abs(delta).max()
    if far <= POSE_TOL / 4:
        return
    if rig.speed is not None and rig.speed < 99.0:
        raise RuntimeError(f'speed scaling is {rig.speed:.0f}%; set the slider to 100% '
                           'and check External Control is running')
    if far > ASK_ABOVE:
        print('The arm is away from the saved pose. It will move by (deg):')
        for name, d in zip(JOINTS, np.degrees(delta)):
            print(f'   {name:20s} {d:+7.1f}')
        input('Check the path is clear. Enter to MOVE, Ctrl+C to quit: ')
    rig.activate(SAFE)
    duration = max(2.0, float(far) / RETURN_SPEED)
    msg = JointTrajectory()
    msg.joint_names = list(JOINTS)
    pt = JointTrajectoryPoint()
    pt.positions = [float(v) for v in pose]
    pt.velocities = [0.0] * 6
    pt.time_from_start.sec = int(duration)
    pt.time_from_start.nanosec = int((duration % 1) * 1e9)
    msg.points = [pt]
    rig.spin_for(0.3)
    rig.pub_traj.publish(msg)
    try:
        rig.spin_for(duration + 1.0)
    except KeyboardInterrupt:
        rig.stop('traj')
        raise
    if np.abs(rig.q - pose).max() > POSE_TOL:
        raise RuntimeError('did not reach the saved pose (is External Control running?)')


def execute(rclpy, rig, run, pose, out):
    path = os.path.join(out, run['name'] + '.npz')
    ref, active = build_reference(run)
    kind, dt = run['controller'], 1.0 / run['rate']

    rig.spin_for(0.5)
    if rig.q is None or time.monotonic() - rig.last_rx > STALE:
        raise RuntimeError('no fresh /joint_states')
    go_to(rig, pose)
    if rig.speed is not None and rig.speed < 99.0:
        raise RuntimeError(f'speed scaling is {rig.speed:.0f}%; set the slider to 100% '
                           'and check External Control is running')
    rig.activate(CONTROLLERS[kind])

    pf = Prefilter(run['filter'], run['fn'], run['zeta'], run['rate'])
    cmd_log = []
    state = {'k': 0, 'error': None}

    def tick():
        k = state['k']
        if state['error'] or k >= len(ref):
            return
        state['k'] += 1
        now = time.monotonic()
        offset, vel = pf.step(ref[k])
        target = pose + offset
        j = active[k]
        drift = np.abs(rig.q - pose)
        drift[j] = 0.0
        if now - rig.last_rx > STALE:
            state['error'] = '/joint_states stale'
        elif np.abs(rig.qd).max() > ABORT_VEL:
            state['error'] = 'joint speed limit exceeded'
        elif abs(target[j] - rig.q[j]) > ABORT_TRACK:
            state['error'] = f'{JOINTS[j]} not following (is External Control running?)'
        elif drift.max() > ABORT_HOLD:
            state['error'] = 'a joint that should be still has moved'
        elif rig.speed is not None and rig.speed < 99.0:
            state['error'] = f'speed scaling dropped to {rig.speed:.0f}%'
        if state['error']:
            return
        if kind == 'fvel':
            u = np.clip(vel + run['kp'] * (target - rig.q), -MAX_CMD_VEL, MAX_CMD_VEL)
        else:
            u = target
        rig.send(kind, u, dt * run.get('horizon', 1))
        cmd_log.append((now, rig.get_clock().now().nanoseconds * 1e-9, j,
                        *ref[k], *offset, *vel, *u))

    rig.log = []
    timer = rig.create_timer(dt, tick)
    try:
        while rclpy.ok() and state['k'] < len(ref) and not state['error']:
            rclpy.spin_once(rig, timeout_sec=0.02)
            if time.monotonic() - rig.last_rx > STALE:
                state['error'] = '/joint_states stale'
    except KeyboardInterrupt:
        state['error'] = 'stopped by user'
        raise
    finally:
        rig.destroy_timer(timer)
        if rclpy.ok():
            rig.stop(kind)
        js, rig.log = np.array(rig.log), None
        # Aborted runs are kept under another name, so they are never mistaken
        # for good data and the condition is repeated next time.
        if state['error'] or state['k'] < len(ref):
            path = path[:-4] + f'.ABORTED_{int(time.time())}.npz'
        meta = dict(run, pose=list(pose), host=socket.gethostname(),
                    error=state['error'], date=time.strftime('%F %T'),
                    speed_scaling=rig.speed,
                    joint_states_columns='stamp, rx_monotonic, q[6], qd[6], effort[6]',
                    command_columns='tick_monotonic, ros_time, joint, input[6], '
                                    'filtered[6], filtered_vel[6], command[6]')
        np.savez_compressed(path, joint_states=js, commands=np.array(cmd_log),
                            meta=json.dumps(meta))

    if state['error']:
        raise RuntimeError(state['error'])
    c = np.array(cmd_log)
    period = np.diff(c[:, 0]) * 1000
    hz = (len(js) - 1) / (js[-1, 1] - js[0, 1])
    print(f'   saved. joint_states {hz:.0f} Hz; loop period '
          f'{period.mean():.2f} +/- {period.std():.2f} ms, max {period.max():.1f} ms')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('plan', nargs='?', choices=['smoke', 'e1', 'e2', 'e2kp', 'e1b', 'e1c', 'e1d', 'horizon'])
    ap.add_argument('--live', action='store_true', help='MOVE THE ROBOT')
    ap.add_argument('--save-pose', action='store_true',
                    help='record the current joint angles as the start pose')
    ap.add_argument('--home', action='store_true',
                    help='with --live: move to the saved pose and exit')
    ap.add_argument('--skip', action='append', default=[], metavar='CONDITION',
                    help='leave out a condition, e.g. traj_filt0')
    ap.add_argument('--only', metavar='CONDITION',
                    help='run just one condition, e.g. traj_filt0')
    ap.add_argument('--amp', type=float,
                    help='swing in rad each way (0.01-0.10); data goes to its own folder')
    ap.add_argument('--joints', nargs='+', choices=JOINTS, metavar='JOINT',
                    help='sweep only these joints; data goes to its own folder')
    ap.add_argument('--rest-shoulder', metavar='CONDITION',
                    help="do not sweep the shoulder in this condition (e.g. traj_filt0), or 'all'")
    ap.add_argument('--step', action='store_true', help='press Enter before every run')
    ap.add_argument('--repeats', type=int, help='override the number of repeats')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out')
    ap.add_argument('--pose-file', default=os.path.join(HERE, 'pose.json'))
    args = ap.parse_args()
    if args.amp is not None and not 0.01 <= args.amp <= 0.10:
        ap.error('--amp must be between 0.01 and 0.10 rad')
    # A different swing is a different experiment: never mix it into one folder,
    # because run names do not record the amplitude.
    if args.out is None:
        folder = 'data' if args.amp is None else f'data_amp{args.amp:g}'
        if args.joints:
            folder += '_' + '_'.join(j.replace('_joint', '') for j in args.joints)
        args.out = os.path.join(HERE, folder)
    if args.plan == 'horizon' and args.joints != ['wrist_1_joint']:
        ap.error('horizon runs unfiltered: use --joints wrist_1_joint')
    if args.home and not args.live:
        ap.error('--home moves the robot, so it also needs --live')
    if not args.plan and not args.save_pose and not args.home:
        ap.error('give a plan, --save-pose or --home')

    if args.plan:
        runs = make_runs(args.plan, args.seed, args.repeats)
        if args.amp is not None:
            for r in runs:
                r['amp'] = args.amp
        if args.joints:
            for r in runs:
                r['joints'] = [JOINTS.index(j) for j in args.joints]
        if args.only:
            runs = [r for r in runs if r['name'].startswith(f'{args.plan}_{args.only}_')]
            if not runs:
                ap.error(f'--only {args.only}: no such condition in {args.plan}')
        if args.rest_shoulder:
            tag = (f'{args.plan}_' if args.rest_shoulder == 'all'
                   else f'{args.plan}_{args.rest_shoulder}_')
            if not any(r['name'].startswith(tag) for r in runs):
                ap.error(f'--rest-shoulder {args.rest_shoulder}: no such condition')
            for r in runs:
                if r['name'].startswith(tag):
                    r['joints'] = [j for j in r['joints'] if j != 1]
        for s in args.skip:
            tag = f'{args.plan}_{s}_'
            if not any(r['name'].startswith(tag) for r in runs):
                ap.error(f'--skip {s}: no such condition in {args.plan}')
            runs = [r for r in runs if not r['name'].startswith(tag)]
        if not args.live and not args.save_pose:
            dry_run(args.plan, runs, args.out)
            return

    rclpy, Rig = make_node()
    rclpy.init()
    rig = Rig()
    try:
        rig.spin_for(2.0)
        if rig.q is None:
            sys.exit('no /joint_states: is the UR driver running?')

        if args.save_pose:
            for msg in check_pose(rig.q):
                sys.exit(f'not saved: {msg}')
            with open(args.pose_file, 'w') as f:
                json.dump(dict(zip(JOINTS, rig.q.tolist())), f, indent=2)
            print('saved start pose (deg):', np.degrees(rig.q).round(1).tolist())
            return

        if not os.path.exists(args.pose_file):
            sys.exit('no saved pose: run with --save-pose first')
        with open(args.pose_file) as f:
            saved = json.load(f)
        pose = np.array([saved[j] for j in JOINTS])
        if check_pose(pose):
            sys.exit('saved pose is unsuitable: ' + '; '.join(check_pose(pose)))

        if args.home:
            go_to(rig, pose)
            print('At the saved pose.')
            return

        os.makedirs(args.out, exist_ok=True)
        todo = [r for r in runs
                if not os.path.exists(os.path.join(args.out, r['name'] + '.npz'))]
        mins = sum(run_seconds(r) for r in todo) / 60
        print(f'{len(todo)} of {len(runs)} runs to do, about {mins:.0f} min.')
        if not todo:
            return
        input('Clear the workspace, hand on the e-stop. Enter to MOVE, Ctrl+C to quit: ')
        for i, r in enumerate(todo, 1):
            if args.step:
                input(f'Enter for {r["name"]}: ')
            print(f'[{i}/{len(todo)}] {r["name"]}', flush=True)
            execute(rclpy, rig, r, pose, args.out)
            rig.spin_for(2.0)
        print('Done. BACK UP the data folder:', args.out)
    except KeyboardInterrupt:
        print('\nstopped.')
    except RuntimeError as exc:
        print('ABORTED:', exc)
        sys.exit(1)
    finally:
        if rclpy.ok():
            try:
                if args.live:
                    rig.activate(SAFE)
            except Exception as exc:
                print('could not restore the trajectory controller:', exc)
            rig.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
