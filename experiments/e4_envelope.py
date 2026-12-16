#!/usr/bin/env python3
"""E4: retargeting range with the real SO-101 in the loop.

You drive the SO-101; the unmodified control tick of teleop_bridge.py drives the
UR5e (or the mock one). One free-motion recording of 3 minutes per run; size, speed and direction
are measured from the recording afterwards.

  python3 e4_envelope.py --rehearse    # mock UR5e only; refuses a real driver
  python3 e4_envelope.py --live        # REAL robot
  ... --pipeline position              # bridge's position pipeline (trajectory
                                       # controller); prefilter always ON
  ... --pipeline position-integrated   # same, but each goal builds on the previous
                                       # goal, at most MAX_LEAD ahead of the arm
  ... --pipeline forward-position      # the integrated goal, sent to the forward
                                       # position controller (no replanning)

Do NOT run teleop.launch.py or sim.launch.py with this. It needs only a UR
driver (real or mock) and so101_leader_publisher.

On the REAL robot the run stops if: the tool goes more than 45 cm from the start, the elbow straightens past 20 deg,, below 20 cm
height or within 18 cm of the base column, a joint moves
too far or too fast, the tool falls behind its target, the leader signal stalls
or jumps, or the bridge refuses to move. No collision checking.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

import e3_sensitivity as e3
import joint_experiments as je

HERE = os.path.dirname(os.path.abspath(__file__))
SCALE = 1.5                       # below the bridge default of 2.0
TRIAL = 180.0
BOX = 0.45                        # m, tool distance from start that stops a trial
MIN_HEIGHT = 0.20                 # m, tool above the base
MIN_RADIUS = 0.18                 # m, tool from the base column
MAX_JOINT_CHANGE = 1.8            # rad from the start pose
MIN_ELBOW = math.radians(20)      # bend; straighter than this stops the trial
LEADER_STALE = 0.2                # s
LEADER_JUMP = math.radians(8.0)   # per control tick
MAX_LEAD = 0.05                   # rad, position-integrated: goal ahead of measured joint


def processes():
    return subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout


def check_target(live):
    ps = processes()
    mock = 'use_mock_hardware:=true' in ps
    real = any('ur_control.launch' in l and 'use_mock_hardware:=true' not in l
               for l in ps.splitlines())
    if live and (mock or not real):
        sys.exit('--live needs the real UR driver only (close the mock one)')
    if not live and (real or not mock):
        sys.exit('--rehearse needs a mock UR driver only (close the real one)')


def forward_rotation(q):
    """Rotation making SO-101 forward = the way the UR forearm points."""
    from so101_ur5e_teleop.config.IK import UR5E_DH_TABLE, _dh
    T, p = np.eye(4), []
    for qi, (a, d, alpha) in zip(q, UR5E_DH_TABLE):
        T = T @ _dh(qi, d, a, alpha)
        p.append(T[:3, 3].copy())
    f = p[2] - p[1]
    if np.hypot(f[0], f[1]) < 0.1:
        sys.exit('forearm is too close to vertical in pose_e4.json to define "forward"')
    return math.pi + math.atan2(f[1], f[0])


def trials(repeats, sine=None, axis='forward'):
    stamp = time.strftime('%H%M%S')        # every run is a new recording
    if not sine:
        return [dict(rep=r, name=f'e4_free_{stamp}_{r:02d}') for r in range(1, repeats + 1)]
    return [dict(rep=r, freq=f, axis=axis, name=f'e4_sine_{axis}_{f:g}Hz_{stamp}_{r:02d}')
            for f in sine for r in range(1, repeats + 1)]


class TrajCapture:
    """Position pipelines: log the joint position goal, then forward it.

    With `bridge` given (position-integrated) the bridge's goal, measured q +
    qdot*dt, is replaced by previous goal + qdot*dt, kept within MAX_LEAD of the
    measured q. The bridge itself is not modified.
    """

    def __init__(self, real, cmd, bridge=None, joints=None, array=False):
        self.real, self.cmd, self.bridge, self.joints = real, cmd, bridge, joints
        self.array = array             # forward controller: send a bare array
        self.reset()

    def reset(self):
        self.goal, self.n, self.n_limited = None, 0, 0

    def publish(self, msg):
        pt = msg.points[0]
        if self.bridge is not None:
            q = np.array([self.bridge.ur5e_positions[j] for j in self.joints])
            step = np.array(pt.positions) - q               # qdot*dt from the bridge
            want = (q if self.goal is None else self.goal) + step
            self.goal = np.clip(want, q - MAX_LEAD, q + MAX_LEAD)
            self.n += 1
            self.n_limited += int(np.any(self.goal != want))
            pt.positions = self.goal.tolist()
        self.cmd.data = list(pt.positions)
        if self.array:
            from std_msgs.msg import Float64MultiArray
            msg = Float64MultiArray(data=[float(v) for v in pt.positions])
        self.real.publish(msg)


def run_trial(rclpy, rig, h, trial, pose, out):
    from so101_ur5e_teleop.config.IK import ur5e_fk
    joints = h.tb.SO101_ARM_JOINTS
    p_start = ur5e_fk(pose)[:3, 3]

    rig.spin_for(0.5)
    if rig.leader is None or time.monotonic() - rig.leader_rx > LEADER_STALE:
        raise RuntimeError('no fresh SO-101 data: is so101_leader_publisher running and powered?')
    kind = {'velocity': 'fvel', 'forward-position': 'fpos'}.get(h.mode, 'traj')
    rig.activate(je.CONTROLLERS[kind])
    q_leader = np.array([rig.leader[j] for j in joints])
    h.start(dict(e3.DEFAULT, scale=SCALE), q_leader, rig.q)
    tip0 = h.b.leader_T0[:3, 3].copy()
    if kind != 'fvel':
        h.b.traj_pub.reset()
    state = dict(error=None, last=q_leader, beat=-1, done=False)
    log = []
    t0 = time.monotonic()

    def tick():
        if state['error'] or state['done']:
            return
        now = time.monotonic()
        t = now - t0
        q_leader = np.array([rig.leader[j] for j in joints])
        if now - rig.last_rx > je.STALE:
            state['error'] = '/joint_states stale'
        elif now - rig.leader_rx > LEADER_STALE:
            state['error'] = 'SO-101 data stopped'
        elif np.abs(q_leader - state['last']).max() > LEADER_JUMP:
            state['error'] = 'SO-101 reading jumped'
        elif h.live and np.abs(rig.qd).max() > e3.ABORT_SPEED:
            state['error'] = 'joint speed limit exceeded'
        elif h.live and np.abs(rig.q - pose).max() > MAX_JOINT_CHANGE:
            state['error'] = 'a joint moved too far from the start pose'
        elif h.live and np.linalg.norm(ur5e_fk(rig.q)[:3, 3] - p_start) > BOX:
            state['error'] = 'tool left the allowed region: move the SO-101 less'
        elif h.live and ur5e_fk(rig.q)[2, 3] < MIN_HEIGHT:
            state['error'] = 'tool too low'
        elif h.live and np.hypot(*ur5e_fk(rig.q)[:2, 3]) < MIN_RADIUS:
            state['error'] = 'tool too close to the base'
        elif h.live and abs(rig.q[2]) < MIN_ELBOW:
            state['error'] = 'elbow nearly straight'
        elif rig.speed is not None and rig.speed < 99.0:
            state['error'] = f'speed scaling dropped to {rig.speed:.0f}%'
        elif rig.warning:
            state['error'] = rig.warning
        if state['error']:
            h.b.publish_zero_velocity()
            return
        state['last'] = q_leader
        u, tgt, act, diag = h.tick(q_leader, rig.q)
        tip = h.b.leader_fk.fk(q_leader)[:3, 3] - tip0
        log.append((now, rig.get_clock().now().nanoseconds * 1e-9, *q_leader, *u,
                    *tgt, *act, *diag, *tip))
        if h.live and diag[3] != 0:
            state['error'] = f'bridge refused to move (status {diag[3]:g})'
        elif h.live and np.linalg.norm(np.subtract(tgt, act)) > e3.ABORT_TCP_ERR:
            state['error'] = 'tool fell too far behind: move more slowly'
        if 'freq' in trial and t < TRIAL:
            half = int(t * 2 * trial['freq'])           # metronome: one cue per half cycle
            if half != state['beat']:
                state['beat'] = half
                far = {'forward': ('FORWARD', 'BACK   '), 'side': ('LEFT   ', 'RIGHT  '), 'vertical': ('UP     ', 'DOWN   ')}[trial['axis']][half % 2]
                subprocess.Popen(['paplay', os.path.join(HERE, 'cue_hi.wav' if half % 2 == 0 else 'cue_lo.wav')], stderr=subprocess.DEVNULL)
                print(f'\r   >>> {far} <<<   {TRIAL - t:3.0f} s left   ', end='', flush=True)
        show = int(t * 10)
        if 'freq' not in trial and show != state['beat'] and t < TRIAL:
            state['beat'] = show
            print(f'\r   move freely: {100 * np.linalg.norm(tip):4.1f} cm from start   '
                  f'{TRIAL - t:3.0f} s left   ', end='', flush=True)
        state['done'] = t >= TRIAL

    rig.log, rig.warning = [], None
    timer = rig.create_timer(1.0 / e3.RATE, tick)
    try:
        while rclpy.ok() and not state['done'] and not state['error']:
            rclpy.spin_once(rig, timeout_sec=0.02)
            if time.monotonic() - rig.last_rx > je.STALE:
                state['error'] = '/joint_states stale'
    except KeyboardInterrupt:
        state['error'] = 'stopped by user'
        raise
    finally:
        rig.destroy_timer(timer)
        if rclpy.ok():
            rig.stop(kind)
        js, rig.log = np.array(rig.log), None
        path = os.path.join(out, trial['name'] + '.npz')
        if state['error'] or not state['done']:
            path = path[:-4] + f'.ABORTED_{int(time.time())}.npz'
        meta = dict(trial, scale=SCALE, pose=list(pose), pipeline=h.b.pipeline,
                    prefilter=h.b.use_prefilter,
                    mode=h.mode, max_lead=MAX_LEAD if h.mode in ('position-integrated', 'forward-position') else None,
                    lead_limited_ticks=h.b.traj_pub.n_limited if kind != 'fvel' else None,
                    command_is='q goal [rad]' if kind != 'fvel' else 'qdot [rad/s]',
                    frame_rotation=h.frame_rotation, error=state['error'],
                    date=time.strftime('%F %T'),
                    joint_states_columns='stamp, rx_monotonic, q[6], qd[6], effort[6]',
                    command_columns='tick_monotonic, ros_time, leader[5], qdot_cmd[6], '
                                    'target_xyz[3], actual_xyz[3], cond, sing_scale, qdot_norm, '
                                    'status, n_vel_clamped, n_slew_clamped, leader_tip_change[3]')
        np.savez_compressed(path, joint_states=js, commands=np.array(log), meta=json.dumps(meta))
    print()
    if state['error']:
        raise RuntimeError(state['error'])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--rehearse', action='store_true', help='mock robot')
    mode.add_argument('--live', action='store_true', help='MOVE THE REAL ROBOT')
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--sine', help='comma list of frequencies in Hz for hand-driven sinusoid runs, e.g. 0.25,0.5,1')
    ap.add_argument('--axis', choices=('forward', 'side', 'vertical'), default='forward')
    ap.add_argument('--duration', type=float, default=None, help='seconds per run (default 180 free, 45 sine)')
    ap.add_argument('--loose', action='store_true', help='wider work area and tracking-error stop; keeps height, base-radius, elbow, joint-speed and speed-scaling stops')
    ap.add_argument('--pipeline', choices=('velocity', 'position', 'position-integrated', 'forward-position'), default='velocity')
    ap.add_argument('--out', help='data folder (default depends on the mode)')
    ap.add_argument('--frame-rotation', type=float,
                    help='radians about vertical; default: worked out from pose_e4.json')
    args = ap.parse_args()
    check_target(args.live)
    global BOX, MAX_JOINT_CHANGE, TRIAL
    sine = [float(x) for x in args.sine.split(',')] if args.sine else None
    TRIAL = args.duration or (45.0 if sine else TRIAL)
    if args.loose:
        BOX, MAX_JOINT_CHANGE, e3.ABORT_TCP_ERR = 0.70, 2.6, 0.30

    with open(os.path.join(HERE, 'pose_e4.json')) as f:
        saved = json.load(f)
    pose = np.array([saved[j] for j in je.JOINTS])
    out = os.path.join(HERE, ('data_e4_sine' if sine else 'data_e4_loose' if args.loose else 'data_e4') if args.live else 'data_e4_rehearsal')
    if args.pipeline != 'velocity' and args.live:
        out += '_' + args.pipeline.replace('-', '_')   # one folder per pipeline
    out = args.out or out

    import rclpy
    from rcl_interfaces.msg import Log
    from sensor_msgs.msg import JointState
    rclpy.init()
    if args.frame_rotation is None:
        args.frame_rotation = forward_rotation(pose)
    h = e3.Harness(True)
    h.frame_rotation = args.frame_rotation
    h.live = args.live
    h.b.frame_rot = h.tb._rot_z(args.frame_rotation)
    h.mode = args.pipeline
    h.b.pipeline = 'velocity' if args.pipeline == 'velocity' else 'position'
    h.b.use_prefilter = True
    if args.pipeline == 'position':
        h.b.traj_pub = TrajCapture(h.b.traj_pub, h.cmd)
    elif args.pipeline == 'position-integrated':
        h.b.traj_pub = TrajCapture(h.b.traj_pub, h.cmd, h.b, h.tb.UR5E_JOINTS)
    _, Rig = je.make_node()
    rig = Rig()
    if args.pipeline == 'forward-position':
        h.b.traj_pub = TrajCapture(rig.pub_arr['fpos'], h.cmd, h.b, h.tb.UR5E_JOINTS, array=True)
    rig.warning, rig.leader, rig.leader_rx = None, None, 0.0

    def leader(m):
        d = dict(zip(m.name, m.position))
        if all(j in d for j in h.tb.SO101_ARM_JOINTS):
            rig.leader, rig.leader_rx = d, time.monotonic()

    def rosout(m):
        if 'ErrorCodeMessage' in m.msg or 'protective stop' in m.msg.lower():
            rig.warning = 'robot controller warning: ' + m.msg

    rig.create_subscription(JointState, h.tb.LEADER_JOINT_STATES_TOPIC, leader, 10)
    rig.create_subscription(Log, '/rosout', rosout, 100)
    try:
        rig.spin_for(2.0)
        if rig.q is None:
            sys.exit('no /joint_states: is the UR driver running (same ROS_DOMAIN_ID)?')
        if rig.count_publishers(h.tb.VELOCITY_COMMAND_TOPIC) > 2:
            sys.exit('something else is publishing velocity commands: stop it first')
        if args.pipeline != 'velocity' and rig.count_publishers(
                f'/{je.SAFE}/joint_trajectory') > 2:
            sys.exit('something else is publishing trajectory goals: stop it first')
        if args.pipeline == 'forward-position' and rig.count_publishers(
                f"/{je.CONTROLLERS['fpos']}/commands") > 1:
            sys.exit('something else is publishing position commands: stop it first')
        os.makedirs(out, exist_ok=True)
        runs = trials(args.repeats, sine, args.axis)
        todo = [r for r in runs if not os.path.exists(os.path.join(out, r['name'] + '.npz'))]
        print(f'{len(todo)} of {len(runs)} trials to do. Data -> {out}')
        for i, r in enumerate(todo, 1):
            je.go_to(rig, pose)
            if 'freq' in r:
                print(f"\n  sinusoid {r['freq']:g} Hz, {r['axis']}: move 3-4 cm each way, one beep per half cycle: HIGH tone = FORWARD/LEFT/UP end, LOW tone = BACK/RIGHT/DOWN end; one full beep pair = one cycle, {TRIAL:.0f} s")
            input(f'[{i}/{len(todo)}] Hold the SO-101 comfortably, then Enter (Ctrl+C quits): ')
            run_trial(rclpy, rig, h, r, pose, out)
        if todo:
            je.go_to(rig, pose)
            print('Done. BACK UP the data folder:', out)
    except KeyboardInterrupt:
        print('\nstopped.')
    except RuntimeError as exc:
        print('\nABORTED:', exc, '\nRun the same command again to repeat this trial.')
        sys.exit(1)
    finally:
        if rclpy.ok():
            try:
                rig.activate(je.SAFE)
            except Exception as exc:
                print('could not restore the trajectory controller:', exc)
            rclpy.shutdown()


if __name__ == '__main__':
    main()
