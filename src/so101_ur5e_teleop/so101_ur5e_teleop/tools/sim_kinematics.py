#!/usr/bin/env python3
"""Standalone (non-ROS) replay of the SO-101 -> UR5e control loop.

Port of the old 2-DOF exo/UR5 test_kinematics.py to the current pair, and a
consistency check on config/FK.py and config/IK.py: it runs the same per-tick
math as teleop_bridge._stream_callback -- tare, direction signs, frame rotation,
workspace scaling, spring-damper filter, TCP correction, damped-least-squares
solve, null-space bias, and the safety layers -- against a synthetic leader,
with no ROS and no hardware.

If the UR5e TCP (blue) does not track its target (red), or moves the wrong way
relative to the leader, then something in the DH table, the Jacobian, the
direction signs, or FRAME_ROTATION_RAD is wrong.

Differences from the 2-DOF version this replaces:

  * The leader is the 5-DOF SO-101, driven through SO101LeaderFK, which builds
    its chain from the leader URDF rather than from hand-entered constants.
  * WORKSPACE_SCALE is applied. The old rig mapped leader displacement 1:1;
    the SO-101 has roughly a third of the UR5e's reach, so the scale is now
    load-bearing and a sim that omits it would not match the hardware.
  * The safety layers added when MoveIt Servo was dropped are included --
    singularity scaling, joint-limit avoidance, acceleration clamp, deadband --
    because they change the trajectory whenever they engage, and a sim that
    ignores them would quietly disagree with the robot.

Usage:
    python3 sim_kinematics.py                 # animate
    python3 sim_kinematics.py --save out.png  # static two-panel figure
    python3 sim_kinematics.py --report        # print tracking metrics, no plot

--report is the useful one for sanity-checking a config change: it prints the
Cartesian RMSE and the worst-case excursions of each safety layer, so you can
tell whether a trial would have been contaminated by a limit or a singularity
before spending time on hardware.
"""
import argparse
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)                     # .../so101_ur5e_teleop
sys.path.insert(0, _PKG)

from config.FK import SO101LeaderFK                                    # noqa: E402
from config.IK import (                                               # noqa: E402
    UR5E_DH_TABLE, ur5e_fk, ur5e_jacobian, damped_pinv,
    joint_limit_scaling, singularity_scaling,
    LEADER_DIRECTION_SIGN, LEADER_VERTICAL_DIRECTION_SIGN,
    FRAME_ROTATION_RAD, WORKSPACE_SCALE, STREAM_RATE_HZ,
    FILTER_NATURAL_FREQ_HZ, FILTER_DAMPING_RATIO,
    TCP_CORRECTION_GAIN, MAX_JOINT_VEL_RAD_S, MAX_JOINT_ACCEL_RAD_S2,
    DLS_DAMPING, NULL_SPACE_GAIN, POSITION_DEADBAND_M,
)

# UR5e "elbow bent" ready pose. Well clear of the fully-extended singularity
# (elbow = 0 gives a condition number around 3e16) and close to how the arm is
# actually parked before a trial.
UR5E_Q_INIT = np.array([0.0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0])

DURATION_SEC = 12.0

# Per-joint sweep amplitude of the synthetic leader. Worth watching, because
# WORKSPACE_SCALE multiplies it before it reaches the follower: 0.15 rad here
# is ~31 cm of follower travel, 0.30 rad is ~60 cm.
#
# How much of that the arm tolerates depends on FRAME_ROTATION_RAD and the tare
# pose, not on the amplitude alone, because together they decide which part of
# the workspace the path lands in. Measured on this config (rotation -90 deg,
# UR5E_Q_INIT below):
#
#   amp   travel   RMSE     cond   safety layers
#   0.15   31 cm   0.51 mm   3.6   none
#   0.20   41 cm   0.89 mm   4.6   none
#   0.25   51 cm   1.65 mm   6.9   none
#   0.30   60 cm   6.03 mm  25.6   none
#
# With the rotation at 0 instead, the same 0.30 rad ran the condition number to
# 155, pulled singularity scaling down to 0.28, saturated the velocity clamp on
# 15% of ticks, and inflated the error to 67 mm. So treat the table above as a
# reading of one configuration rather than a property of the amplitude: re-run
# --amplitude after any change to the frame alignment, the tare pose, or
# WORKSPACE_SCALE, and check that --report still shows no safety layer engaging
# before committing the excursion to a hardware trial.
LEADER_AMPLITUDE_RAD = 0.15


def leader_trajectory(t):
    """Synthetic SO-101 motion standing in for /so101_leader/joint_states.

    A Lissajous sweep on the three joints that actually move the tool a long
    way; the wrist joints get a slow drift so their contribution to the tracked
    frame is exercised without dominating. Order matches SO101_ARM_JOINTS.
    """
    return [
        LEADER_AMPLITUDE_RAD * math.sin(0.50 * t),              # shoulder_pan
        LEADER_AMPLITUDE_RAD * math.sin(0.30 * t + math.pi / 4),  # shoulder_lift
        LEADER_AMPLITUDE_RAD * math.sin(0.40 * t + math.pi / 3),  # elbow_flex
        0.5 * LEADER_AMPLITUDE_RAD * math.sin(0.20 * t),          # wrist_flex
        0.5 * LEADER_AMPLITUDE_RAD * math.sin(0.25 * t),          # wrist_roll
    ]


def leader_joint_positions(fk, thetas):
    """Origin of every actuated joint plus the tracked tool frame, base outward.

    Walks the same per-joint transforms fk.fk() composes, keeping the origin
    after each one, so the drawn linkage cannot disagree with the FK used for
    control.
    """
    from config.FK import _joint_transform
    T = np.eye(4)
    pts = [np.zeros(3)]
    for theta, j in zip(thetas, fk.chain):
        T = T @ _joint_transform(j['xyz'], j['rpy'], j['axis'], theta)
        pts.append(T[:3, 3].copy())
    pts.append((T @ fk.T_tip)[:3, 3])
    return np.array(pts)


def ur5e_joint_positions(q):
    """Origin of each UR5e joint along the chain, base -> flange."""
    T = np.eye(4)
    pts = [np.zeros(3)]
    for qi, (a, d, alpha) in zip(q, UR5E_DH_TABLE):
        ct, st = math.cos(qi), math.sin(qi)
        ca, sa = math.cos(alpha), math.sin(alpha)
        T = T @ np.array([
            [ct, -st * ca,  st * sa, a * ct],
            [st,  ct * ca, -ct * sa, a * st],
            [0,   sa,       ca,      d     ],
            [0,   0,        0,       1     ],
        ])
        pts.append(T[:3, 3].copy())
    return np.array(pts)


class Sim:
    """Offline replay of teleop_bridge._stream_callback, minus ROS."""

    def __init__(self, urdf_path=None):
        self.fk = SO101LeaderFK(urdf_path)
        self.dt = 1.0 / STREAM_RATE_HZ

        self.thetas_0 = leader_trajectory(0.0)
        self.leader_p0 = self.fk.fk_position(self.thetas_0)

        self.q = UR5E_Q_INIT.copy()
        self.q_rest = UR5E_Q_INIT.copy()
        self.ur5e_p0 = ur5e_fk(self.q)[:3, 3]

        self.filtered_d = np.zeros(3)
        self.filtered_v = np.zeros(3)
        self.q_dot_prev = np.zeros(6)

        # Worst-case excursions, for --report.
        self.max_cond = 0.0
        self.min_sing_scale = 1.0
        self.limit_hits = 0
        self.vel_clamp_hits = 0

    def step(self, t):
        thetas = leader_trajectory(t)

        # --- leader displacement from tare, in the leader's own base frame
        delta = self.fk.fk_position(thetas) - self.leader_p0
        dx = LEADER_DIRECTION_SIGN * delta[0]
        dy = LEADER_DIRECTION_SIGN * delta[1]
        dz = LEADER_VERTICAL_DIRECTION_SIGN * delta[2]

        c, s = math.cos(FRAME_ROTATION_RAD), math.sin(FRAME_ROTATION_RAD)
        raw_d = np.array([c * dx - s * dy, s * dx + c * dy, dz])

        # Deadband before scaling, matching the bridge: a resting hand must not
        # creep the arm, and scaling a sub-deadband delta would only amplify it.
        if np.linalg.norm(raw_d) < POSITION_DEADBAND_M:
            raw_d = np.zeros(3)
        raw_d = WORKSPACE_SCALE * raw_d

        # --- critically damped second-order prefilter; filtered_v doubles as
        # the feedforward term, so the leader signal is never differentiated.
        omega_n = 2.0 * math.pi * FILTER_NATURAL_FREQ_HZ
        accel = (omega_n ** 2) * (raw_d - self.filtered_d) \
            - 2.0 * FILTER_DAMPING_RATIO * omega_n * self.filtered_v
        self.filtered_v = self.filtered_v + accel * self.dt
        self.filtered_d = self.filtered_d + self.filtered_v * self.dt

        target_p = self.ur5e_p0 + self.filtered_d
        actual_p = ur5e_fk(self.q)[:3, 3]

        v_lin = self.filtered_v + TCP_CORRECTION_GAIN * (target_p - actual_p)

        # --- damped least squares on the position-only Jacobian
        J = ur5e_jacobian(self.q, position_only=True)
        scale, cond = singularity_scaling(J)
        self.max_cond = max(self.max_cond, cond)
        self.min_sing_scale = min(self.min_sing_scale, scale)
        v_lin = v_lin * scale

        J_pinv = damped_pinv(J, DLS_DAMPING)
        q_dot = J_pinv @ v_lin

        # --- null-space bias toward the tare posture (3 spare DOF here)
        q_ns = NULL_SPACE_GAIN * (self.q_rest - self.q)
        q_dot = q_dot + (np.eye(6) - J_pinv @ J) @ q_ns

        # --- safety layers, in the bridge's order
        q_dot_limited = joint_limit_scaling(self.q, q_dot)
        if not np.allclose(q_dot_limited, q_dot):
            self.limit_hits += 1
        q_dot = q_dot_limited

        dv_max = MAX_JOINT_ACCEL_RAD_S2 * self.dt
        q_dot = np.clip(q_dot, self.q_dot_prev - dv_max, self.q_dot_prev + dv_max)

        clamped = np.clip(q_dot, -MAX_JOINT_VEL_RAD_S, MAX_JOINT_VEL_RAD_S)
        if not np.allclose(clamped, q_dot):
            self.vel_clamp_hits += 1
        q_dot = clamped

        self.q_dot_prev = q_dot.copy()
        self.q = self.q + q_dot * self.dt

        return thetas, target_p, actual_p

    def run(self):
        """Play the whole trajectory.

        Returns (times, thetas, targets, actuals, qs). The follower joint vector
        is recorded per tick as well: the simulation is finished before anything
        is drawn, so the animation has to replay the arm from history rather
        than read self.q, which by then holds only the final pose.
        """
        n = int(DURATION_SEC / self.dt)
        times = np.arange(n) * self.dt
        thetas, targets, actuals, qs = [], [], [], []
        for t in times:
            th, tp, ap = self.step(t)
            thetas.append(th)
            targets.append(tp.copy())
            actuals.append(ap.copy())
            qs.append(self.q.copy())
        return (times, np.array(thetas), np.array(targets),
                np.array(actuals), np.array(qs))


def report(sim, times, targets, actuals):
    err = np.linalg.norm(targets - actuals, axis=1)
    # Skip the first second: the filter and the correction term are still
    # pulling the arm onto the target from its tare pose, and that transient is
    # not what steady-state tracking error means.
    settled = times > 1.0
    print(f'duration          : {times[-1]:.1f} s at {STREAM_RATE_HZ:.0f} Hz '
          f'({len(times)} ticks)')
    print(f'workspace scale   : {WORKSPACE_SCALE}')
    print(f'leader travel     : {np.ptp(targets, axis=0)} m (per axis, scaled)')
    print(f'Cartesian RMSE    : {np.sqrt(np.mean(err[settled]**2))*1e3:.2f} mm '
          f'(settled, t > 1 s)')
    print(f'  peak error      : {err[settled].max()*1e3:.2f} mm')
    print(f'  initial transient: {err[~settled].max()*1e3:.2f} mm')
    print(f'max condition no. : {sim.max_cond:.1f} '
          f'(warn 40, halt 200)')
    print(f'min singularity scale : {sim.min_sing_scale:.3f} '
          f'{"<-- motion was scaled down" if sim.min_sing_scale < 1.0 else ""}')
    print(f'joint-limit engagements : {sim.limit_hits} ticks')
    print(f'velocity-clamp hits     : {sim.vel_clamp_hits} ticks')
    if sim.min_sing_scale < 1.0 or sim.limit_hits or sim.vel_clamp_hits:
        print('\nNOTE: a safety layer engaged. On hardware this trial would be '
              'contaminated for tracking-error purposes -- move the start pose '
              'or reduce amplitude before recording.')


def plot_tracking(times, targets, actuals, save_path, settle_s=1.0):
    """Publication-style tracking figure: per-axis traces plus error magnitude.

    This is what the tracking claim actually needs. The 3-D view below is for
    debugging direction signs and frame rotation; it cannot show tracking,
    because when the follower is tracking well the two curves are superposed
    into a single line, and when the leader and follower frames differ by a
    rotation the two paths are not visually comparable anyway.

    Style follows the existing plot_*.py scripts (serif, 300 dpi) so this sits
    alongside the other figures without looking foreign.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Sized for a single column. The figure is drawn near its final printed
    # width so LaTeX barely rescales it -- text shrunk by a \includegraphics
    # scale factor is the usual reason plot labels end up unreadable in print.
    plt.rcParams.update({
        'font.family': 'serif', 'font.size': 14,
        'axes.labelsize': 15, 'axes.titlesize': 15,
        'xtick.labelsize': 13, 'ytick.labelsize': 13,
        'legend.fontsize': 13, 'figure.dpi': 300, 'savefig.dpi': 300,
        'axes.grid': True, 'grid.alpha': 0.3,
        'lines.linewidth': 1.6,
    })

    err = np.linalg.norm(targets - actuals, axis=1) * 1e3      # mm
    settled = times > settle_s
    rmse = np.sqrt(np.mean(err[settled] ** 2))

    fig, axes = plt.subplots(4, 1, figsize=(6.0, 7.6), sharex=True)
    for i, (ax, name) in enumerate(zip(axes[:3], 'XYZ')):
        # Greyscale, to match the other figures in the set and to survive
        # black-and-white printing. Distinguished by dash pattern and weight
        # rather than hue: the two curves are superposed when tracking is good,
        # so the heavier dashed target has to stay visible under the measured.
        ax.plot(times, targets[:, i], color='0.45', linestyle='--',
                linewidth=2.4, label='target')
        ax.plot(times, actuals[:, i], color='black', linestyle='-',
                linewidth=1.1, label='measured')
        ax.set_ylabel(f'{name} (m)')
        if i == 0:
            ax.legend(loc='upper right', framealpha=0.9, ncol=2)

    ax = axes[3]
    ax.plot(times, err, color='black', linewidth=1.4)
    ax.axvspan(times[0], settle_s, color='0.85', zorder=0)
    ax.axhline(rmse, color='0.35', linestyle=':', linewidth=1.8,
               label=f'RMSE {rmse:.2f} mm (t > {settle_s:g} s)')
    ax.set_ylabel('|error| (mm)')
    ax.set_xlabel('Time (s)')
    ax.legend(loc='upper right', framealpha=0.9)
    # The shaded strip is the start transient: the filter and the correction
    # term are still pulling the arm onto the target from its tare pose, which
    # is not what steady-state tracking error means.

    fig.align_ylabels(axes)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')
    print(f'wrote {save_path}  (RMSE {rmse:.2f} mm, peak {err[settled].max():.2f} mm)')


def plot(sim, times, thetas, targets, actuals, qs, save_path=None,
         elev=18.0, azim=-60.0):
    import matplotlib
    if save_path:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig = plt.figure(figsize=(13, 7))
    ax_l = fig.add_subplot(121, projection='3d')
    ax_f = fig.add_subplot(122, projection='3d')
    ax_l.set_title('SO-101 (leader)')
    ax_f.set_title('UR5e (follower)')
    for ax in (ax_l, ax_f):
        ax.set_xlabel('X (m)', labelpad=10)
        ax.set_ylabel('Y (m)', labelpad=10)
        ax.set_zlabel('Z (m)', labelpad=10)
        # Lower elevation than matplotlib's 30 deg default: a serial arm reads
        # better closer to side-on, where the links do not foreshorten into
        # each other. Dial with --elev/--azim; the interactive view reports the
        # current angle as you drag, so rotate there first and pass the result.
        ax.view_init(elev=elev, azim=azim)

    def fit(ax, pts, pad=0.06):
        """Cube the axes around the data so neither panel is mostly empty and
        3-D proportions are not distorted."""
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        c = (lo + hi) / 2.0
        r = max((hi - lo).max() / 2.0, 0.05) + pad
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_zlim(c[2] - r, c[2] + r)

    all_leader = np.vstack([leader_joint_positions(sim.fk, th) for th in thetas[::10]])
    fit(ax_l, all_leader)
    fit(ax_f, np.vstack([ur5e_joint_positions(qs[0]), ur5e_joint_positions(qs[-1]),
                         targets, actuals]))

    (l_arm,) = ax_l.plot([], [], [], 'g.-', linewidth=2, markersize=6)
    (l_trace,) = ax_l.plot([], [], [], 'g:', linewidth=1.4)
    (f_arm,) = ax_f.plot([], [], [], 'k.-', linewidth=2, markersize=6)
    # Target is drawn first and heavier so it stays visible underneath: when
    # tracking is good the two curves are superposed to within a millimetre,
    # and an equally-weighted pair would render as one line.
    (f_target,) = ax_f.plot([], [], [], 'r--', linewidth=2.6, alpha=0.9, label='target')
    (f_actual,) = ax_f.plot([], [], [], 'b-', linewidth=1.0, label='measured')
    ax_f.legend(loc='upper left', framealpha=0.9)

    def draw(frame):
        lp = leader_joint_positions(sim.fk, thetas[frame])
        l_arm.set_data(lp[:, 0], lp[:, 1])
        l_arm.set_3d_properties(lp[:, 2])

        lt = np.array([leader_joint_positions(sim.fk, th)[-1]
                       for th in thetas[:frame + 1]])
        l_trace.set_data(lt[:, 0], lt[:, 1])
        l_trace.set_3d_properties(lt[:, 2])

        fp = ur5e_joint_positions(qs[frame])
        f_arm.set_data(fp[:, 0], fp[:, 1])
        f_arm.set_3d_properties(fp[:, 2])

        tt, aa = targets[:frame + 1], actuals[:frame + 1]
        f_target.set_data(tt[:, 0], tt[:, 1])
        f_target.set_3d_properties(tt[:, 2])
        f_actual.set_data(aa[:, 0], aa[:, 1])
        f_actual.set_3d_properties(aa[:, 2])
        return l_arm, l_trace, f_arm, f_target, f_actual

    if save_path:
        draw(len(times) - 1)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'wrote {save_path}')
        return None

    anim = FuncAnimation(fig, draw, frames=len(times),
                         interval=sim.dt * 1000, blit=False, repeat=True)
    plt.tight_layout()
    plt.show()
    return anim


def main():
    global LEADER_AMPLITUDE_RAD, DURATION_SEC
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--urdf', default=None, help='leader URDF (default: package urdf/)')
    ap.add_argument('--save', metavar='PNG',
                    help='write the tracking figure (per-axis traces + error) instead of animating')
    ap.add_argument('--save-3d', metavar='PNG',
                    help='write the two-panel 3-D linkage view; for checking direction '
                         'signs and FRAME_ROTATION_RAD, not for showing tracking')
    ap.add_argument('--report', action='store_true', help='print metrics, no plot')
    ap.add_argument('--amplitude', type=float, default=LEADER_AMPLITUDE_RAD,
                    help=f'per-joint leader sweep [rad] (default {LEADER_AMPLITUDE_RAD}); '
                         'above ~0.25 the follower reaches a near-singular region')
    ap.add_argument('--elev', type=float, default=18.0,
                    help='3-D view elevation in degrees (default 18)')
    ap.add_argument('--azim', type=float, default=-60.0,
                    help='3-D view azimuth in degrees (default -60)')
    ap.add_argument('--duration', type=float, default=DURATION_SEC,
                    help=f'trajectory length [s] (default {DURATION_SEC})')
    args = ap.parse_args()

    LEADER_AMPLITUDE_RAD = args.amplitude
    DURATION_SEC = args.duration

    sim = Sim(args.urdf)
    print(sim.fk.describe())
    print()
    times, thetas, targets, actuals, qs = sim.run()
    report(sim, times, targets, actuals)

    if args.save:
        plot_tracking(times, targets, actuals, args.save)
    if args.save_3d:
        plot(sim, times, thetas, targets, actuals, qs, args.save_3d,
             elev=args.elev, azim=args.azim)
    if not (args.report or args.save or args.save_3d):
        plot(sim, times, thetas, targets, actuals, qs, None,
             elev=args.elev, azim=args.azim)


if __name__ == '__main__':
    main()
