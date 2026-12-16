#!/usr/bin/env python3
"""SO-101 leader -> UR5e follower Cartesian teleoperation bridge.

Pipeline, once per control tick:

    leader joint angles  --FK.py-->  leader TCP pose (full SE(3))
    delta from tare      --scale/rotate-->  target UR5e TCP
    target vs. actual    --IK.py-->  Cartesian velocity
    damped least squares --IK.py-->  joint velocities
                         -->  /forward_velocity_controller/commands

This is a port of the Dynamixel/UR5 bridge to the SO-101 and UR5e, keeping its
structure: wait for both state sources, tare, stream on a timer with a staleness
watchdog, and guarantee a stop plus a safe controller on exit.

MoveIt Servo was tried in between and removed. It cost a stale parameter schema,
an empty robot_description, a planning-scene monitor that never initialised, an
undocumented switch_command_type handshake, and a follower that crawled and
drifted. Doing the solve here is the architecture that already worked.

Three things this has that the original UR5 bridge did not:

  * Joint POSITION limit avoidance. The original clamped joint velocity but
    never checked position, so it would happily drive a joint into its stop and
    stall there.
  * Condition-number scaling, so a near-singular configuration ramps motion down
    and finally refuses, instead of asking for enormous joint rates.
  * Optional orientation tracking (6x6 Jacobian). Off by default: position-only
    keeps three redundant DOF, which is far better conditioned and lets the
    null-space term hold a sane posture.
"""
import math

import numpy as np
import rclpy
from controller_manager_msgs.srv import ListControllers, SwitchController
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import Trigger

try:
    from .config.FK import SO101LeaderFK, SO101_ARM_JOINTS
    from .config.IK import (
        UR5E_JOINTS, UR5E_DH_TABLE, ur5e_fk, ur5e_jacobian, damped_pinv,
        rotation_error, load_calibrated_dh,
        joint_limit_scaling, singularity_scaling,
        USE_CALIBRATED_KINEMATICS, CALIBRATED_KINEMATICS_PATH,
        ENABLE_ORIENTATION, WORKSPACE_SCALE, ORIENTATION_SCALE,
        LEADER_DIRECTION_SIGN, LEADER_VERTICAL_DIRECTION_SIGN,
        FRAME_ROTATION_RAD, STREAM_RATE_HZ,
        FILTER_NATURAL_FREQ_HZ, FILTER_DAMPING_RATIO,
        TCP_CORRECTION_GAIN, ORIENTATION_CORRECTION_GAIN,
        MAX_LINEAR_VEL_M_S, MAX_ANGULAR_VEL_RAD_S, MAX_JOINT_VEL_RAD_S,
        MAX_JOINT_ACCEL_RAD_S2,
        DLS_DAMPING, NULL_SPACE_GAIN,
        POSITION_DEADBAND_M, ORIENTATION_DEADBAND_RAD,
        LEADER_WATCHDOG_TIMEOUT_SEC,
        LEADER_JOINT_STATES_TOPIC, VELOCITY_COMMAND_TOPIC, UR5E_JOINT_STATES_TOPIC,
    )
except ImportError:
    from config.FK import SO101LeaderFK, SO101_ARM_JOINTS
    from config.IK import (
        UR5E_JOINTS, UR5E_DH_TABLE, ur5e_fk, ur5e_jacobian, damped_pinv,
        rotation_error, load_calibrated_dh,
        joint_limit_scaling, singularity_scaling,
        USE_CALIBRATED_KINEMATICS, CALIBRATED_KINEMATICS_PATH,
        ENABLE_ORIENTATION, WORKSPACE_SCALE, ORIENTATION_SCALE,
        LEADER_DIRECTION_SIGN, LEADER_VERTICAL_DIRECTION_SIGN,
        FRAME_ROTATION_RAD, STREAM_RATE_HZ,
        FILTER_NATURAL_FREQ_HZ, FILTER_DAMPING_RATIO,
        TCP_CORRECTION_GAIN, ORIENTATION_CORRECTION_GAIN,
        MAX_LINEAR_VEL_M_S, MAX_ANGULAR_VEL_RAD_S, MAX_JOINT_VEL_RAD_S,
        MAX_JOINT_ACCEL_RAD_S2,
        DLS_DAMPING, NULL_SPACE_GAIN,
        POSITION_DEADBAND_M, ORIENTATION_DEADBAND_RAD,
        LEADER_WATCHDOG_TIMEOUT_SEC,
        LEADER_JOINT_STATES_TOPIC, VELOCITY_COMMAND_TOPIC, UR5E_JOINT_STATES_TOPIC,
    )

VELOCITY_CONTROLLER = 'forward_velocity_controller'
# Restored on exit so the arm is never left under a velocity controller with
# nothing feeding it.
SAFE_CONTROLLER = 'scaled_joint_trajectory_controller'


def _rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _clamp_norm(v, limit):
    n = np.linalg.norm(v)
    return v * (limit / n) if n > limit else v


def _rotvec_to_matrix(rv):
    angle = np.linalg.norm(rv)
    if angle < 1e-12:
        return np.eye(3)
    k = rv / angle
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


class SO101UR5eTeleopBridge(Node):

    def __init__(self):
        super().__init__('so101_ur5e_teleop_bridge')

        self.declare_parameter('leader_urdf', '')
        self.declare_parameter('workspace_scale', WORKSPACE_SCALE)
        self.declare_parameter('enable_orientation', ENABLE_ORIENTATION)
        self.declare_parameter('frame_rotation_rad', FRAME_ROTATION_RAD)
        self.declare_parameter('stream_rate_hz', STREAM_RATE_HZ)
        # Which follower command path to exercise. 'velocity' is the prefiltered
        # forward-velocity pipeline; 'position' integrates the same solve to joint
        # positions and sends them to the trajectory controller, which re-plans
        # toward each new goal. Holding use_prefilter fixed across the two isolates
        # the controller, which the earlier study could not do -- there the
        # controller and the prefilter changed together.
        self.declare_parameter('pipeline', 'velocity')
        self.declare_parameter('use_prefilter', True)
        self.declare_parameter('dry_run', False)
        self.declare_parameter('switch_controllers', True)

        urdf = self.get_parameter('leader_urdf').value or None
        self.scale = float(self.get_parameter('workspace_scale').value)
        self.use_orientation = bool(self.get_parameter('enable_orientation').value)
        self.frame_rot = _rot_z(float(self.get_parameter('frame_rotation_rad').value))
        self.rate_hz = float(self.get_parameter('stream_rate_hz').value)
        self.pipeline = str(self.get_parameter('pipeline').value)
        if self.pipeline not in ('velocity', 'position'):
            raise ValueError(f"pipeline must be 'velocity' or 'position', got {self.pipeline!r}")
        self.use_prefilter = bool(self.get_parameter('use_prefilter').value)
        self.dry_run = bool(self.get_parameter('dry_run').value)
        self.do_switch = bool(self.get_parameter('switch_controllers').value)

        self.leader_fk = SO101LeaderFK(urdf)
        self.get_logger().info('\n' + self.leader_fk.describe())

        self.dh_table = UR5E_DH_TABLE
        if USE_CALIBRATED_KINEMATICS and CALIBRATED_KINEMATICS_PATH:
            cal = load_calibrated_dh(CALIBRATED_KINEMATICS_PATH)
            if cal is None:
                self.get_logger().warn('Could not read calibration; using nominal.')
            else:
                self.dh_table = cal
                self.get_logger().info('Using calibrated UR5e kinematics.')

        self.ur5e_positions = {}
        self.leader_positions = {}
        self.last_leader_time = None

        self.leader_T0 = None
        self.ur5e_p0 = None
        self.ur5e_R0 = None
        self.q_rest = np.zeros(6)

        self.filtered_d = np.zeros(3)
        self.filtered_v = np.zeros(3)
        self.streaming = False
        # Set whenever a tick refuses to command motion (singular pose, stale
        # leader). The next good tick slides both anchors to the present before
        # solving, so nothing accumulated during the refusal is ever paid out.
        self.needs_reanchor = False
        # Previous commanded joint velocity, for the slew-rate limit.
        self.last_q_dot = np.zeros(len(UR5E_JOINTS))

        self.create_subscription(JointState, UR5E_JOINT_STATES_TOPIC, self._ur5e_cb, 10)
        self.create_subscription(JointState, LEADER_JOINT_STATES_TOPIC, self._leader_cb, 10)
        self.command_pub = self.create_publisher(
            Float64MultiArray, VELOCITY_COMMAND_TOPIC, 10)
        # Diagnostics for offline analysis. The retargeted target is computed
        # every tick and was previously discarded, which makes Cartesian
        # tracking error unrecoverable from a recording: the bag would hold
        # where the follower went but not where it was told to go. The
        # safety-layer scalars are published alongside so a run in which
        # singularity scaling or a clamp engaged can be identified afterwards
        # rather than silently averaged in as tracking error.
        self.target_pub = self.create_publisher(
            Float64MultiArray, '~/target_position', 10)
        self.actual_pub = self.create_publisher(
            Float64MultiArray, '~/actual_position', 10)
        self.diag_pub = self.create_publisher(
            Float64MultiArray, '~/diagnostics', 10)
        self.traj_pub = self.create_publisher(
            JointTrajectory, f'/{SAFE_CONTROLLER}/joint_trajectory', 10)
        self.switch_client = self.create_client(
            SwitchController, '/controller_manager/switch_controller')
        self.list_client = self.create_client(
            ListControllers, '/controller_manager/list_controllers')

        self.create_service(Trigger, '~/retare', self._retare_srv)
        self.create_service(Trigger, '~/stop', self._stop_srv)

    # ------------------------------------------------------------- callbacks

    def _ur5e_cb(self, msg):
        for name, pos in zip(msg.name, msg.position):
            self.ur5e_positions[name] = pos

    def _leader_cb(self, msg):
        for name, pos in zip(msg.name, msg.position):
            self.leader_positions[name] = pos
        if msg.position:
            self.last_leader_time = self.get_clock().now()

    def _leader_angles(self):
        return [self.leader_positions[j] for j in SO101_ARM_JOINTS]

    def _ur5e_angles(self):
        return [self.ur5e_positions[j] for j in UR5E_JOINTS]

    # --------------------------------------------------------------- startup

    def wait_for_first_states(self):
        """Wait for both sources, naming whichever one is missing.

        The earlier version printed both topic names regardless, which made a
        dead leader publisher look identical to a dead driver.
        """
        leader_ok = lambda: all(j in self.leader_positions for j in SO101_ARM_JOINTS)
        ur5e_ok = lambda: all(j in self.ur5e_positions for j in UR5E_JOINTS)
        while rclpy.ok() and not (leader_ok() and ur5e_ok()):
            missing = []
            if not leader_ok():
                missing.append(LEADER_JOINT_STATES_TOPIC)
            if not ur5e_ok():
                missing.append(UR5E_JOINT_STATES_TOPIC)
            self.get_logger().warn(
                f'Waiting for: {", ".join(missing)}', throttle_duration_sec=3.0)
            rclpy.spin_once(self, timeout_sec=0.1)
        self.get_logger().info('Got initial state from both sources.')

    def _switch(self, activate, deactivate, strictness):
        if not self.switch_client.wait_for_service(timeout_sec=5.0):
            self.get_logger().error('controller_manager switch service unavailable.')
            return False
        req = SwitchController.Request()
        req.activate_controllers = activate
        req.deactivate_controllers = deactivate
        req.strictness = strictness
        fut = self.switch_client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        res = fut.result()
        return bool(res and res.ok)

    def controller_state(self, name):
        """Current state string for a controller, or None if unknown.

        Needed because SwitchController with BEST_EFFORT returns ok=True even
        when it changed nothing -- including when the requested controller was
        already active, and when it genuinely failed. Trusting that return value
        reports success while the arm sits inert.
        """
        if not self.list_client.wait_for_service(timeout_sec=5.0):
            return None
        fut = self.list_client.call_async(ListControllers.Request())
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        res = fut.result()
        if res is None:
            return None
        for c in res.controller:
            if c.name == name:
                return c.state
        return None

    def wanted_controller(self):
        return VELOCITY_CONTROLLER if self.pipeline == 'velocity' else SAFE_CONTROLLER

    def activate_velocity_controller(self):
        WANT = self.wanted_controller()
        OTHER = SAFE_CONTROLLER if WANT == VELOCITY_CONTROLLER else VELOCITY_CONTROLLER
        if self.dry_run or not self.do_switch:
            self.get_logger().info('Not switching controllers (dry_run or disabled).')
            return True

        if self.controller_state(WANT) == 'active':
            self.get_logger().info(f'{WANT} already active.')
            return True

        self._switch([WANT], [OTHER], SwitchController.Request.BEST_EFFORT)
        # Verify against the controller manager rather than the switch result.
        state = self.controller_state(WANT)
        if state == 'active':
            self.get_logger().info(f'{WANT} active.')
            return True
        self.get_logger().error(
            f'{WANT} is "{state}", not active. THE ARM WILL NOT MOVE. '
            f'Another controller probably holds the joint command interfaces -- '
            f'check: ros2 service call /controller_manager/list_controllers '
            f'controller_manager_msgs/srv/ListControllers')
        return False

    def restore_safe_controller(self):
        if self.dry_run or not self.do_switch:
            return
        self._switch([SAFE_CONTROLLER], [VELOCITY_CONTROLLER],
                     SwitchController.Request.BEST_EFFORT)

    def tare(self):
        """Anchor both arms at their current poses and zero the filter.

        Deliberately does NOT spin. This is called both during startup and from
        the ~/retare service callback, and spinning from inside a callback while
        rclpy.spin() is already running deadlocks the single-threaded executor --
        the service call then just hangs with no error at all. The subscriptions
        have already populated the state dicts by the time either caller runs.
        """
        self.leader_T0 = self.leader_fk.fk(self._leader_angles())
        q = self._ur5e_angles()
        T_ur = ur5e_fk(q, self.dh_table)
        self.ur5e_p0 = T_ur[:3, 3].copy()
        self.ur5e_R0 = T_ur[:3, :3].copy()
        self.q_rest = np.array(q)
        self.filtered_d[:] = 0.0
        self.filtered_v[:] = 0.0

        J = ur5e_jacobian(q, self.dh_table, position_only=not self.use_orientation)
        _, cond = singularity_scaling(J)
        p0 = self.leader_T0[:3, 3]
        self.get_logger().info(
            f'Tared. leader TCP0=[{p0[0]:+.4f}, {p0[1]:+.4f}, {p0[2]:+.4f}] | '
            f'UR5e TCP0=[{self.ur5e_p0[0]:+.4f}, {self.ur5e_p0[1]:+.4f}, '
            f'{self.ur5e_p0[2]:+.4f}] | cond(J)={cond:.1f}')
        if cond > 100.0:
            self.get_logger().warn(
                f'Starting configuration is poorly conditioned (cond={cond:.1f}). '
                f'Motion will be scaled down or refused. Move the arm to a '
                f'bent-elbow pose -- see: ros2 run so101_ur5e_teleop singularity_check')

    def start_streaming(self):
        self.streaming = True
        self.create_timer(1.0 / self.rate_hz, self._stream_callback)
        mode = 'DRY RUN (publishes nothing)' if self.dry_run else 'LIVE'
        self.get_logger().info(
            f'Streaming at {self.rate_hz:g} Hz [{mode}], scale={self.scale:g}, '
            f'orientation={"on (6x6)" if self.use_orientation else "off (3x6)"}.')

    # -------------------------------------------------------------- services

    def _reanchor(self, leader_T, q):
        """Slide both anchors to the present. Quiet, per-tick version of tare().

        Called on the first good tick after any refusal to move. Every refusal
        path -- singular pose, stale leader, missing joint -- returns early
        while the spring-damper filter has already integrated that tick, so the
        target walks away from the arm for as long as the refusal lasts. Left
        alone, recovery pays that out at once: an 11 cm gap through
        TCP_CORRECTION_GAIN=3.0 asks for 0.33 m/s, clamped to MAX_LINEAR_VEL_M_S
        and delivered as a lunge the instant conditioning improves. Observed on
        hardware: cond pinned at 200 while the target ran to +0.663 against an
        actual of +0.551.

        BOTH anchors have to move, not just the filter state. Zeroing
        filtered_d alone leaves raw_d still reflecting the operator's hand, so
        the spring sees the same gap as displacement: wn^2 * 0.11 is about
        17 m/s^2 on the first tick, trading a proportional lunge for a spring
        one. Re-taring the leader too makes raw_d and filtered_d both zero, so
        there is no stored energy anywhere and the arm resumes from rest.

        The cost is that the hand-to-arm mapping shifts by however far the
        operator moved during the refusal -- exactly what ~/retare does, and the
        correct failure mode: a refusal should mean the motion did not happen,
        not that it is queued.
        """
        T_ur = ur5e_fk(q, self.dh_table)
        self.leader_T0 = leader_T
        self.ur5e_p0 = T_ur[:3, 3].copy()
        self.ur5e_R0 = T_ur[:3, :3].copy()
        self.q_rest = np.array(q)
        self.filtered_d[:] = 0.0
        self.filtered_v[:] = 0.0
        self.needs_reanchor = False
        # The arm was stopped throughout the refusal, so the slew limiter must
        # ramp from zero. Leaving a stale non-zero origin here would let the
        # first command after recovery start part-way up.
        self.last_q_dot = np.zeros(len(UR5E_JOINTS))
        self.get_logger().info(
            'Re-anchored after a refusal; resuming from the current pose.',
            throttle_duration_sec=2.0)

    def _retare_srv(self, request, response):
        self.tare()
        # Resuming here is what ~/stop's reply promises. tare() only re-anchors
        # the poses; without this the bridge stays stopped until the node is
        # restarted, and the service still reports success.
        resumed = not self.streaming
        self.streaming = True
        response.success = True
        response.message = 'Re-tared and resumed.' if resumed else 'Re-tared.'
        return response

    def _stop_srv(self, request, response):
        self.streaming = False
        self.publish_zero_velocity()
        response.success = True
        response.message = 'Stopped. Call ~/retare to resume.'
        return response

    # ------------------------------------------------------------- streaming

    def publish_zero_velocity(self):
        msg = Float64MultiArray()
        msg.data = [0.0] * len(UR5E_JOINTS)
        self.command_pub.publish(msg)
        # Deliberately not slew-limited: a stop that ramps is not a stop.
        # Resetting the ramp origin also stops the limiter from treating the
        # next command as a small step away from a stale non-zero velocity.
        self.last_q_dot[:] = 0.0

    def _leader_stale(self):
        if self.last_leader_time is None:
            return True
        age = (self.get_clock().now() - self.last_leader_time).nanoseconds * 1e-9
        return age > LEADER_WATCHDOG_TIMEOUT_SEC

    def _publish_diag(self, cond, sing_scale, qdot_norm, status,
                      n_vel_clamped=0, n_slew_clamped=0):
        """Per-tick diagnostics.

        [cond(J), singularity scale, |q_dot|, status, n_vel_clamped,
         n_slew_clamped]

        status: 0 ok, 1 leader stale, 2 state/FK error, 3 singularity refusal.
        The two clamp counts are how many joints hit the velocity and slew-rate
        limits on this tick. A clamped tick is not a refusal and still reports
        status 0, so without these a saturated run is indistinguishable from a
        clean one.
        Published on refusal paths too, not just on complete ticks -- a run in
        which the follower was refused or scaled down has to be identifiable in
        the recording afterwards, and a tick that publishes nothing is
        indistinguishable from a dropped message.
        """
        m = Float64MultiArray()
        m.data = [float(cond), float(sing_scale), float(qdot_norm), float(status),
                  float(n_vel_clamped), float(n_slew_clamped)]
        self.diag_pub.publish(m)

    def _stream_callback(self):
        if not self.streaming:
            return
        if self._leader_stale():
            self.get_logger().warn('Leader stale - zero velocity.', throttle_duration_sec=1.0)
            self.needs_reanchor = True
            self.publish_zero_velocity()
            self._publish_diag(float('nan'), float('nan'), 0.0, 1)
            return

        try:
            leader_T = self.leader_fk.fk(self._leader_angles())
            q = self._ur5e_angles()
        except KeyError:
            self.needs_reanchor = True
            self.publish_zero_velocity()
            self._publish_diag(float('nan'), float('nan'), 0.0, 2)
            return

        if self.needs_reanchor:
            self._reanchor(leader_T, q)

        # --- leader displacement from tare
        d_leader = leader_T[:3, 3] - self.leader_T0[:3, 3]
        if np.linalg.norm(d_leader) < POSITION_DEADBAND_M:
            d_leader = np.zeros(3)
        d_leader = np.array([
            LEADER_DIRECTION_SIGN * d_leader[0],
            LEADER_DIRECTION_SIGN * d_leader[1],
            LEADER_VERTICAL_DIRECTION_SIGN * d_leader[2],
        ])
        raw_d = self.frame_rot @ d_leader * self.scale

        # --- spring-damper filter; filtered_v is a clean feedforward velocity
        dt = 1.0 / self.rate_hz
        if self.use_prefilter:
            wn = 2.0 * math.pi * FILTER_NATURAL_FREQ_HZ
            accel = (wn ** 2) * (raw_d - self.filtered_d) \
                - 2.0 * FILTER_DAMPING_RATIO * wn * self.filtered_v
            self.filtered_v += accel * dt
            self.filtered_d += self.filtered_v * dt
        else:
            # Raw displacement straight through, differentiated for the
            # feedforward term. This is the unsmoothed input the earlier study's
            # position pipeline received, and holding it fixed while changing
            # only the controller is what isolates the two factors that study
            # had to vary together.
            prev = self.filtered_d.copy()
            self.filtered_d = raw_d.copy()
            self.filtered_v = (raw_d - prev) * self.rate_hz

        # --- Cartesian velocity: feedforward + proportional TCP error
        target_p = self.ur5e_p0 + self.filtered_d
        T_actual = ur5e_fk(q, self.dh_table)
        actual_p = T_actual[:3, 3]
        v_lin = self.filtered_v + TCP_CORRECTION_GAIN * (target_p - actual_p)
        v_lin = _clamp_norm(v_lin, MAX_LINEAR_VEL_M_S)

        if self.use_orientation:
            R_rel = leader_T[:3, :3] @ self.leader_T0[:3, :3].T
            R_rel = self.frame_rot @ R_rel @ self.frame_rot.T
            if ORIENTATION_SCALE != 1.0:
                R_rel = _rotvec_to_matrix(
                    rotation_error(np.eye(3), R_rel) * ORIENTATION_SCALE)
            err = rotation_error(T_actual[:3, :3], R_rel @ self.ur5e_R0)
            if np.linalg.norm(err) < ORIENTATION_DEADBAND_RAD:
                err = np.zeros(3)
            v_ang = _clamp_norm(ORIENTATION_CORRECTION_GAIN * err, MAX_ANGULAR_VEL_RAD_S)
            v_cart = np.concatenate([v_lin, v_ang])
        else:
            v_ang = np.zeros(3)
            v_cart = v_lin

        # --- damped least squares
        J = ur5e_jacobian(q, self.dh_table, position_only=not self.use_orientation)
        J_pinv = damped_pinv(J, DLS_DAMPING)
        q_dot = J_pinv @ v_cart

        # --- null-space bias toward the tare posture (position-only has 3 spare DOF)
        if NULL_SPACE_GAIN and not self.use_orientation:
            q_ns = NULL_SPACE_GAIN * (self.q_rest - np.array(q))
            q_dot = q_dot + (np.eye(6) - J_pinv @ J) @ q_ns

        # --- safety: singularity scaling, then joint limit avoidance, then clamp
        sing_scale, cond = singularity_scaling(J)
        if sing_scale == 0.0:
            self.get_logger().warn(
                f'Refusing to move: cond(J)={cond:.1f}. Jog the arm to a better pose.',
                throttle_duration_sec=2.0)
            self.needs_reanchor = True
            self.publish_zero_velocity()
            self._publish_diag(cond, 0.0, 0.0, 3)
            return
        q_dot = q_dot * sing_scale
        q_dot_pre_limit = q_dot.copy()
        q_dot = joint_limit_scaling(q, q_dot)
        q_dot = np.clip(q_dot, -MAX_JOINT_VEL_RAD_S, MAX_JOINT_VEL_RAD_S)

        # Slew-rate limit, applied last so nothing downstream can reintroduce a
        # step. Bounds commanded acceleration; the velocity clamp above bounds
        # only speed.
        max_step = MAX_JOINT_ACCEL_RAD_S2 / self.rate_hz
        q_dot_pre_slew = q_dot.copy()
        q_dot = self.last_q_dot + np.clip(
            q_dot - self.last_q_dot, -max_step, max_step)
        self.last_q_dot = q_dot.copy()

        # Saturation counts. These are NOT refusals -- the tick completes and
        # reports status 0 -- but a clamped tick means the follower was asked
        # for more than it is allowed to deliver, so the tracking error it
        # produces measures the clamp rather than the retargeting. Run 01 was
        # 29% velocity-clamped and looked perfectly clean without this.
        n_vel_clamped = int(np.sum(np.abs(q_dot_pre_limit) > MAX_JOINT_VEL_RAD_S))
        n_slew_clamped = int(np.sum(
            np.abs(q_dot_pre_slew - self.last_q_dot) > 1e-9))

        if not self.dry_run:
            if self.pipeline == 'velocity':
                msg = Float64MultiArray()
                msg.data = q_dot.tolist()
                self.command_pub.publish(msg)
            else:
                # Integrate the same solve to a joint position and hand it to the
                # trajectory controller as a fresh goal every tick, which then
                # re-plans toward it each cycle. That per-cycle re-planning is the
                # behaviour under test, so no interpolation is done here.
                q_cmd = q + q_dot * dt
                traj = JointTrajectory()
                traj.joint_names = list(UR5E_JOINTS)
                pt = JointTrajectoryPoint()
                pt.positions = q_cmd.tolist()
                pt.time_from_start.sec = 0
                pt.time_from_start.nanosec = int(dt * 1e9)
                traj.points = [pt]
                self.traj_pub.publish(traj)

        # Published on every tick, including dry runs, so a recording captures
        # the retargeting even when the follower is not being driven.
        tmsg = Float64MultiArray(); tmsg.data = target_p.tolist()
        self.target_pub.publish(tmsg)
        amsg = Float64MultiArray(); amsg.data = actual_p.tolist()
        self.actual_pub.publish(amsg)
        self._publish_diag(cond, sing_scale, np.linalg.norm(q_dot), 0,
                           n_vel_clamped, n_slew_clamped)

        self.get_logger().info(
            f'target=[{target_p[0]:+.3f},{target_p[1]:+.3f},{target_p[2]:+.3f}] '
            f'actual=[{actual_p[0]:+.3f},{actual_p[1]:+.3f},{actual_p[2]:+.3f}] '
            f'|qd|={np.linalg.norm(q_dot):.3f} cond={cond:.0f} scale={sing_scale:.2f}',
            throttle_duration_sec=0.5)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SO101UR5eTeleopBridge()
        node.wait_for_first_states()
        node.tare()
        node.activate_velocity_controller()
        node.start_streaming()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            try:
                node.streaming = False
                node.publish_zero_velocity()
                node.get_logger().info('Zero velocity published.')
            except Exception as exc:
                node.get_logger().warn(f'Could not zero velocity: {exc}')
            try:
                node.restore_safe_controller()
            except Exception as exc:
                node.get_logger().warn(f'Could not restore controller: {exc}')
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
