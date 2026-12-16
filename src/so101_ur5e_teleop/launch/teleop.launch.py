#!/usr/bin/env python3
"""Full SO-101 -> UR5e teleoperation stack.

Brings up, in order:
  1. ur_robot_driver           (real UR5e over the network, + its own RViz)
  2. so101_leader_publisher    (Feetech bus -> JointState)
  3. teleop_bridge             (FK -> retarget -> DLS IK -> joint velocities)
  4. robotiq_gripper_bridge    (trigger -> 2F-85), optional

There is no MoveIt Servo, and by default no MoveIt at all. The bridge does its
own damped-least-squares IK and publishes joint velocities to
forward_velocity_controller. The UR driver's own RViz config shows the arm, so
the digital twin costs nothing extra; use_moveit:=true swaps in ur_moveit if you
want the planning scene, and use_rviz:=false runs headless.

Bring this up in stages the first time -- see the README at the repository root. Launching everything
at once against a real arm before directions are verified is how you find out
your frame rotation is wrong at full speed.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            SetEnvironmentVariable, TimerAction)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    Command, LaunchConfiguration, PathJoinSubstitution, PythonExpression,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

# The design rule is that all tuning lives in config/IK.py. A launch file that
# hardcodes its own default for a tuning constant quietly breaks that promise:
# the value passed here wins over the node's declared default, so editing IK.py
# appeared to do nothing when launched (and worked when run with ros2 run,
# which is worse than either behaviour alone). Import the value instead, so
# there is exactly one place to change it.
from so101_ur5e_teleop.config.IK import FRAME_ROTATION_RAD, WORKSPACE_SCALE



def generate_launch_description():
    pkg_share = get_package_share_directory('so101_ur5e_teleop')

    args = [
        DeclareLaunchArgument(
            'robot_ip', default_value='192.168.56.101',
            description='IP address of the UR5e controller.'),
        DeclareLaunchArgument(
            'leader_port',
            default_value='/dev/ttyACM0',
            description='Serial port of the SO-101 leader.'),
        DeclareLaunchArgument(
            'leader_urdf',
            default_value=os.path.join(pkg_share, 'urdf', 'so101_leader.urdf'),
            description='Path to the SO-101 LEADER urdf (not the follower).'),
        DeclareLaunchArgument(
            'workspace_scale', default_value=str(WORKSPACE_SCALE),
            description='Leader displacement multiplier into UR5e workspace. '
                        'Defaults to config/IK.py so the launch cannot silently '
                        'disagree with the value the analysis assumes.'),
        DeclareLaunchArgument(
            'enable_orientation', default_value='false',
            description='Track leader orientation too (6x6 Jacobian). Off by '
                        'default: position-only keeps 3 redundant DOF and is far '
                        'better conditioned. Turn on once position tracking is good.'),
        DeclareLaunchArgument(
            'frame_rotation_rad', default_value=str(FRAME_ROTATION_RAD),
            description='Rotation about vertical aligning leader frame to the '
                        'UR5e base. Defaults to FRAME_ROTATION_RAD in '
                        'config/IK.py, so edit it there; pass this argument '
                        'only to override for one run.'),
        DeclareLaunchArgument(
            'pipeline', default_value='velocity',
            description="Follower command path: 'velocity' (prefiltered forward "
                        "velocity controller) or 'position' (integrated to joint "
                        "positions, sent as trajectory goals that the controller "
                        "re-plans toward each cycle)."),
        DeclareLaunchArgument(
            'use_prefilter', default_value='true',
            description='Spring-damper prefilter on the leader signal. Hold this '
                        'fixed while changing pipeline to isolate the controller; '
                        'set false to reproduce the unsmoothed default input.'),
        DeclareLaunchArgument(
            'use_fake_leader', default_value='false',
            description='Suppress the hardware leader publisher so tools/fake_leader '
                        'can drive the same topic. Both at once would fight over it.'),
        DeclareLaunchArgument(
            'dry_run', default_value='false',
            description='Compute and log twists without publishing them.'),
        DeclareLaunchArgument(
            'use_gripper', default_value='true',
            description='Start the Robotiq 2F-85 bridge, AND put the UR driver '
                        'into tool-communication mode so the bridge has a '
                        'serial port to talk to. One switch, because the bridge '
                        'is useless without the forwarder and the forwarder is '
                        'pointless without the bridge.'),
        # The gripper hangs off the UR wrist RS-485. ur_control.launch.py runs
        # socat to forward that over TCP 54321 into a PTY. Defaults are the
        # 2F-85's: 115200 8N1 on 24 V.
        DeclareLaunchArgument('tool_device_name', default_value='/tmp/ttyUR'),
        DeclareLaunchArgument('tool_voltage', default_value='24'),
        DeclareLaunchArgument('tool_baud_rate', default_value='115200'),
        DeclareLaunchArgument('tool_parity', default_value='0'),
        DeclareLaunchArgument('tool_stop_bits', default_value='1'),
        # NOTE the name. This must NOT be called "kinematics_params_file".
        #
        # ur_rsp.launch.py (pulled in by ur_control.launch.py) declares its own
        # "kinematics_params_file" and defaults it to
        # ur_description/config/<ur_type>/default_kinematics.yaml. Launch
        # configurations propagate down into included launch files, so declaring
        # the same name here with an empty default silently overrode theirs.
        # The result was xacro being called with "kinematics_params:=" empty,
        # falling back to its own ur_type default of "urXe", and dying with
        # "config/urXe/default_kinematics.yaml doesn't exist" -- an error that
        # points nowhere near the actual cause.
        DeclareLaunchArgument(
            'ur_calibration_file', default_value='',
            description='ur_calibration YAML for this specific UR5e. Leave '
                        'empty to use nominal kinematics. Strongly recommended '
                        'for real hardware: nominal is off by a few mm.'),
        DeclareLaunchArgument(
            'use_rviz', default_value='true',
            description='Show the UR5e in RViz. false runs headless.'),
        DeclareLaunchArgument(
            'use_moveit', default_value='false',
            description='Source RViz from ur_moveit instead of the UR driver. '
                        'Off by default: nothing in the control path uses '
                        'MoveIt, so it is a large dependency bought for a '
                        'RobotModel display the driver already provides. Turn '
                        'on if you want the planning scene or motion planning '
                        'panel alongside teleop.'),
        DeclareLaunchArgument(
            'launch_ur_driver', default_value='true',
            description='Set false if the UR driver is already running.'),
    ]

    # Nominal kinematics for a UR5e, used unless a calibration file is given.
    nominal_kinematics = os.path.join(
        get_package_share_directory('ur_description'),
        'config', 'ur5e', 'default_kinematics.yaml')

    # "<calibration> or <nominal>" evaluated as Python: an empty calibration
    # argument falls back to nominal, a non-empty one wins.
    kinematics_params = PythonExpression([
        "'", LaunchConfiguration('ur_calibration_file'), "' or '", nominal_kinematics, "'",
    ])

    # Exactly one thing owns RViz. Without use_moveit the UR driver shows the
    # arm itself (ur_description/rviz/view_robot.rviz) and MoveIt never starts;
    # with it, ur_moveit owns the window as before. Letting both launch would
    # put two RViz instances on the same robot_description.
    driver_rviz = PythonExpression([
        "'true' if '", LaunchConfiguration('use_rviz'), "' == 'true' and '",
        LaunchConfiguration('use_moveit'), "' != 'true' else 'false'",
    ])
    moveit_wanted = PythonExpression([
        "'", LaunchConfiguration('use_rviz'), "' == 'true' and '",
        LaunchConfiguration('use_moveit'), "' == 'true'",
    ])

    ur_driver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('ur_robot_driver'), 'launch', 'ur_control.launch.py'])),
        launch_arguments={
            'ur_type': 'ur5e',
            'robot_ip': LaunchConfiguration('robot_ip'),
            'kinematics_params_file': kinematics_params,
            'launch_rviz': driver_rviz,
            # The bridge does its own IK and emits joint VELOCITIES.
            'initial_joint_controller': 'forward_velocity_controller',
            # Tied to use_gripper: without this there is no tool_device_name,
            # and robotiq_gripper_bridge exits immediately on a missing port.
            'use_tool_communication': LaunchConfiguration('use_gripper'),
            'tool_voltage': LaunchConfiguration('tool_voltage'),
            'tool_baud_rate': LaunchConfiguration('tool_baud_rate'),
            'tool_parity': LaunchConfiguration('tool_parity'),
            'tool_stop_bits': LaunchConfiguration('tool_stop_bits'),
            'tool_device_name': LaunchConfiguration('tool_device_name'),
        }.items(),
        condition=IfCondition(LaunchConfiguration('launch_ur_driver')),
    )

    ur_moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('ur_moveit_config'), 'launch', 'ur_moveit.launch.py'])),
        launch_arguments={
            'ur_type': 'ur5e',
            'launch_rviz': LaunchConfiguration('use_rviz'),
        }.items(),
        condition=IfCondition(moveit_wanted),
    )

    leader_publisher = Node(
        package='so101_ur5e_teleop',
        executable='so101_leader_publisher',
        name='so101_leader_publisher',
        output='screen',
        condition=UnlessCondition(LaunchConfiguration('use_fake_leader')),
        parameters=[{
            'port': LaunchConfiguration('leader_port'),
            'baudrate': 1000000,
            'publish_rate_hz': 100.0,
        }],
    )

    teleop_bridge = Node(
        package='so101_ur5e_teleop',
        executable='teleop_bridge',
        name='so101_ur5e_teleop_bridge',
        output='screen',
        parameters=[{
            'leader_urdf': LaunchConfiguration('leader_urdf'),
            'workspace_scale': LaunchConfiguration('workspace_scale'),
            'enable_orientation': LaunchConfiguration('enable_orientation'),
            'frame_rotation_rad': LaunchConfiguration('frame_rotation_rad'),
            'pipeline': LaunchConfiguration('pipeline'),
            'use_prefilter': LaunchConfiguration('use_prefilter'),
            'dry_run': LaunchConfiguration('dry_run'),
        }],
    )

    gripper_bridge = Node(
        package='so101_ur5e_teleop',
        executable='robotiq_gripper_bridge',
        name='robotiq_gripper_bridge',
        output='screen',
        parameters=[{
            # Must match tool_device_name above -- this is the PTY socat makes.
            'port': LaunchConfiguration('tool_device_name'),
            'baudrate': LaunchConfiguration('tool_baud_rate'),
        }],
        condition=IfCondition(LaunchConfiguration('use_gripper')),
    )

    # The bridge tares against the UR5e's current pose, so it must not start
    # before /joint_states is flowing. It waits for topics on its own; the delay
    # just keeps the startup logs readable.
    delayed_bridge = TimerAction(period=8.0, actions=[teleop_bridge])

    # The gripper bridge is on a SHORTER timer, and the difference matters.
    # The ToolCommForwarder URCap drops its TCP session when nothing talks on
    # it -- measured at ~6 s on this rig -- and socat exits with it, deleting
    # /tmp/ttyUR. Sharing the teleop bridge's 8 s delay meant the gripper node
    # opened a port that had been torn down two seconds earlier, and reported a
    # missing device as though the URCap were never installed.
    #
    # socat creates the PTY immediately at launch, so there is nothing to wait
    # for; 3 s is only to let the driver's own startup logs land first. Once
    # the node is up its 10 Hz status poll keeps the session alive indefinitely.
    delayed_gripper = TimerAction(period=3.0, actions=[gripper_bridge])

    # The gripper's own state publisher. Its description is rooted at tool0,
    # which the UR driver already publishes, so the two TF trees join with no
    # static transform and no frame prefix. Joint angles come from the gripper
    # bridge's own feedback, so the model tracks the real fingers rather than
    # the commanded value.
    gripper_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='gripper_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': ParameterValue(
                Command(['xacro ', os.path.join(
                    pkg_share, 'urdf', 'robotiq_2f85_on_tool0.urdf.xacro')]),
                value_type=str),
        }],
        remappings=[
            ('robot_description', '/gripper/robot_description'),
            ('joint_states', '/robotiq_gripper_bridge/joint_states'),
        ],
        condition=IfCondition(LaunchConfiguration('use_gripper')),
    )

    # The VS Code snap exports GTK_PATH=/snap/code/<rev>/usr/lib/.../gtk-3.0.
    # Qt's GTK theme plugin then loads snap GTK modules, which pull in snap's
    # libpthread against the system libc, and every GUI node dies with
    #   symbol lookup error: libpthread.so.0: undefined symbol: __libc_pthread_init
    # Emptying it restores the default module search path. Outside the snap
    # GTK_PATH is normally unset, so this is a no-op there.
    gtk_fix = SetEnvironmentVariable('GTK_PATH', '')

    return LaunchDescription(args + [
        gtk_fix,
        ur_driver,
        ur_moveit,
        leader_publisher,
        gripper_state_publisher,
        delayed_gripper,
        delayed_bridge,
    ])
