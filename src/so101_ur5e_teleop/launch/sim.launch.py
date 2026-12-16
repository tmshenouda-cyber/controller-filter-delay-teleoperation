#!/usr/bin/env python3
"""Teleoperation against a MOCK UR5e -- no robot on the network.

Identical to teleop.launch.py except the UR driver runs with
use_mock_hardware:=true, so ros2_control instantiates a simulated joint
interface instead of connecting to a controller at an IP. Everything above that
layer is the real thing: real controllers, real /joint_states, and the bridge's
own damped-least-squares IK with its singularity and joint-limit protection.

Use this to validate the parts of the system that are purely kinematic, which
is most of what needs tuning:

  * frame alignment       (frame_rotation_rad)
  * direction signs       (LEADER_*_DIRECTION_SIGN in config/IK.py)
  * workspace scale       (workspace_scale)
  * orientation tracking  (enable_orientation)
  * DLS behaviour at your gains (DLS_DAMPING, NULL_SPACE_GAIN)

What this does NOT test, and what you still need the real arm for: network
latency to the UR controller, the controller's own trajectory scaling, actual
arm dynamics and payload, and e-stop/protective-stop behaviour.

The leader is real hardware in both cases -- only the follower is mocked.

    ros2 launch so101_ur5e_teleop sim.launch.py

Then watch the UR5e move in RViz as you move the leader by hand.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            SetEnvironmentVariable, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (LaunchConfiguration, PathJoinSubstitution,
                                  PythonExpression)
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

# Same single-source-of-truth reason as teleop.launch.py: a hardcoded default
# here silently overrides config/IK.py.
from so101_ur5e_teleop.config.IK import FRAME_ROTATION_RAD



def generate_launch_description():
    pkg_share = get_package_share_directory('so101_ur5e_teleop')

    args = [
        DeclareLaunchArgument(
            'leader_port',
            default_value='/dev/ttyACM0'),
        DeclareLaunchArgument(
            'leader_urdf',
            default_value=os.path.join(pkg_share, 'urdf', 'so101_leader.urdf')),
        DeclareLaunchArgument('workspace_scale', default_value='1.0'),
        DeclareLaunchArgument('enable_orientation', default_value='false'),
        DeclareLaunchArgument(
            'frame_rotation_rad', default_value=str(FRAME_ROTATION_RAD),
            description='Defaults to FRAME_ROTATION_RAD in config/IK.py.'),
        DeclareLaunchArgument(
            'dry_run', default_value='false',
            description='Compute and log without publishing. Safe even in sim '
                        'while you are still checking directions.'),
        DeclareLaunchArgument(
            'use_leader_hardware', default_value='true',
            description='Set false to skip the Feetech node entirely, e.g. to '
                        'publish leader JointStates by hand for a unit test.'),
        DeclareLaunchArgument(
            'use_rviz', default_value='true',
            description='Set false for headless runs (CI, scripted checks).'),
        DeclareLaunchArgument(
            'use_moveit', default_value='false',
            description='Source RViz from ur_moveit instead of the UR driver. '
                        'Off by default -- nothing in the control path uses '
                        'MoveIt. Kept in step with teleop.launch.py so sim and '
                        'real bring up the same set of nodes.'),
    ]

    # See teleop.launch.py: exactly one thing owns RViz.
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
            # Ignored when mocking, but the launch file still requires it.
            'robot_ip': '0.0.0.0',
            'use_mock_hardware': 'true',
            'launch_rviz': driver_rviz,
            # The bridge does its own IK and emits joint VELOCITIES.
            'initial_joint_controller': 'forward_velocity_controller',
        }.items(),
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
        condition=IfCondition(LaunchConfiguration('use_leader_hardware')),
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
            'dry_run': LaunchConfiguration('dry_run'),
        }],
    )

    # No gripper bridge here: the 2F-85 is not wired up, and mock hardware has
    # no gripper to drive.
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
        TimerAction(period=8.0, actions=[teleop_bridge]),
    ])
