#!/usr/bin/env python3
"""Look at the SO-101 leader URDF. No servos, no UR5e, nothing moves.

    ros2 launch so101_ur5e_teleop view_leader.launch.py

Sliders drive the joints instead of the hardware, so this works with the leader
unplugged. Use it to check the model itself -- mesh paths, link geometry, joint
axes and limits -- separately from whether the servo bus is telling the truth.
Once the arm is connected, leader_only.launch.py shows the same model driven by
the real joint angles, which is the test that catches a wrong DIRECTION_SIGN.

Passing the URDF as a node parameter on the command line does NOT work:

    ros2 run robot_state_publisher robot_state_publisher \\
        --ros-args -p robot_description:="$(cat so101_leader.urdf)"

rcl parses -p values as YAML, and multi-line XML is not a valid YAML scalar, so
it aborts in rcl/arguments.c before the node starts. Command(['cat ', path])
inside a launch file is the way around it -- same trick leader_only.launch.py
uses.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory('so101_ur5e_teleop')

    args = [
        DeclareLaunchArgument(
            'leader_urdf',
            default_value=os.path.join(pkg_share, 'urdf', 'so101_leader.urdf'),
            description='URDF to display. Point this at a candidate file to '
                        'inspect it before making it the package default.'),
        DeclareLaunchArgument(
            'use_gui', default_value='true',
            description='Set false to drop the sliders, e.g. when something '
                        'else is publishing /joint_states.'),
        DeclareLaunchArgument(
            'use_rviz', default_value='true',
            description='Set false for a headless check that the URDF parses '
                        'and robot_state_publisher accepts it.'),
    ]

    # robot_state_publisher turns joint angles into the TF tree RViz draws from.
    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            # value_type=str is required, not decoration. Without it launch
            # hands the URDF text to the YAML parser, which rejects multi-line
            # XML and kills the launch before robot_state_publisher starts.
            'robot_description': ParameterValue(
                Command(['cat ', LaunchConfiguration('leader_urdf')]),
                value_type=str),
        }],
    )

    # Without this nothing publishes /joint_states, and RViz reports missing
    # transforms for every movable joint instead of drawing the arm.
    jsp_gui = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        name='joint_state_publisher_gui',
        output='screen',
        condition=IfCondition(LaunchConfiguration('use_gui')),
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', os.path.join(pkg_share, 'config', 'view_leader.rviz')],
        condition=IfCondition(LaunchConfiguration('use_rviz')),
    )

    # The VS Code snap exports GTK_PATH=/snap/code/<rev>/usr/lib/.../gtk-3.0.
    # Qt's GTK theme plugin then loads snap GTK modules, which pull in snap's
    # libpthread against the system libc, and every GUI node dies with
    #   symbol lookup error: libpthread.so.0: undefined symbol: __libc_pthread_init
    # Emptying it restores the default module search path. Outside the snap
    # GTK_PATH is normally unset, so this is a no-op there.
    gtk_fix = SetEnvironmentVariable('GTK_PATH', '')

    return LaunchDescription(args + [gtk_fix, rsp, jsp_gui, rviz])
