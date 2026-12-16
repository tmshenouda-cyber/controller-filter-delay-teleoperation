#!/usr/bin/env python3
"""Leader-side only: SO-101 servos -> JointState, no UR5e involved.

This is the bring-up step to run first. It lets you verify the servo bus, the
joint sign conventions, the zero offsets, and the leader FK without any
possibility of moving a real arm. Pair it with:

    ros2 topic echo /so101_leader/joint_states
    ros2 run so101_ur5e_teleop fk_check --ros-args -p leader_urdf:=<path>

Optionally publishes robot_state_publisher + RViz so you can watch the leader
model track the physical arm, which is the fastest way to catch a wrong
DIRECTION_SIGN or a mis-set zero offset.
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
            'leader_port',
            default_value='/dev/ttyACM0'),
        DeclareLaunchArgument(
            'leader_urdf',
            default_value=os.path.join(pkg_share, 'urdf', 'so101_leader.urdf')),
        DeclareLaunchArgument('use_rviz', default_value='true'),
    ]

    leader_publisher = Node(
        package='so101_ur5e_teleop',
        executable='so101_leader_publisher',
        name='so101_leader_publisher',
        output='screen',
        parameters=[{
            'port': LaunchConfiguration('leader_port'),
            'baudrate': 1000000,
            'publish_rate_hz': 100.0,
            # Remapped below into /joint_states so RViz picks it up directly.
            'joint_states_topic': '/so101_leader/joint_states',
        }],
    )

    # robot_state_publisher wants /joint_states; the leader publishes its own
    # namespaced topic so it never collides with the UR5e's.
    relay = Node(
        package='topic_tools',
        executable='relay',
        name='leader_joint_state_relay',
        arguments=['/so101_leader/joint_states', '/joint_states'],
        condition=IfCondition(LaunchConfiguration('use_rviz')),
        output='screen',
    )

    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            # value_type=str is required: launch otherwise feeds the URDF text
            # to the YAML parser, which rejects multi-line XML and aborts the
            # whole launch, RViz included.
            'robot_description': ParameterValue(
                Command(['cat ', LaunchConfiguration('leader_urdf')]),
                value_type=str),
        }],
        condition=IfCondition(LaunchConfiguration('use_rviz')),
    )

    # Same layout view_leader.launch.py uses, so the model is already on screen
    # with base_link fixed. Without -d, RViz opens empty and you have to add a
    # RobotModel display and point it at /robot_description by hand every run.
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

    return LaunchDescription(args + [gtk_fix, leader_publisher, relay, rsp, rviz])
