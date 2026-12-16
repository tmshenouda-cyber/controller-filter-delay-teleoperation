#!/usr/bin/env python3
"""Add the SO-101 leader's digital twin to an already-running UR5e session.

Run this alongside the UR driver (or teleop.launch.py). It does not start the
leader driver, the UR driver, or anything on the control path -- it only adds
the display side, so it is safe to start and stop while teleoperation runs.

    ros2 launch so101_ur5e_teleop so101_twin.launch.py

Then in the RViz that is already open: Add -> RobotModel, set Description Topic
to /so101/robot_description and TF Prefix to so101. Or start a second RViz with
both arms already configured:

    ros2 launch so101_ur5e_teleop so101_twin.launch.py use_rviz:=true


Why this is not just another robot_state_publisher
--------------------------------------------------
Both URDFs name their root `base_link`. Publishing the leader's frames as-is
puts two different `base_link` frames on /tf, and TF resolves that by whichever
arrived last -- the two models jump around on top of each other, and the UR5e's
own frames get corrupted. Three things keep them apart:

  frame_prefix='so101/'   every leader frame becomes so101/<link>, so nothing
                          collides with the UR5e's frames.
  robot_description ->    the leader URDF goes on its own topic instead of
  /so101/robot_description  overwriting the UR5e's latched description.
  joint_states ->         subscribes straight to the leader driver's own topic,
  /so101_leader/...       so no relay is needed and /joint_states stays the
                          UR5e's alone.

A namespace would have been the obvious way to get the first two, but a
namespaced node also publishes to /so101/tf instead of /tf, which puts the twin
on a TF topic RViz is not reading. Explicit remappings avoid that entirely.

The static transform is what connects the leader's tree to the UR5e's. Without
it the two are disconnected graphs and RViz shows the leader nowhere at all.
Its default offset is a guess -- set parent_xyz to where the leader physically
sits relative to the UR5e base, or leave it if you only care about the pose.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

FRAME_PREFIX = 'so101/'


def generate_launch_description():
    pkg_share = get_package_share_directory('so101_ur5e_teleop')

    args = [
        DeclareLaunchArgument(
            'leader_urdf',
            default_value=os.path.join(pkg_share, 'urdf', 'so101_leader.urdf')),
        DeclareLaunchArgument(
            'leader_joint_states', default_value='/so101_leader/joint_states',
            description='Topic the leader driver publishes on.'),
        DeclareLaunchArgument(
            'parent_frame', default_value='base_link',
            description='UR5e frame to attach the leader to.'),
        # Separate scalars, because static_transform_publisher's --x/--y/--z
        # each take one float; a single "x y z" string is not accepted.
        DeclareLaunchArgument(
            'parent_x', default_value='0.0',
            description='Leader position relative to parent_frame, metres. '
                        'Display only -- nothing on the control path reads it.'),
        DeclareLaunchArgument('parent_y', default_value='0.6'),
        DeclareLaunchArgument('parent_z', default_value='0.0'),
        DeclareLaunchArgument(
            'parent_yaw', default_value='0.0',
            description='Leader heading relative to parent_frame, radians.'),
        DeclareLaunchArgument(
            'use_rviz', default_value='false',
            description='Start a second RViz showing both arms. Leave false if '
                        'the UR driver already opened one.'),
    ]

    leader_rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='so101_state_publisher',
        output='screen',
        parameters=[{
            # value_type=str or launch feeds multi-line XML to the YAML parser
            # and aborts before the node starts.
            'robot_description': ParameterValue(
                Command(['cat ', LaunchConfiguration('leader_urdf')]),
                value_type=str),
            'frame_prefix': FRAME_PREFIX,
        }],
        remappings=[
            ('robot_description', '/so101/robot_description'),
            ('joint_states', LaunchConfiguration('leader_joint_states')),
        ],
    )

    # Joins the leader's tree to the UR5e's. Uses the named arguments rather
    # than the positional form, which is deprecated and silently reorders yaw
    # and roll if you get it wrong.
    static_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='so101_base_anchor',
        output='screen',
        arguments=[
            '--frame-id', LaunchConfiguration('parent_frame'),
            '--child-frame-id', FRAME_PREFIX + 'base_link',
            '--x', LaunchConfiguration('parent_x'),
            '--y', LaunchConfiguration('parent_y'),
            '--z', LaunchConfiguration('parent_z'),
            '--yaw', LaunchConfiguration('parent_yaw'),
        ],
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2_twin',
        output='screen',
        arguments=['-d', os.path.join(pkg_share, 'config', 'teleop_twin.rviz')],
        condition=IfCondition(LaunchConfiguration('use_rviz')),
    )

    # See teleop.launch.py -- the VS Code snap's GTK_PATH kills GUI nodes.
    gtk_fix = SetEnvironmentVariable('GTK_PATH', '')

    return LaunchDescription(args + [gtk_fix, leader_rsp, static_tf, rviz])
