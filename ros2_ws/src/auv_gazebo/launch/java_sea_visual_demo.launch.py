#!/usr/bin/env python3
"""Launch Java Sea offshore world with animated Trochoid waves and DAVE currents.

Works across both Gazebo Harmonic (gz-sim8) and Gazebo Jetty (gz-sim10) without
requiring compiled C++ wave shader plugins.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    ExecuteProcess,
    OpaqueFunction,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context, *args, **kwargs):
    gazebo_share = get_package_share_directory('auv_gazebo')
    preset = LaunchConfiguration('java_sea_preset').perform(context)
    headless = LaunchConfiguration('headless').perform(context).lower() in ('true', '1')
    camera_preview = LaunchConfiguration('camera_preview').perform(context).lower() in ('true', '1')
    seed = int(LaunchConfiguration('seed').perform(context))
    marine_life = LaunchConfiguration('marine_life').perform(context).lower() in ('true', '1')
    marine_life_preset = LaunchConfiguration('marine_life_preset').perform(context).strip()
    world_path = os.path.join(gazebo_share, 'worlds', 'java_sea_offshore.sdf')

    gz_cmd = ['gz', 'sim', '-r']
    if headless:
        gz_cmd.append('-s')
    elif camera_preview:
        gz_cmd.extend(['--gui-config', os.path.join(gazebo_share, 'config', 'camera_preview_gui.config')])
    gz_cmd.append(world_path)

    return [
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.join(gazebo_share, 'models')),
        ExecuteProcess(cmd=gz_cmd, output='screen'),
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='java_sea_wave_bridge',
            output='screen',
            arguments=[
                '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
                '/environment/ocean_current@geometry_msgs/msg/Vector3]gz.msgs.Vector3d',
                '/world/submerged_pier_inspection/create@ros_gz_interfaces/srv/SpawnEntity',
                '/world/submerged_pier_inspection/remove@ros_gz_interfaces/srv/DeleteEntity',
                '/world/submerged_pier_inspection/set_pose@ros_gz_interfaces/srv/SetEntityPose',
            ],
        ),
        Node(
            package='auv_gazebo',
            executable='current_disturbance_node.py',
            name='current_disturbance',
            output='screen',
            parameters=[{
                'use_sim_time': True,
                'scenario': 'E3',
                'offshore_physics': True,
                'java_sea_preset': preset,
                'seed': seed,
                'log_file': '/tmp/java_sea_offshore_current.csv',
            }],
        ),
        Node(
            package='auv_gazebo',
            executable='wave_surface_animator.py',
            name='wave_surface_animator',
            output='screen',
            parameters=[{
                'use_sim_time': True,
                'java_sea_preset': preset,
                'update_rate_hz': 15.0,
                'seed': seed,
            }],
        ),
    ] + (
        [
            Node(
                package='auv_gazebo',
                executable='marine_life_manager_node.py',
                name='marine_life_manager',
                output='screen',
                parameters=[{
                    'use_sim_time': True,
                    'enabled': True,
                    'preset': marine_life_preset,
                    'random_seed': seed,
                }],
            )
        ]
        if marine_life
        else []
    )


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'java_sea_preset',
            default_value='java_sea_west_monsoon',
            description='java_sea_transition, java_sea_west_monsoon, or java_sea_east_monsoon',
        ),
        DeclareLaunchArgument(
            'headless',
            default_value='false',
            description='Set true for server-only mode without Gazebo GUI',
        ),
        DeclareLaunchArgument(
            'camera_preview',
            default_value='true',
            description='Show top-right front-camera POV box in Gazebo GUI',
        ),
        DeclareLaunchArgument('seed', default_value='42'),
        DeclareLaunchArgument('marine_life', default_value='true', description='Enable dynamic marine life obstacles.'),
        DeclareLaunchArgument('marine_life_preset', default_value='standard', description='decorative, standard, stress_test, or controlled_encounter.'),
        OpaqueFunction(function=launch_setup),
    ])
