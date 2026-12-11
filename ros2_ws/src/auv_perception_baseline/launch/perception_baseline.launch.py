"""Launch file for auv_perception_baseline nodes (PIC: Anggota 4)."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory('auv_perception_baseline')
    default_params = os.path.join(pkg_share, 'config', 'perception_baseline.yaml')

    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    params_file = LaunchConfiguration('params_file')
    enable_detector = LaunchConfiguration('enable_detector')
    enable_pid = LaunchConfiguration('enable_pid')

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation clock (/clock)',
        ),
        DeclareLaunchArgument(
            'params_file',
            default_value=default_params,
            description='Path to perception_baseline YAML parameters',
        ),
        DeclareLaunchArgument(
            'enable_detector',
            default_value='true',
            description='Launch defect_detector_node',
        ),
        DeclareLaunchArgument(
            'enable_pid',
            default_value='true',
            description='Launch baseline_pid_node',
        ),
        Node(
            package='auv_perception_baseline',
            executable='defect_detector_node',
            name='defect_detector_node',
            output='screen',
            parameters=[params_file, {'use_sim_time': use_sim_time}],
            condition=IfCondition(enable_detector),
        ),
        Node(
            package='auv_perception_baseline',
            executable='baseline_pid_node',
            name='baseline_pid_node',
            output='screen',
            parameters=[params_file, {'use_sim_time': use_sim_time}],
            condition=IfCondition(enable_pid),
        ),
    ])
