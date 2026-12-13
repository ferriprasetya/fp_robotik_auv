"""Launch file for Layer 3 Autonomy (PIC: Anggota 7).

Launches:
  - mission_planner_node (always)
  - sensor_processor_node (when controller == 'rl')
  - rl_policy_node (when controller == 'rl')
"""

from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    controller = LaunchConfiguration('controller')
    world_mode = LaunchConfiguration('world_mode')
    policy_model = LaunchConfiguration('policy_model')
    contract_path = LaunchConfiguration('contract_path')
    ground_truth_path = LaunchConfiguration('ground_truth_path')
    enable_lidar = ParameterValue(LaunchConfiguration('enable_lidar'), value_type=bool)

    is_rl = IfCondition(PythonExpression(["'", controller, "'.lower() == 'rl'"]))

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation clock (/clock)',
        ),
        DeclareLaunchArgument(
            'controller',
            default_value='rl',
            choices=['rl', 'pid'],
            description='Active high-level controller: rl (ONNX policy) or pid (baseline_pid_node)',
        ),
        DeclareLaunchArgument(
            'world_mode',
            default_value='oil_rig',
            choices=['oil_rig', 'submerged_pier'],
            description='World mode for waypoint generation',
        ),
        DeclareLaunchArgument(
            'policy_model',
            default_value='inspect_policy.onnx',
            description='ONNX model filename in auv_autonomy/models/ or absolute path',
        ),
        DeclareLaunchArgument(
            'contract_path',
            default_value='',
            description='Optional path to contracts/hydrodynamics_params.yaml',
        ),
        DeclareLaunchArgument(
            'ground_truth_path',
            default_value='',
            description='Optional path to evaluation/config/oil_rig_defect_ground_truth.json',
        ),
        DeclareLaunchArgument(
            'enable_lidar',
            default_value='true',
            description='Enable 360-deg LiDAR (40-dim obs) vs legacy 24-dim obs',
        ),
        Node(
            package='auv_autonomy',
            executable='mission_planner_node',
            name='mission_planner_node',
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time,
                'world_mode': world_mode,
                'ground_truth_path': ground_truth_path,
            }],
        ),
        Node(
            package='auv_autonomy',
            executable='sensor_processor_node',
            name='sensor_processor_node',
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time,
                'enable_lidar': enable_lidar,
            }],
            condition=is_rl,
        ),
        Node(
            package='auv_autonomy',
            executable='rl_policy_node',
            name='rl_policy_node',
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time,
                'model_path': policy_model,
                'contract_path': contract_path,
            }],
            condition=is_rl,
        ),
    ])
