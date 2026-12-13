from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    config = PathJoinSubstitution([FindPackageShare('auv_control_lowlevel'), 'config'])
    clock = {'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)}
    contract = {'contract_path': ParameterValue(LaunchConfiguration('contract_path'), value_type=str)}
    return LaunchDescription([
        DeclareLaunchArgument('contract_path', description='Path to hydrodynamics_params.yaml'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('depth_type', default_value='pressure', choices=['pressure', 'pose']),
        DeclareLaunchArgument('stabilize_roll_pitch', default_value='true', choices=['true', 'false']),
        Node(package='auv_control_lowlevel', executable='ekf_fusion_node',
             parameters=[clock, contract, {'depth_type': LaunchConfiguration('depth_type')}],
             output='screen'),
        Node(package='robot_localization', executable='ekf_node', name='auv_ekf',
             parameters=[PathJoinSubstitution([config, 'ekf.yaml']), clock],
             remappings=[('odometry/filtered', '/odom/filtered')], output='screen'),
        Node(package='auv_control_lowlevel', executable='thruster_allocator_node',
             parameters=[PathJoinSubstitution([config, 'thruster_allocator.yaml']), clock, contract,
                         {'stabilize_roll_pitch': ParameterValue(
                             LaunchConfiguration('stabilize_roll_pitch'), value_type=bool)}],
             output='screen'),
        # ROS 2 Lyrical robot_localization >= 3.11 runs ekf_node as a lifecycle node;
        # auto-configure/activate it while remaining a no-op on Humble/Jazzy.
        TimerAction(
            period=2.0,
            actions=[
                ExecuteProcess(
                    cmd=[
                        'bash', '-c',
                        'if ros2 lifecycle get /auv_ekf >/dev/null 2>&1; then '
                        'ros2 lifecycle set /auv_ekf configure && '
                        'ros2 lifecycle set /auv_ekf activate; fi',
                    ],
                    output='screen',
                )
            ],
        ),
    ])
