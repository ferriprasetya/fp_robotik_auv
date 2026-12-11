import os
import shlex

from ament_index_python.packages import (
    get_package_prefix,
    get_package_share_directory,
)
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    ExecuteProcess,
    OpaqueFunction,
    TimerAction,
)
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def launch_setup(context, *args, **kwargs):
    package_share = get_package_share_directory("auv_description")
    sdf_file = os.path.join(package_share, "urdf", "bluerov2_heavy.sdf")
    xacro_file = os.path.join(package_share, "urdf", "bluerov2_heavy.urdf.xacro")

    start_gazebo = LaunchConfiguration("start_gazebo").perform(context).lower() in (
        "true",
        "1",
    )
    headless = LaunchConfiguration("headless").perform(context).lower() in (
        "true",
        "1",
    )
    world = LaunchConfiguration("world").perform(context)
    bridge_config = LaunchConfiguration("bridge_config").perform(context)
    use_sim_time = ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)
    spawn_x = LaunchConfiguration("spawn_x").perform(context)
    spawn_y = LaunchConfiguration("spawn_y").perform(context)
    spawn_z = LaunchConfiguration("spawn_z").perform(context)
    spawn_yaw = LaunchConfiguration("spawn_yaw").perform(context)
    spawn_delay = float(LaunchConfiguration("spawn_delay").perform(context))
    bridge_delay = float(LaunchConfiguration("bridge_delay").perform(context))

    actions = [
        AppendEnvironmentVariable(
            "GZ_SIM_SYSTEM_PLUGIN_PATH",
            os.path.join(get_package_prefix("auv_description"), "lib"),
        )
    ]

    if start_gazebo:
        command = ["gz", "sim", "-r"]
        if headless:
            command.append("-s")
        command.append(world)
        actions.append(ExecuteProcess(cmd=command, output="screen"))

    robot_description = Command(
        [FindExecutable(name="xacro"), " ", shlex.quote(xacro_file)]
    )

    actions.append(
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            output="screen",
            parameters=[
                {
                    "robot_description": robot_description,
                    "use_sim_time": use_sim_time,
                }
            ],
        )
    )

    spawn = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-name",
            "bluerov2_heavy",
            "-file",
            sdf_file,
            "-x",
            spawn_x,
            "-y",
            spawn_y,
            "-z",
            spawn_z,
            "-Y",
            spawn_yaw,
        ],
    )
    actions.append(TimerAction(period=spawn_delay, actions=[spawn]))

    if bridge_config:
        actions.append(
            TimerAction(
                period=spawn_delay + bridge_delay,
                actions=[
                    Node(
                        package="ros_gz_bridge",
                        executable="parameter_bridge",
                        output="screen",
                        parameters=[{"config_file": bridge_config}],
                    )
                ],
            )
        )

    return actions


def generate_launch_description():
    package_share = get_package_share_directory("auv_description")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "start_gazebo",
                default_value="false",
                description="Start a gz sim server/process from this launch file.",
            ),
            DeclareLaunchArgument(
                "headless",
                default_value="true",
                description="Run gz sim with -s (no GUI) when start_gazebo is true.",
            ),
            DeclareLaunchArgument(
                "world",
                default_value=os.path.join(package_share, "worlds", "auv_test.sdf"),
                description="World used when start_gazebo is true.",
            ),
            DeclareLaunchArgument(
                "bridge_config",
                default_value="",
                description="Optional ros_gz_bridge YAML config (A2 owns the full one).",
            ),
            DeclareLaunchArgument(
                "use_sim_time", default_value="true", description="Use Gazebo clock."
            ),
            DeclareLaunchArgument("spawn_x", default_value="0.0"),
            DeclareLaunchArgument("spawn_y", default_value="0.0"),
            DeclareLaunchArgument("spawn_z", default_value="0.0"),
            DeclareLaunchArgument("spawn_yaw", default_value="0.0", description="Initial yaw in radians."),
            DeclareLaunchArgument(
                "spawn_delay",
                default_value="2.0",
                description="Seconds to wait before calling ros_gz_sim create.",
            ),
            DeclareLaunchArgument(
                "bridge_delay",
                default_value="1.0",
                description="Seconds after spawn before starting ros_gz_bridge.",
            ),
            OpaqueFunction(function=launch_setup),
        ]
    )
