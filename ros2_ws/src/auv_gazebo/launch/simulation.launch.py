#!/usr/bin/env python3
"""Start the underwater world, BlueROV2, bridge, and seeded current source."""

import json
import os

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context, *args, **kwargs):
    gazebo_share = get_package_share_directory("auv_gazebo")
    description_share = get_package_share_directory("auv_description")
    scenario = LaunchConfiguration("scenario").perform(context).upper()
    seed = int(LaunchConfiguration("seed").perform(context))
    trial_id = LaunchConfiguration("trial_id").perform(context)
    headless = LaunchConfiguration("headless").perform(context).lower() in ("true", "1")
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context).lower() in ("true", "1")
    offshore_physics = LaunchConfiguration("offshore_physics").perform(context).lower() in ("true", "1")
    java_sea_preset = LaunchConfiguration("java_sea_preset").perform(context).strip()
    camera_preview = LaunchConfiguration("camera_preview").perform(context).lower() in ("true", "1")
    log_file = LaunchConfiguration("current_log").perform(context)
    response_log = LaunchConfiguration("response_log").perform(context)
    if log_file.lower() == "auto":
        log_file = os.path.join(
            os.path.expanduser("~"), ".ros", "auv_gazebo",
            f"{scenario}_{trial_id}_seed_{seed}_current.csv",
        )
    if response_log.lower() == "auto":
        response_log = os.path.join(
            os.path.expanduser("~"), ".ros", "auv_gazebo",
            f"{scenario}_{trial_id}_seed_{seed}_robot_response.csv",
        )

    with open(os.path.join(gazebo_share, "config", "scenarios.json"), encoding="utf-8") as source:
        scenarios = json.load(source)
    if scenario not in scenarios:
        raise RuntimeError(f"Unknown scenario {scenario!r}; choose one of {', '.join(scenarios)}")
    scenario_config = scenarios[scenario]
    world = LaunchConfiguration("world").perform(context)
    world_path = os.path.join(gazebo_share, "worlds", world)
    # Face Crack_03 on the west leg of the rig, looking along +X.
    spawn = ("-17", "-9", "-6") if world == "oil_rig.sdf" else ("0.95", "0.0", "-3.65")
    bridge_path = os.path.join(gazebo_share, "config", "ros_gz_bridge.yaml")
    spawn_launch = os.path.join(description_share, "launch", "spawn_robot.launch.py")

    gazebo_command = ["gz", "sim", "-r"]
    if headless:
        gazebo_command.append("-s")
    elif camera_preview:
        gui_cfg = os.path.join(gazebo_share, "config", "camera_preview_gui.config")
        gazebo_command.extend(["--gui-config", gui_cfg])
    gazebo_command.append(world_path)

    spawn_arguments = {
        "start_gazebo": "false",
        "headless": str(headless).lower(),
        "world": world_path,
        "bridge_config": bridge_path,
        "use_sim_time": str(use_sim_time).lower(),
        "spawn_x": LaunchConfiguration("spawn_x").perform(context) or spawn[0],
        "spawn_y": LaunchConfiguration("spawn_y").perform(context) or spawn[1],
        "spawn_z": LaunchConfiguration("spawn_z").perform(context) or spawn[2],
        "spawn_yaw": LaunchConfiguration("spawn_yaw").perform(context),
        "spawn_delay": LaunchConfiguration("spawn_delay").perform(context),
    }

    actions = [
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", os.path.join(gazebo_share, "models")),
        AppendEnvironmentVariable(
            "GZ_SIM_SYSTEM_PLUGIN_PATH",
            os.path.join(get_package_prefix("auv_description"), "lib"),
        ),
        ExecuteProcess(cmd=gazebo_command, output="screen"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(spawn_launch),
            launch_arguments=spawn_arguments.items(),
        ),
        Node(
            package="auv_gazebo",
            executable="current_disturbance_node.py",
            name="current_disturbance",
            output="screen",
            parameters=[{
                "use_sim_time": use_sim_time,
                "scenario": scenario,
                "seed": seed,
                "trial_id": trial_id,
                "knot_period_s": float(scenario_config.get("knot_period_s", 8.0)),
                "constant_speed_mps": float(scenario_config.get("speed_mps", 0.5)),
                "constant_direction_deg": float(scenario_config.get("direction_deg", 90.0)),
                "min_speed_mps": float(scenario_config.get("min_speed_mps", 0.2)),
                "max_speed_mps": float(scenario_config.get("max_speed_mps", 0.6)),
                "offshore_physics": offshore_physics,
                "java_sea_preset": java_sea_preset,
                "log_file": log_file,
            }],
        ),
        Node(
            package="auv_gazebo",
            executable="dvl_stamp_relay.py",
            name="dvl_stamp_relay",
            output="screen",
            parameters=[{"use_sim_time": use_sim_time, "frame_id": "dvl_link"}],
        ),
        Node(
            package="auv_gazebo",
            executable="robot_response_recorder.py",
            name="robot_response_recorder",
            output="screen",
            parameters=[{"output_file": response_log}],
        ),
    ]
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("scenario", default_value="E1", description="E1 calm, E2 constant, E3 dynamic, or E4 dynamic ablation profile."),
        DeclareLaunchArgument("world", default_value="submerged_pier.sdf",
                              choices=["submerged_pier.sdf", "oil_rig.sdf"]),
        DeclareLaunchArgument("headless", default_value="true", description="Use Gazebo server-only mode."),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("offshore_physics", default_value="false", description="Enable DAVE stratified current, Gauss-Markov turbulence, and 3D orbital waves."),
        DeclareLaunchArgument("java_sea_preset", default_value="", description="Optional Copernicus Java Sea preset (java_sea_transition, java_sea_west_monsoon, java_sea_east_monsoon)."),
        DeclareLaunchArgument("camera_preview", default_value="true", description="Show top-right front-camera POV box in Gazebo GUI."),
        DeclareLaunchArgument("seed", default_value="1", description="Seed for reproducible E3/E4 current profile."),
        DeclareLaunchArgument("trial_id", default_value="trial_001"),
        DeclareLaunchArgument("spawn_x", default_value=""),
        DeclareLaunchArgument("spawn_y", default_value=""),
        DeclareLaunchArgument("spawn_z", default_value=""),
        DeclareLaunchArgument("spawn_yaw", default_value="0.0", description="Initial robot yaw in radians."),
        DeclareLaunchArgument("spawn_delay", default_value="3.0"),
        DeclareLaunchArgument("current_log", default_value="auto", description="CSV output path, or auto for a file named by scenario/trial/seed."),
        DeclareLaunchArgument("response_log", default_value="auto", description="DVL response CSV output path, or auto for a file named by scenario/trial/seed."),
        OpaqueFunction(function=launch_setup),
    ])
