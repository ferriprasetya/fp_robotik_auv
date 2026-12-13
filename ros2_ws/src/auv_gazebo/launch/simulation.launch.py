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
    marine_life = LaunchConfiguration("marine_life").perform(context).lower() in ("true", "1")
    marine_life_preset = LaunchConfiguration("marine_life_preset").perform(context).strip()
    marine_life_seed = int(LaunchConfiguration("marine_life_seed").perform(context))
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
        AppendEnvironmentVariable(
            "GZ_GUI_PLUGIN_PATH",
            os.path.join(get_package_prefix("auv_gazebo"), "lib", "auv_gazebo"),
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
                "default_depth_z": float(spawn_arguments["spawn_z"]),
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
    gz_service_args = []
    if marine_life:
        gz_service_args.extend([
            "/world/submerged_pier_inspection/create@ros_gz_interfaces/srv/SpawnEntity",
            "/world/submerged_pier_inspection/remove@ros_gz_interfaces/srv/DeleteEntity",
            "/world/submerged_pier_inspection/set_pose@ros_gz_interfaces/srv/SetEntityPose",
        ])
    elif not headless:
        gz_service_args.append(
            "/world/submerged_pier_inspection/set_pose@ros_gz_interfaces/srv/SetEntityPose"
        )

    if gz_service_args:
        actions.append(
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                name="world_services_bridge",
                output="screen",
                arguments=gz_service_args,
            )
        )

    if not headless and world in ("submerged_pier.sdf", "oil_rig.sdf"):
        actions.append(
            Node(
                package="auv_gazebo",
                executable="wave_surface_animator.py",
                name="wave_surface_animator",
                output="screen",
                parameters=[{
                    "use_sim_time": use_sim_time,
                    "java_sea_preset": java_sea_preset or "java_sea_west_monsoon",
                    "update_rate_hz": 15.0,
                    "seed": seed,
                    "orbit_robot": False,
                    "animate_coast_waves": True,
                    "site_mode": "oil_rig" if world == "oil_rig.sdf" else "submerged_pier",
                }],
            )
        )

    if marine_life:
        actions.append(
            Node(
                package="auv_gazebo",
                executable="marine_life_manager_node.py",
                name="marine_life_manager",
                output="screen",
                parameters=[{
                    "use_sim_time": use_sim_time,
                    "enabled": True,
                    "preset": marine_life_preset,
                    "site_mode": "oil_rig" if world == "oil_rig.sdf" else "submerged_pier",
                    "random_seed": marine_life_seed,
                    "robot_init_x": float(spawn_arguments["spawn_x"]),
                    "robot_init_y": float(spawn_arguments["spawn_y"]),
                    "robot_init_z": float(spawn_arguments["spawn_z"]),
                }],
            )
        )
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
        DeclareLaunchArgument("marine_life", default_value="false", description="Enable randomized dynamic marine life obstacles."),
        DeclareLaunchArgument("marine_life_preset", default_value="standard", description="Marine life preset: decorative, standard, stress_test, or controlled_encounter."),
        DeclareLaunchArgument("marine_life_seed", default_value="-1", description="Optional seed override for marine life RNG (-1 uses preset default)."),
        DeclareLaunchArgument("seed", default_value="1", description="Seed for reproducible E3/E4 current profile."),
        DeclareLaunchArgument("trial_id", default_value="trial_001"),
        DeclareLaunchArgument("spawn_x", default_value=""),
        DeclareLaunchArgument("spawn_y", default_value=""),
        DeclareLaunchArgument("spawn_z", default_value=""),
        DeclareLaunchArgument("spawn_yaw", default_value="0.0", description="Initial robot yaw in radians."),
        # Spawn after the Gazebo GUI finishes loading; earlier spawns can be missed by the GUI (robot invisible).
        DeclareLaunchArgument("spawn_delay", default_value="12.0"),
        DeclareLaunchArgument("current_log", default_value="auto", description="CSV output path, or auto for a file named by scenario/trial/seed."),
        DeclareLaunchArgument("response_log", default_value="auto", description="DVL response CSV output path, or auto for a file named by scenario/trial/seed."),
        OpaqueFunction(function=launch_setup),
    ])
