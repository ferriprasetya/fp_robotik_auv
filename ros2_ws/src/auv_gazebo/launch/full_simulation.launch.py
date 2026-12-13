#!/usr/bin/env python3
"""Single-command full simulation launcher for the underwater inspection stack.

Launches in one ROS 2 invocation:
  1. auv_gazebo/simulation.launch.py (Gazebo Sim + Oil Rig world + BlueROV2 Heavy + dynamic marine life + waves)
  2. auv_control_lowlevel/lowlevel.launch.py (EKF sensor fusion + Thruster Allocator)
  3. auv_perception_baseline/perception_baseline.launch.py (Defect detector + 6-DOF PID+APF)
  4. Optional /target_pose publisher so the AUV immediately navigates to a target standoff pose
"""

from __future__ import annotations

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _resolve_contract_path(explicit_path: str) -> str:
    if explicit_path:
        return explicit_path

    candidates = [
        Path.cwd() / "contracts" / "hydrodynamics_params.yaml",
        Path.cwd().parent / "contracts" / "hydrodynamics_params.yaml",
    ]
    real_here = Path(os.path.realpath(__file__))
    for parent in real_here.parents:
        candidates.append(parent / "contracts" / "hydrodynamics_params.yaml")

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    raise RuntimeError(
        "Could not auto-locate contracts/hydrodynamics_params.yaml. "
        "Pass contract_path:=/path/to/contracts/hydrodynamics_params.yaml explicitly."
    )


def launch_setup(context, *args, **kwargs):
    gazebo_share = get_package_share_directory("auv_gazebo")
    lowlevel_share = get_package_share_directory("auv_control_lowlevel")
    perception_share = get_package_share_directory("auv_perception_baseline")
    autonomy_share = get_package_share_directory("auv_autonomy")

    scenario = LaunchConfiguration("scenario").perform(context)
    world = LaunchConfiguration("world").perform(context)
    controller = LaunchConfiguration("controller").perform(context).strip().lower()
    policy_model = LaunchConfiguration("policy_model").perform(context).strip()
    enable_autonomy = (
        LaunchConfiguration("enable_autonomy").perform(context).lower() in ("true", "1")
    )
    headless = LaunchConfiguration("headless").perform(context)
    camera_preview = LaunchConfiguration("camera_preview").perform(context)
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context)
    offshore_physics = LaunchConfiguration("offshore_physics").perform(context)
    java_sea_preset = LaunchConfiguration("java_sea_preset").perform(context)
    marine_life = LaunchConfiguration("marine_life").perform(context)
    marine_life_preset = LaunchConfiguration("marine_life_preset").perform(context)
    marine_life_seed = LaunchConfiguration("marine_life_seed").perform(context)
    seed = LaunchConfiguration("seed").perform(context)
    nodes_delay = float(LaunchConfiguration("nodes_delay").perform(context))
    publish_target_pose = (
        LaunchConfiguration("publish_target_pose").perform(context).lower() in ("true", "1")
    )

    default_target = ("-15.5", "-9.0", "-6.0") if world == "oil_rig.sdf" else ("1.5", "0.5", "-3.65")
    target_x = float(LaunchConfiguration("target_x").perform(context) or default_target[0])
    target_y = float(LaunchConfiguration("target_y").perform(context) or default_target[1])
    target_z = float(LaunchConfiguration("target_z").perform(context) or default_target[2])
    contract_path = _resolve_contract_path(
        LaunchConfiguration("contract_path").perform(context).strip()
    )

    sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_share, "launch", "simulation.launch.py")
        ),
        launch_arguments={
            "scenario": scenario,
            "world": world,
            "headless": headless,
            "camera_preview": camera_preview,
            "use_sim_time": use_sim_time,
            "offshore_physics": offshore_physics,
            "java_sea_preset": java_sea_preset,
            "marine_life": marine_life,
            "marine_life_preset": marine_life_preset,
            "marine_life_seed": marine_life_seed,
            "seed": seed,
        }.items(),
    )

    lowlevel_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(lowlevel_share, "launch", "lowlevel.launch.py")
        ),
        launch_arguments={
            "contract_path": contract_path,
            "use_sim_time": use_sim_time,
        }.items(),
    )

    enable_pid = "true" if (controller == "pid" or not enable_autonomy) else "false"
    world_mode = "oil_rig" if world == "oil_rig.sdf" else "submerged_pier"

    perception_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(perception_share, "launch", "perception_baseline.launch.py")
        ),
        launch_arguments={
            "use_sim_time": use_sim_time,
            "enable_pid": enable_pid,
        }.items(),
    )

    delayed_actions = [lowlevel_launch, perception_launch]

    if enable_autonomy:
        autonomy_launch = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(autonomy_share, "launch", "autonomy.launch.py")
            ),
            launch_arguments={
                "use_sim_time": use_sim_time,
                "controller": controller,
                "world_mode": world_mode,
                "policy_model": policy_model,
                "contract_path": contract_path,
                "enable_lidar": "true" if world_mode == "oil_rig" else "false",
            }.items(),
        )
        delayed_actions.append(autonomy_launch)
    elif publish_target_pose:
        target_msg = (
            f"{{header: {{frame_id: 'odom'}}, "
            f"pose: {{position: {{x: {target_x}, y: {target_y}, z: {target_z}}}, "
            f"orientation: {{w: 1.0}}}}}}"
        )
        delayed_actions.append(
            ExecuteProcess(
                cmd=[
                    "ros2", "topic", "pub", "-r", "10",
                    "/target_pose", "geometry_msgs/msg/PoseStamped",
                    target_msg,
                ],
                output="screen",
            )
        )

    return [
        sim_launch,
        TimerAction(period=nodes_delay, actions=delayed_actions),
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([
        DeclareLaunchArgument(
            "scenario",
            default_value="E1",
            description="Current profile scenario: E1, E2, E3, or E4.",
        ),
        DeclareLaunchArgument(
            "world",
            default_value="oil_rig.sdf",
            choices=["oil_rig.sdf", "submerged_pier.sdf"],
            description="Gazebo world SDF (oil_rig.sdf or submerged_pier.sdf).",
        ),
        DeclareLaunchArgument(
            "controller",
            default_value="rl",
            choices=["rl", "pid"],
            description="High-level controller: rl (ONNX policy) or pid (baseline_pid_node).",
        ),
        DeclareLaunchArgument(
            "policy_model",
            default_value="inspect_policy.onnx",
            description="ONNX policy filename in auv_autonomy/models/ or absolute path (when controller:=rl).",
        ),
        DeclareLaunchArgument(
            "enable_autonomy",
            default_value="true",
            description="Launch Layer 3 auv_autonomy stack (mission_planner + RL/PID switch).",
        ),
        DeclareLaunchArgument(
            "headless",
            default_value="false",
            description="Set true to run Gazebo server-only without GUI.",
        ),
        DeclareLaunchArgument(
            "camera_preview",
            default_value="true",
            description="Show top-right front-camera POV box in Gazebo GUI.",
        ),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument(
            "offshore_physics",
            default_value="true",
            description="Enable DAVE stratified current, turbulence, and 3D orbital waves.",
        ),
        DeclareLaunchArgument(
            "java_sea_preset",
            default_value="java_sea_west_monsoon",
            description="Java Sea preset (java_sea_transition, java_sea_west_monsoon, java_sea_east_monsoon, or empty).",
        ),
        DeclareLaunchArgument(
            "marine_life",
            default_value="true",
            description="Enable randomized dynamic marine life (fish) obstacles.",
        ),
        DeclareLaunchArgument(
            "marine_life_preset",
            default_value="standard",
            description="Marine life preset: decorative, standard, stress_test, or controlled_encounter.",
        ),
        DeclareLaunchArgument(
            "marine_life_seed",
            default_value="-1",
            description="Optional seed override for marine life RNG (-1 uses preset default).",
        ),
        DeclareLaunchArgument("seed", default_value="1"),
        DeclareLaunchArgument(
            "contract_path",
            default_value="",
            description="Path to contracts/hydrodynamics_params.yaml (auto-detected if empty).",
        ),
        DeclareLaunchArgument(
            "nodes_delay",
            default_value="5.0",
            description="Seconds to wait after Gazebo startup before launching control & perception stacks.",
        ),
        DeclareLaunchArgument(
            "publish_target_pose",
            default_value="true",
            description="Publish a continuous /target_pose command so the AUV moves automatically.",
        ),
        DeclareLaunchArgument("target_x", default_value=""),
        DeclareLaunchArgument("target_y", default_value=""),
        DeclareLaunchArgument("target_z", default_value=""),
        OpaqueFunction(function=launch_setup),
    ])
