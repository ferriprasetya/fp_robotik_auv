#!/usr/bin/env python3
"""Single-command full simulation launcher for the underwater inspection stack.

Launches in one ROS 2 invocation:
  1. auv_gazebo/simulation.launch.py (Gazebo Sim + BlueROV2 Heavy + bridge + currents + waves)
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

    scenario = LaunchConfiguration("scenario").perform(context)
    headless = LaunchConfiguration("headless").perform(context)
    camera_preview = LaunchConfiguration("camera_preview").perform(context)
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context)
    offshore_physics = LaunchConfiguration("offshore_physics").perform(context)
    java_sea_preset = LaunchConfiguration("java_sea_preset").perform(context)
    seed = LaunchConfiguration("seed").perform(context)
    nodes_delay = float(LaunchConfiguration("nodes_delay").perform(context))
    publish_target_pose = (
        LaunchConfiguration("publish_target_pose").perform(context).lower() in ("true", "1")
    )
    target_x = float(LaunchConfiguration("target_x").perform(context))
    target_y = float(LaunchConfiguration("target_y").perform(context))
    target_z = float(LaunchConfiguration("target_z").perform(context))
    contract_path = _resolve_contract_path(
        LaunchConfiguration("contract_path").perform(context).strip()
    )

    sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_share, "launch", "simulation.launch.py")
        ),
        launch_arguments={
            "scenario": scenario,
            "headless": headless,
            "camera_preview": camera_preview,
            "use_sim_time": use_sim_time,
            "offshore_physics": offshore_physics,
            "java_sea_preset": java_sea_preset,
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

    perception_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(perception_share, "launch", "perception_baseline.launch.py")
        ),
        launch_arguments={
            "use_sim_time": use_sim_time,
        }.items(),
    )

    delayed_actions = [lowlevel_launch, perception_launch]

    if publish_target_pose:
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
            default_value="false",
            description="Enable DAVE stratified current, turbulence, and 3D orbital waves.",
        ),
        DeclareLaunchArgument(
            "java_sea_preset",
            default_value="",
            description="Optional Java Sea preset (java_sea_transition, java_sea_west_monsoon, java_sea_east_monsoon).",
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
        DeclareLaunchArgument("target_x", default_value="1.5"),
        DeclareLaunchArgument("target_y", default_value="0.5"),
        DeclareLaunchArgument("target_z", default_value="-3.65"),
        OpaqueFunction(function=launch_setup),
    ])

