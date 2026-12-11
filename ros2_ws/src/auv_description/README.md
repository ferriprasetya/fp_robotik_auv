# `auv_description` — BlueROV2 Heavy (PIC: Anggota 1)

Native Gazebo Harmonic SDF model, sensor suite, and two small Gazebo systems
for the DVL and depth sensor. The URDF in this package is TF-only; all physics
and Gazebo plugins live in the SDF.

## Layout

```
auv_description/
├── urdf/
│   ├── bluerov2_heavy.sdf            # native Gazebo model (source of truth)
│   └── bluerov2_heavy.urdf.xacro     # TF frames for robot_state_publisher/RViz
├── meshes/bluerov2_heavy/            # BlueROV2 Heavy visual meshes (glTF)
├── meshes/licenses/                  # Apache-2.0 LICENSE + NOTICE
├── config/gazebo_params.yaml         # human-readable parameter mirror
├── launch/spawn_robot.launch.py      # spawn robot (+ optional gz/bridge)
├── worlds/auv_test.sdf               # standalone sensor test world
├── src/                              # DVL + depth Gazebo systems
├── hooks/                            # GZ_SIM_SYSTEM_PLUGIN_PATH hook
└── test/test_model_contract.py       # SDF/YAML/URDF contract checks
```

## Build

Ubuntu 22.04/24.04, ROS 2 Jazzy or Humble, Gazebo Harmonic:

```bash
cd ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select auv_description
source install/setup.bash
colcon test --packages-select auv_description
```

## Run

Standalone (starts the test world, robot_state_publisher, spawns the robot):

```bash
ros2 launch auv_description spawn_robot.launch.py \
  start_gazebo:=true headless:=false
```

Headless validation:

```bash
ros2 launch auv_description spawn_robot.launch.py \
  start_gazebo:=true headless:=true
```

With A2's bridge (the full bridge config is owned by Anggota 2):

```bash
ros2 launch auv_description spawn_robot.launch.py \
  start_gazebo:=true \
  bridge_config:=$(ros2 pkg prefix auv_gazebo)/share/auv_gazebo/config/ros_gz_bridge.yaml
```

Arguments: `start_gazebo`, `headless`, `world`, `bridge_config`,
`use_sim_time`, `spawn_x/y/z`, `spawn_yaw`, `spawn_delay`, `bridge_delay`.
The bridge starts `bridge_delay` seconds after the spawn timer, so Gazebo has
already created the model's sensor topics when `ros_gz_bridge` subscribes.

## What A2's world must provide

The model itself cannot set world-level systems or the physics step. A2's
`auv_gazebo` world must include:

```xml
<physics name="1ms" type="dart">
  <max_step_size>0.001</max_step_size>
</physics>
<plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
  <render_engine>ogre2</render_engine>
</plugin>
<plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
<plugin filename="gz-sim-buoyancy-system" name="gz::sim::systems::Buoyancy">
  <uniform_fluid_density>1025</uniform_fluid_density>
  <enable>bluerov2_heavy::base_link</enable>
</plugin>
```

`UserCommands` and `SceneBroadcaster` are also needed (spawn/GUI). The
`<enable>` entry is important: it restricts buoyancy to the model's
displacement collision, so world geometry does not become buoyant.

## Sensors

| Sensor | Frame (`gz_frame_id`) | Gazebo topic | ROS topic (A2 bridge) | Rate |
| --- | --- | --- | --- | --- |
| IMU | `imu_link` | `/bluerov2/imu` | `/imu/data` | 200 Hz |
| DVL | `dvl_link` (TF) | `/bluerov2/dvl/velocity` | `/dvl/vel` | 10 Hz |
| Depth | `depth_link` (TF) | `/bluerov2/depth/pressure` | `/depth` | 20 Hz |
| Camera | `camera_link` | `/bluerov2/camera/image` | `/cam/rgb` | 30 Hz, 640x480, HFOV 90 deg |
| Sonar | `sonar_link` | `/bluerov2/sonar` (points at `/bluerov2/sonar/points`) | `/sonar` | 15 Hz, 5x3 rays, 6 m |

Sonar is a `gpu_lidar` with 5 azimuth x 3 elevation samples, matching the
15-sector observation contract. Gazebo publishes the point cloud on
`<topic>/points`, hence the `/bluerov2/sonar/points` topic used by A2's bridge.

Sensor mount poses are Honu Robotics' BlueROV2 Heavy mounts converted to the
CoM frame. The camera was moved 2.4 cm forward (x = 0.240 m) so the lens is
outside the chassis mesh.

## Actuation and physics

- 8 thrusters, positions/directions exactly from
  `contracts/hydrodynamics_params.yaml`; each link's +Z is its thrust
  direction. `max_thrust_cmd = 40 N`, `min_thrust_cmd = -40 N`.
- `base_link` at the CoM, mass 11.5 kg total, inertia `[0.16, 0.16, 0.28]`.
- Buoyancy displacement box: `0.4571 x 0.5747 x 0.042711 m`, centred at
  `z = +0.02 m`; `1025 kg/m^3 x 0.01122 m^3 = 11.5005 kg`.
- Added mass is the SDF `<fluid_added_mass>` on `base_link`
  `[5.5, 12.7, 14.57, 0.12, 0.12, 0.12]`; the Hydrodynamics plugin runs with
  `<disable_added_mass>true</disable_added_mass>` because the plugin's
  `<xDotU>` path is numerically unstable.
- Linear/quadratic drag is in the Hydrodynamics plugin, negated per the
  plugin's SDF convention.
- `physics_step = 1 ms` is set by the world, not the model.

## DVL and depth systems

Gazebo has no DVL sensor that publishes `TwistWithCovariance`, and its
`air_pressure` sensor models the atmosphere. The two systems in `src/` publish
exactly what A2's bridge expects:

- `auv::systems::DvlSensorSystem`: reads `base_link` world velocity, rotates it
  into the body frame, publishes `gz.msgs.TwistWithCovariance` at 10 Hz with
  Gaussian noise `sigma = 0.002 m/s`.
- `auv::systems::DepthPressureSystem`: reads `base_link` pose plus
  `z_offset = 0.067992 m`, publishes `gz.msgs.FluidPressure` at 20 Hz with
  `p = 101325 + 1025 * 9.81 * depth` and `sigma = 50 Pa`.

Both are model plugins; no world-level plugin is required for them.

DVL header handling: A2's bridge maps Gazebo's headerless
`gz.msgs.TwistWithCovariance` to `/dvl/vel_raw`; `dvl_stamp_relay.py` then
adds `frame_id: dvl_link` and the simulation timestamp and publishes
`/dvl/vel`. No wall-clock override is needed.

## Validation performed (Jazzy + Gazebo Harmonic 8.15, WSL Ubuntu 24.04)

- `colcon build --packages-select auv_description`: success.
- `colcon test --packages-select auv_description`: 9 tests passed
  (SDF/YAML/URDF/thruster geometry/buoyancy volume/mesh paths).
- Headless world + spawn: all five sensor topics active; camera 640x480,
  sonar 5x3 point cloud with pier returns at ~2.4 m.
- Neutral buoyancy: `base_link` pose stayed at
  `[0.000001, 0.000000, 0.011655]` m over the run.
- Thruster response: +20 N on thrusters 5..8 produced
  `DVL linear z = 0.97 m/s`.
- A2 bridge: `/imu/data`, `/dvl/vel`, `/depth`, `/cam/rgb`, `/sonar`,
  `/clock`, and all `/thrusters/cmd_*` appeared and carried data.
- Clean A2 + A3 integration via `auv_gazebo/simulation.launch.py` (no manual
  bridge restart, no manual relay): all A2 nodes stayed alive; sensor rates in
  simulation time were IMU 200.00, DVL 10.00, depth 20.00, camera 29.996, and
  sonar 15.002 Hz. A3 produced `/odom/filtered` at 50.3 Hz and
  `/thrusters/pwm` at 50.3 Hz. A +10 N heave command for ~2.8 s produced DVL
  `z = 0.165 m/s` and raised `odom z` by 0.50 m; the robot stayed within
  5 mm of its spawn depth with no command.
- `colcon test` for `auv_description`, `auv_gazebo`, and
  `auv_control_lowlevel`: 38 tests passed, 0 failed.
- RTX 4060 Laptop GPU is visible in WSL and OGRE2 uses it (5-8% utilization,
  ~1.1 GB). Measured in **simulation time** from `/clock`:

  | Topic | Measured | Target |
  | --- | ---: | ---: |
  | `/imu/data` | 199.67 Hz | 200 Hz |
  | `/dvl/vel` | 10.00 Hz | 10 Hz |
  | `/depth` | 20.00 Hz | 20 Hz |
  | `/cam/rgb` | 30.00 Hz | 30 Hz |
  | `/sonar` | 15.00 Hz | 15 Hz |

Environment caveats:

- The WSL run reaches RTF ~0.50 with the 1 ms step and all sensors, so
  wall-clock `ros2 topic hz` reads about half of the configured rates. The
  GPU is not the bottleneck; CPU/physics is. The sensor rates in simulation
  time are exact, which is what the contract specifies.
- Headless OGRE2 in WSL returns a uniform camera image even for Gazebo's
  official `camera_sensor.sdf`; the camera topic, frame, intrinsics, and
  update rate are correct. Check the image content in the GUI on the native
  desktop.
- The test world's seabed and pier are visual-only. DART's ODE collision
  detector aborts on static collision pairs in this WSL build. A2's real world
  should keep collisions and be tested on the target laptop; if the same ODE
  assertion appears, use Bullet or DART's FCL collision detector.

## Attribution

Visual meshes: Honu Robotics, `bluerobotics_models`, branch `lyrical`,
Apache License 2.0. See `meshes/licenses/LICENSE-HonuRobotics.txt`,
`meshes/licenses/NOTICE-HonuRobotics.txt`, and `ATTRIBUTION.md`.
