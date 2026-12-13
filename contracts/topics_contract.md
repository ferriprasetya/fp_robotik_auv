# ROS 2 Topic, Frame & RL Interface Contract (T1.1)

Dokumen ini adalah **kontrak antarmuka tunggal** antar 4 sub-tim. Semua node ROS 2, konfigurasi `ros_gz_bridge`, dan *environment* Deep RL wajib mengikuti nama topik, tipe *message*, dan dimensi vektor di bawah ini.

---

## 1. ROS 2 Topic Contract

| Topic Name | Message Type | Rate | Publisher (PIC) | Subscriber (PIC) | Keterangan |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `/imu/data` | `sensor_msgs/msg/Imu` | 200 Hz | `ros_gz_bridge` (A2) | `ekf_fusion_node` (A3) | Orientasi & angular velocity BlueROV2 |
| `/dvl/vel` | `geometry_msgs/msg/TwistWithCovarianceStamped` | 10 Hz | `ros_gz_bridge` (A2) | `ekf_fusion_node` (A3) | Kecepatan linear relatif terhadap dasar/fluida |
| `/depth` | `sensor_msgs/msg/FluidPressure` atau `geometry_msgs/msg/PoseWithCovarianceStamped` | 20 Hz | `ros_gz_bridge` (A2) | `ekf_fusion_node` (A3) | Sensor kedalaman ($z$) |
| `/cam/rgb` | `sensor_msgs/msg/Image` | 15–30 Hz | `ros_gz_bridge` (A2) | `defect_detector_node` (A4) | Kamera RGB depan (640x480 untuk efisiensi) |
| `/sonar` | `sensor_msgs/msg/PointCloud2` (atau `LaserScan`) | 15 Hz | `ros_gz_bridge` (A2) | `defect_detector_node` (A4), `sensor_processor_node` (A7), `baseline_pid_node` (A4) | Aproksimasi Multibeam Sonar depan (`5×3`, `6.0 m`) via `gpu_lidar` + Gaussian noise |
| `/lidar/points` | `sensor_msgs/msg/PointCloud2` | 15 Hz | `ros_gz_bridge` (A2) | `defect_detector_node` (A4), `sensor_processor_node` (A7), `baseline_pid_node` (A4) | LiDAR 3D 360° (`360×16`, `±20°`, `0.15–12.0 m`) untuk avoidance 360° (pipa/bracing & marine life) |
| `/scan` | `sensor_msgs/msg/LaserScan` | 15 Hz | `ros_gz_bridge` (A2) | `sensor_processor_node` (A7), RViz2 (A8) | Proyeksi 2D 360° dari `lidar_360_sensor` |
| `/odom/filtered` | `nav_msgs/msg/Odometry` | 50 Hz | `ekf_fusion_node` (A3) | `defect_detector_node` (A4), `mission_planner_node` (A7), `sensor_processor_node` (A7), `baseline_pid_node` (A4) | Estimasi 6-DOF odometry hasil EKF |
| `/inspect_surface` | `auv_interfaces/msg/DefectDetection` | Event / 10 Hz | `defect_detector_node` (A4) | `mission_planner_node` (A7), Evaluator (A8) | Koordinat 3D cacat, jenis cacat (`crack`/`corrosion`/`biofouling`), confidence |
| `/target_pose` | `geometry_msgs/msg/PoseStamped` | 10 Hz | `mission_planner_node` (A7) | `sensor_processor_node` (A7), `baseline_pid_node` (A4) | Target 3D inspection waypoint + orientasi menghadap pilar |
| `/fsm/state` | `auv_interfaces/msg/MissionState` | 5 Hz | `mission_planner_node` (A7) | Evaluator (A8), RViz2 | State FSM: `TRANSIT`, `INSPECT_SCAN`, `STATION_KEEP` |
| `/mission/markers` | `visualization_msgs/msg/MarkerArray` | 2 Hz | `mission_planner_node` (A7) | RViz2 (A8) | Visualisasi path 3D & lokasi cacat |
| `/rl/observation` | `std_msgs/msg/Float32MultiArray` | 20–50 Hz | `sensor_processor_node` (A7) | `rl_policy_node` (A7) | Vektor observasi v2 $O_t \in \mathbb{R}^{40}$ (dengan LiDAR 360°) atau legacy $\mathbb{R}^{24}$ |
| `/cmd_wrench` | `geometry_msgs/msg/WrenchStamped` | 20–50 Hz | `rl_policy_node` (A7) *atau* `baseline_pid_node` (A4) | `thruster_allocator_node` (A3) | Perintah 6-DOF force/torque $(\tau_x, \tau_y, \tau_z, \tau_\phi, \tau_\theta, \tau_\psi)$ |
| `/thrusters/pwm` | `std_msgs/msg/Float64MultiArray` | 50 Hz | `thruster_allocator_node` (A3) | Evaluator (A8) | Array 8 channel thrust/PWM untuk logging & perhitungan $E_{\text{proxy}}$ |
| `/thrusters/cmd_{1..8}` | `std_msgs/msg/Float64` | 50 Hz | `thruster_allocator_node` (A3) | `ros_gz_bridge` (A2) | Perintah gaya dorong per thruster ke plugin `gz-sim-thruster-system` |

---

## 1.1 Gazebo Harmonic Topic Mapping Contract (Anggota 1 $\leftrightarrow$ Anggota 2)

Nama `gz_topic_name` pada SDF (`auv_description`) dan `ros_gz_bridge.yaml` (`auv_gazebo`) **wajib identik**:

| ROS 2 Topic | Gazebo Topic (`gz_topic_name`) | Direction |
| :--- | :--- | :--- |
| `/clock` | `/clock` | `GZ_TO_ROS` |
| `/imu/data` | `/bluerov2/imu` | `GZ_TO_ROS` |
| `/dvl/vel` | `/bluerov2/dvl/velocity` | `GZ_TO_ROS` |
| `/depth` | `/bluerov2/depth/pressure` | `GZ_TO_ROS` |
| `/cam/rgb` | `/bluerov2/camera/image` | `GZ_TO_ROS` |
| `/sonar` | `/bluerov2/sonar/points` | `GZ_TO_ROS` |
| `/lidar/points` | `/bluerov2/lidar/points` | `GZ_TO_ROS` |
| `/scan` | `/bluerov2/lidar` | `GZ_TO_ROS` |
| `/thrusters/cmd_{1..8}` | `/model/bluerov2_heavy/joint/thruster_{1..8}_joint/cmd_thrust` | `ROS_TO_GZ` |

---

## 2. TF2 Frames Convention (REP-103 / ENU)

* `world`: Fixed Gazebo ENU reference frame (+X East, +Y North, +Z Up; permukaan air $z = 0$, bawah laut $z < 0$; pada `oil_rig.sdf` dasar laut $z = -40.15\text{ m}$ dengan spawn default `(-17.0, -9.0, -6.0)`; pada `submerged_pier.sdf` pusat pilar `(3.0, 0.0, -3.65)` dan spawn `(0.95, 0.0, -3.65)`).
* `odom`: Fixed EKF odometry frame (`/odom/filtered`, ENU). Posisi horizontal $(x, y)$ diinisialisasi di `(0.0, 0.0)` relatif terhadap posisi spawn robot `(spawn_x, spawn_y)`, sedangkan kedalaman $z$ bersifat absolut dari sensor tekanan (mis. `-6.0 m` saat spawn di oil rig). Node perencana (`mission_planner_node`, A7) dan evaluator (`evaluate_bag.py`, A8) wajib memperhitungkan offset `(spawn_x, spawn_y)` saat mengonversi koordinat antara `odom` dan `world` (termasuk `defect_ground_truth.json`).
* `base_link`: Center of Mass (CoM) BlueROV2 Heavy (+X Forward, +Y Left, +Z Up).
* `camera_link`: Frame kamera depan menghadap +X `base_link`.
* `sonar_link`: Frame sensor `gpu_lidar` / Multibeam Sonar depan menghadap +X `base_link` (`[0.156437, 0.0, 0.195842]`).
* `lidar_link`: Frame sensor `lidar_360_sensor` 360° di atas hull (`[0.0, 0.0, 0.22]` di `base_link`).

---

## 3. Deep RL Space Contract ($O_t$ & $A_t$)

Urutan elemen **wajib identik** antara `SubmergedInspectEnv` (Anggota 5), model `inspect_policy.onnx` (Anggota 6), dan `sensor_processor_node` / `rl_policy_node` (Anggota 7).

### Observation Space v2 (Default `oil_rig` + LiDAR 360°): $O_t \in \mathbb{R}^{40}$ (`float32`)
| Index | Symbol | Deskripsi | Range / Normalisasi |
| :--- | :--- | :--- | :--- |
| `0..2` | $\Delta x, \Delta y, \Delta z$ | Posisi target relatif di `base_link` frame | Clip ke $[-12, 12]\text{ m}$ (legacy: $[-6, 6]\text{ m}$) |
| `3..4` | $\sin(\Delta\psi), \cos(\Delta\psi)$ | Surface-facing heading error ke permukaan target | $[-1, 1]$ |
| `5..8` | $u, v, w, r$ | Kecepatan linear 3D ($\text{m/s}$) & yaw rate ($\text{rad/s}$) di `base_link` | Continuous |
| `9..23` | $s_0 \dots s_{14}$ | Compressed 3D Sonar depan ($3\text{ elevation} \times 5\text{ azimuth} = 15$ sektor jarak minimum, `0.10–6.0 m`) | $[0, 1]$ (dibagi `6.0 m`) |
| `24..39` | $l_0 \dots l_{15}$ | Compressed 360° LiDAR ($16$ sektor horizontal merata `22.5°` pada $[-\pi, \pi)$, jarak minimum lintas elevasi `±20°`, `0.15–12.0 m`) | $[0, 1]$ (dibagi `12.0 m`) |

*(Mode legacy `enable_lidar=False` tetap menghasilkan $O_t \in \mathbb{R}^{24}$ dengan indeks `0..23` yang identik.)*

### Action Space $A_t \in [-1, 1]^4$ (`float32`)
| Index | Symbol | Mapping ke `/cmd_wrench` |
| :--- | :--- | :--- |
| `0` | $a_0$ | Surge force $\tau_x = a_0 \cdot F_{x,\max}$ |
| `1` | $a_1$ | Sway force $\tau_y = a_1 \cdot F_{y,\max}$ |
| `2` | $a_2$ | Heave force $\tau_z = a_2 \cdot F_{z,\max}$ |
| `3` | $a_3$ | Yaw torque $\tau_\psi = a_3 \cdot \tau_{\psi,\max}$ |

*(Roll $\tau_\phi$ dan Pitch $\tau_\theta$ distabilkan secara pasif oleh hydrostatic buoyancy + inner-loop attitude stabilizer pada `thruster_allocator_node`.)*

