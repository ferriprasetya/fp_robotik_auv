# `auv_perception_baseline` — PIC: Anggota 4

Package untuk **Optical/Acoustic Defect Detection** (`defect_detector_node`) dan **Baseline 6-DOF PID + Artificial Potential Field (APF)** (`baseline_pid_node`) sesuai kontrak [topics_contract.md](../../../contracts/topics_contract.md) dan [hydrodynamics_params.yaml](../../../contracts/hydrodynamics_params.yaml).

## Komponen Utama (T2.4)
1. **`defect_detector_node`**
   - **Subscribes:** `/cam/rgb` (`sensor_msgs/Image`, *sensor QoS*), `/sonar` (`sensor_msgs/PointCloud2`, *sensor QoS*), `/odom/filtered` (`nav_msgs/Odometry`).
   - **Publishes:** `/inspect_surface` (`auv_interfaces/msg/DefectDetection`, frame `odom`).
   - **Metode:** Segmentasi HSV terkalibrasi pada *inspection ROI* untuk `"corrosion"` & `"biofouling"`, serta **LAB-CLAHE + Black-Hat morphology** pada interior struktur (mengecualikan siluet air/seabed & decal warna) untuk `"crack"`. Proyeksi koordinat 3D menggunakan `standoff_distance` sonar, *mounting offset* `camera_link`/`sonar_link` (`bluerov2_heavy.sdf`), dan centroid deteksi.
2. **`baseline_pid_node`**
   - **Subscribes:** `/odom/filtered` (`nav_msgs/Odometry`), `/sonar` (`sensor_msgs/PointCloud2`, *sensor QoS*), `/target_pose` (`geometry_msgs/PoseStamped`).
   - **Publishes:** `/cmd_wrench` (`geometry_msgs/WrenchStamped`, frame `base_link`, 50 Hz).
   - **Metode:** 6-DOF *body-frame* PID (*shortest-arc quaternion* attitude error, *derivative-on-velocity* dari twist EKF untuk mencegah *derivative kick*, *anti-windup*, dan *wrench clamping* sesuai `wrench_limits`) + gaya repulsif APF dari `/sonar` + *fail-safe zero wrench* saat sensor timeout atau *sim clock reset*.

## Build & Test
```bash
cd ros2_ws
source /opt/ros/<distro>/setup.bash
colcon build --packages-select auv_interfaces auv_perception_baseline
source install/setup.bash
python3 -m pytest src/auv_perception_baseline/test -v
```

## Menjalankan Bersama Simulasi (A1 + A2 + A3 + A4)
```bash
# Terminal 1 — Gazebo world + BlueROV2 + bridge (Anggota 1 & 2)
ros2 launch auv_gazebo simulation.launch.py scenario:=E1 headless:=false

# Terminal 2 — EKF sensor fusion + Thruster Allocator (Anggota 3)
ros2 launch auv_control_lowlevel lowlevel.launch.py \
  contract_path:=/absolute/path/to/contracts/hydrodynamics_params.yaml

# Terminal 3 — Defect detector + Baseline 6-DOF PID+APF (Anggota 4)
ros2 launch auv_perception_baseline perception_baseline.launch.py use_sim_time:=true
```

Untuk pengujian terpisah tanpa Gazebo:
```bash
# Terminal 1
python3 evaluation/scripts/mock_sensors_node.py

# Terminal 2
ros2 launch auv_perception_baseline perception_baseline.launch.py use_sim_time:=false
```

## Validasi & Kalibrasi Terhadap Integrasi A1–A3
- **Real Gazebo Camera Regression (`evaluation/results/anggota_2/`):**
  - `camera_frame_E1.png` $\rightarrow$ `crack`
  - `camera_pier_defects.png` $\rightarrow$ `biofouling`
  - `camera_steel_corrosion.png` $\rightarrow$ `corrosion`
  - Crop `clean_concrete` & `water+seabed` $\rightarrow$ `none`
- **Closed-Loop Hydrodynamics + TAM Check (`contracts/hydrodynamics_params.yaml`):**
  - Station-keeping E1 ($0.0\text{ m/s}$) & E2 ($0.5\text{ m/s}$ lateral flow): RMSE $< 0.10\text{ m}$ tanpa saturasi thruster ($< 40\text{ N}$).
- **Kompatibilitas Integrasi:**
  - Sensor subscriptions menggunakan `qos_profile_sensor_data` agar sinkron dengan `ros_gz_bridge` & `auv_control_lowlevel`.
  - `use_sim_time` di `perception_baseline.launch.py` dikonversi eksplisit sebagai `bool` (`ParameterValue`).
  - Sensor mounting offsets (`camera_offset`, `sonar_offset`, `camera_hfov_rad`) diselaraskan dengan `auv_description/urdf/bluerov2_heavy.sdf`.
