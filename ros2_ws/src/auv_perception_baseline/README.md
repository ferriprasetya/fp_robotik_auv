# `auv_perception_baseline` — PIC: Anggota 4

Package untuk **Optical/Acoustic Defect Detection** (`defect_detector_node`) dan **Baseline 6-DOF PID + Artificial Potential Field (APF)** (`baseline_pid_node`) sesuai kontrak [topics_contract.md](../../../contracts/topics_contract.md) dan [hydrodynamics_params.yaml](../../../contracts/hydrodynamics_params.yaml).

## Komponen Utama (T2.4)
1. **`defect_detector_node`**
   - **Subscribes:** `/cam/rgb` (`sensor_msgs/Image`, *sensor QoS*), `/sonar` (`sensor_msgs/PointCloud2`, *sensor QoS*), `/odom/filtered` (`nav_msgs/Odometry`).
   - **Publishes:** `/inspect_surface` (`auv_interfaces/msg/DefectDetection`, frame `odom`).
   - **Backend Utama (`detector_backend: "cnn"`):** **Lightweight Depthwise-Separable CNN** (`UnderwaterDefectCNN`, 43.988 parameter, `174 KB` di `models/defect_cnn.onnx`), dilatih di Kaggle GPU pada **1.600 frame Gazebo asli** (400/kelas hasil *auto-capture* dari `submerged_pier.sdf` + aset SDNET2018) dan dijalankan di CPU-only via `cv2.dnn.readNetFromONNX()` tanpa dependensi PyTorch saat runtime ROS 2.
   - **Backend Fallback (`detector_backend: "opencv"`):** Segmentasi HSV + LAB-CLAHE Black-Hat morphology jika model ONNX tidak tersedia.
   - **Lokalisasi 3D:** Menggunakan jarak `standoff_distance` dari `/sonar`, *mounting offset* `camera_link`/`sonar_link` (`bluerov2_heavy.sdf`), dan centroid 2D cacat untuk proyeksi koordinat ke frame `odom`.
2. **`baseline_pid_node`**
   - **Subscribes:** `/odom/filtered` (`nav_msgs/Odometry`), `/sonar` (`sensor_msgs/PointCloud2`, *sensor QoS*), `/target_pose` (`geometry_msgs/PoseStamped`).
   - **Publishes:** `/cmd_wrench` (`geometry_msgs/WrenchStamped`, frame `base_link`, 50 Hz).
   - **Metode:** 6-DOF *body-frame* PID (*shortest-arc quaternion* attitude error, *derivative-on-velocity* dari twist EKF, *anti-windup*, dan *wrench clamping* sesuai `wrench_limits`) + gaya repulsif APF dari `/sonar` + *fail-safe zero wrench* saat sensor timeout atau *sim clock reset*.

## Pipeline Dataset & Training Lightweight CNN
- **Auto-Capture Gazebo:** `scripts/capture_gazebo_dataset.py` merekam frame berlabel dari `submerged_pier.sdf` + `defect_ground_truth.json` (total 1.600 frame: 400 `crack`, 400 `corrosion`, 400 `biofouling`, 400 `none` + `manifest.csv`).
- **Training & ONNX Export (Kaggle GPU / Lokal):** `scripts/train_defect_cnn.py` melatih `UnderwaterDefectCNN` (`128×128` RGB, 35 epoch, augmentasi *turbid water*) dan mengekspor `models/defect_cnn.onnx` + `models/training_metrics.json`.

## Build & Test
```bash
cd ros2_ws
source /opt/ros/<distro>/setup.bash
colcon build --packages-select auv_interfaces auv_perception_baseline
source install/setup.bash
colcon test --packages-select auv_perception_baseline
colcon test-result --verbose
```

## Menjalankan Bersama Simulasi (A1 + A2 + A3 + A4)
```bash
# Terminal 1 — Gazebo world + BlueROV2 + bridge (Anggota 1 & 2)
ros2 launch auv_gazebo simulation.launch.py scenario:=E1 headless:=false

# Terminal 2 — EKF sensor fusion + Thruster Allocator (Anggota 3)
ros2 launch auv_control_lowlevel lowlevel.launch.py \
  contract_path:=/absolute/path/to/contracts/hydrodynamics_params.yaml

# Terminal 3 — Defect detector (Lightweight CNN ONNX) + Baseline 6-DOF PID+APF (Anggota 4)
ros2 launch auv_perception_baseline perception_baseline.launch.py use_sim_time:=true
```

## Hasil Validasi
- **Validation Set CNN (320 frame tak terlihat, 80/kelas):** Accuracy **100.0%**, Macro-F1 **1.0000** (`models/training_metrics.json`).
- **Hold-Out Gazebo Harmonic Frames (Anggota 2, 5/5 benar):**
  - `camera_sdnet_pier.png` $\rightarrow$ `crack` (`0.9942`)
  - `camera_pier_defects.png` $\rightarrow$ `biofouling` (`0.9964`)
  - `camera_steel_corrosion.png` $\rightarrow$ `corrosion` (`0.9681`)
  - `crop_clean_concrete` & `crop_water_seabed` $\rightarrow$ `none` (`0.9751` / `0.9605`)
- **PyTorch vs OpenCV DNN Parity:** $\max|\Delta| = 1.19 \times 10^{-6}$.
- **Closed-Loop PID+TAM Check (`contracts/hydrodynamics_params.yaml`):** RMSE station-keeping $< 0.10\text{ m}$ pada E1 ($0.0\text{ m/s}$) & E2 ($0.5\text{ m/s}$) tanpa saturasi thruster ($< 40\text{ N}$).
