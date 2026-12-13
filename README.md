# Autonomous Underwater Building & Offshore Structure Inspection Robot (ROS 2 & Gazebo)

**[Video demo proyek di Google Drive](https://drive.google.com/drive/folders/1Ltk3iqD2RwVnjToMw6IXbEYe5oYdwKVh?usp=sharing)** · [Pitch Deck](ppt/Pitch%20Deck.pptx)

Final Project Mata Kuliah Robotika — **Kategori A (Autonomous Navigation)**.

* **Platform Robot:** BlueROV2 Heavy (6-DOF, 8 Thrusters, konfigurasi *over-actuated*)
* **Tech Stack:** ROS 2 Humble, Gazebo Harmonic (`gz-sim`), EKF Sensor Fusion, OpenCV/CNN (Defect Detection), Gymnasium, Stable-Baselines3 (PPO/SAC), ONNX Runtime
* **Tim:** 8 Orang (4 Sub-tim)

---

## 1. Project Overview & Scope

Proyek ini merancang dan mensimulasikan sistem **Autonomous 6-DOF ROV/AUV** untuk inspeksi struktur bawah laut (*submerged piers*, *dams*, dan *offshore foundations*) guna menggantikan penyelam manusia pada lingkungan bertekanan tinggi, visibilitas rendah, dan berarus kuat.

### Tiga Kapabilitas Utama
1. **6-DOF Inspection Path Navigation:** Menavigasi rute *3D waypoints* mengelilingi pilar struktur bawah laut secara otonom sambil menjaga *stand-off distance* optimal ($1.2\text{--}1.8\text{ m}$, ideal $1.5\text{ m}$), menghindari tabrakan, dan mengarahkan kamera/sonar tegak lurus ke permukaan pilar.
2. **Station-Keeping under Ocean Currents:** Menahan posisi 6-DOF secara stabil di depan titik inspeksi selama $5\text{ detik}$ saat diterpa gangguan *lateral cross-current* hingga $0.5\text{ m/s}$.
3. **Optical & Acoustic Defect Detection:** Memetakan dan mendeteksi cacat struktural (*concrete cracks*, *steel corrosion*, dan *marine biofouling*) menggunakan *Stereo RGB-D Camera* dan *Multibeam Sonar*.

### Batasan Scope & Parameter Simulasi
* **Pure Autonomous Navigation & Perception:** Tidak ada skenario *subsea docking* maupun manipulasi fisik (*robotic arm*).
* **Fluid Density:** $\rho = 1025\text{ kg/m}^3$ (*seawater*).
* **Current Disturbance:** Lateral flow hingga $0.5\text{ m/s}$ (konstan dan dinamis).
* **Target Mesh:** *Submerged pier* / pilar *offshore* dengan tekstur dan geometri *3D cracks*, korosi, dan *biofouling*.
* **Physics Step:** $1\text{ ms}$ ($1000\text{ Hz}$ solver di Gazebo Harmonic).
* **Sonar Sensor Approximation:** *Multibeam Imaging Sonar* ($15\text{ Hz}$) diaproksimasi menggunakan `gpu_lidar` jarak pendek ditambah *Gaussian noise* untuk menjaga stabilitas FPS simulasi.

---

## 2. Arsitektur Sistem & Deep RL

### 2.1 Sim-to-Sim Transfer Pipeline
1. **Fast Offline Training:** Agen RL dilatih di *lightweight* Python/NumPy *environment* berbasis persamaan Fossen 6-DOF dengan *Domain Randomization* (arus lateral acak hingga $0.6\text{ m/s}$, variasi *linear/quadratic drag*, dan *sensor noise*).
2. **High-Fidelity Validation (ROS 2 Humble + Gazebo Harmonic):** Model hasil *training* diekspor ke `.onnx` (`inspect_policy.onnx`) dan diintegrasikan langsung ke dalam *ROS 2 node graph* dengan *plug-and-play switch* melawan **Baseline 6-DOF PID + APF**.

### 2.2 Arsitektur 4 Lapisan ROS 2 & FSM
* **Layer 1 — Sensors (Gazebo):** `ros_gz_bridge` menjembatani `/imu/data` ($200\text{ Hz}$), `/dvl/vel` ($10\text{ Hz}$), `/depth`, `/cam/rgb` ($15\text{--}30\text{ fps}$), `/sonar` ($15\text{ Hz}$), dan `/thrusters/pwm` (8 channels).
* **Layer 2 — Fusion & Vision:** `ekf_fusion_node` $\rightarrow$ `/odom/filtered`; `defect_detector_node` $\rightarrow$ `/inspect_surface`.
* **Layer 3 — Autonomy (6-DOF):** `mission_planner_node` mengatur FSM (`TRANSIT` $\rightarrow$ `INSPECT_SCAN` $\rightarrow$ `STATION_KEEP` 5 detik saat cacat terdeteksi), `sensor_processor_node` $\rightarrow$ `/rl/observation`, lalu `rl_policy_node` *(Main)* atau `baseline_pid_node` *(Baseline)* $\rightarrow$ `/cmd_wrench`.
* **Layer 4 — Actuation & Physics:** `thruster_allocator_node` memetakan `/cmd_wrench` ke 8 channel `/thrusters/pwm` via *Thruster Allocation Matrix* (TAM).

Detail lengkap nama topik, tipe *message*, dan TF2 frames tersimpan di [contracts/topics_contract.md](./contracts/topics_contract.md).

### 2.3 Formulasi Deep RL (`inspect_policy`)
* **Observation Space ($O_t \in \mathbb{R}^{24}$):**
  * Relative target position di *body frame*: $(\Delta x, \Delta y, \Delta z)$
  * Surface-facing heading error: $(\sin(\Delta\psi), \cos(\Delta\psi))$
  * 3D linear velocity & yaw rate: $(u, v, w, r)$
  * Compressed 3D Multibeam Sonar: $3\text{ elevation} \times 5\text{ azimuth} = 15$ normalized minimum distance sectors.
* **Action Space ($A_t \in [-1, 1]^4$):** $A_t = [\tau_x, \tau_y, \tau_z, \tau_\psi]$ (Surge, Sway, Heave, Yaw). Roll $\tau_\phi$ dan Pitch $\tau_\theta$ distabilkan secara kontinu oleh *hydrostatic buoyancy* dan *inner-loop attitude stabilizer* pada `thruster_allocator_node`.
* **Multi-Objective Reward Function ($R_t$):**
  $$R_t = w_1 (d_{t-1} - d_t) - w_2 \vert\Delta \psi_t\vert - w_3 \vert d_{\text{standoff}, t} - d_{\text{ideal}}\vert - w_4 \Vert\mathbf{a}_t\Vert^2 - w_5 R_{\text{proximity}} + R_{\text{station}} - R_{\text{collision}}$$
  * $w_1 (d_{t-1} - d_t)$: Progres menuju *3D inspection waypoint*.
  * $-w_2 \vert\Delta\psi_t\vert$: Menjaga kamera dan *scan cone* sonar menghadap permukaan pilar.
  * $-w_3 \vert d_{\text{standoff}, t} - d_{\text{ideal}}\vert$: Menjaga jarak pandang optimal ($d_{\text{ideal}} = 1.5\text{ m}$).
  * $-w_4 \Vert\mathbf{a}_t\Vert^2$: Mencegah *thruster saturation* dan menghemat energi.
  * $R_{\text{station}}$: *Dense bonus* saat posisi bertahan dengan galat $< 0.15\text{ m}$ selama `STATION_KEEP`.

---

## 3. Struktur Repository & Rincian Tugas Tiap Folder/Package

Repository disusun berbasis modul/package agar tiap anggota bekerja paralel tanpa *merge conflict* sekaligus siap langsung di-build dengan `colcon build`.

* **`contracts/`** — *PIC: Semua Sub-tim (Milestone 1 / T1.1)*
  * **Isi:** `topics_contract.md` dan `hydrodynamics_params.yaml`.
  * **Tugas:**
    * Menyepakati dan mengunci seluruh kontrak topik ROS 2 (`/odom/filtered`, `/cmd_wrench`, `/inspect_surface`, dll.), dimensi $O_t$ (24-dim) & $A_t$ (4-dim), serta parameter fisika Fossen ($M, D$, *buoyancy*, dan geometri/limit 8 *thruster*) sebelum pengembangan paralel dimulai.
  * **Definition of Done (DoD):** Seluruh sub-tim memakai nama topik dan parameter fisika tunggal dari folder ini.

* **`ros2_ws/src/auv_interfaces/`** — *PIC: Shared (Anggota 7 & Anggota 4)*
  * **Isi:** `msg/DefectDetection.msg`, `msg/MissionState.msg`.
  * **Tugas:**
    * Mendefinisikan custom ROS 2 message untuk komunikasi deteksi cacat (`/inspect_surface`) dan status FSM (`/fsm/state`).
  * **DoD:** Package ter-build bersih oleh `colcon build` dan dapat diimpor oleh seluruh node Python/C++.

* **`ros2_ws/src/auv_description/`** — *PIC: Anggota 1 (Sub-tim 1 — Prioritas Laptop RTX)*
  * **Isi:** `urdf/`, `meshes/`, `config/`, `launch/`.
  * **Tugas:**
    * Setup & modifikasi URDF/SDF **BlueROV2 Heavy** beserta 8 *thruster* dan seluruh sensor: IMU ($200\text{ Hz}$), DVL ($10\text{ Hz}$), Stereo RGB-D ($30\text{ fps}$), Depth, dan Multibeam Sonar/`gpu_lidar` ($15\text{ Hz}$).
    * Konfigurasi plugin fisika Gazebo Harmonic: `buoyancy` ($\rho = 1025\text{ kg/m}^3$), `hydrodynamics` (linear/quadratic drag & added mass yang sinkron dengan `contracts/hydrodynamics_params.yaml`), `thruster`, dan solver step $1\text{ ms}$.
    * Membantu integrasi *end-to-end* di Gazebo (T4.1).
  * **DoD (T2.1):** BlueROV2 mencapai *neutral buoyancy* ($\rho = 1025\text{ kg/m}^3$), physics step $1\text{ ms}$ stabil, dan 4 stream sensor aktif pada frekuensi target.

* **`ros2_ws/src/auv_gazebo/`** — *PIC: Anggota 2 (Sub-tim 1 — Prioritas Laptop RTX)*
  * **Isi:** `worlds/`, `models/`, `config/ros_gz_bridge.yaml`, `launch/`.
  * **Tugas:**
    * Membuat *submerged pier* / *offshore foundation world* di Gazebo lengkap dengan *3D cracks*, tekstur korosi, *biofouling*, dan efek pencahayaan *turbid water*.
    * Mengonfigurasi gangguan arus lateral (*lateral cross-current*) hingga $0.5\text{ m/s}$ (konstan untuk skenario E2 dan dinamis $0.2\text{--}0.6\text{ m/s}$ untuk E3).
    * Mengonfigurasi `ros_gz_bridge.yaml` dan *simulation launch file* untuk memunculkan world, robot (`auv_description`), dan bridge.
    * Mendukung integrasi *end-to-end* (T4.1) dan pengambilan data eksperimen di Gazebo (T5.1).
  * **DoD (T2.2):** World berisi pilar bawah laut dengan cacat visual/3D, arus lateral $0.5\text{ m/s}$ aktif, dan `ros_gz_bridge` berjalan tanpa error.

* **`ros2_ws/src/auv_control_lowlevel/`** — *PIC: Anggota 3 (Sub-tim 2 — Bebas / CPU-Only)*
  * **Isi:** `auv_control_lowlevel/ekf_fusion_node.py`, `thruster_allocator_node.py`, `config/`, `launch/`.
  * **Tugas:**
    * Mengimplementasikan/mengonfigurasi `ekf_fusion_node` (menggunakan `robot_localization` atau EKF kustom) untuk fusi `/imu/data`, `/dvl/vel`, dan `/depth` menjadi `/odom/filtered` bebas *drift*.
    * Mengimplementasikan `thruster_allocator_node` untuk memetakan 6-DOF `/cmd_wrench` ke 8 channel `/thrusters/pwm` via *Thruster Allocation Matrix* (TAM) + *inner-loop* stabilisasi Roll/Pitch.
    * Membantu kalibrasi *Sim-to-Sim gap* terkait skala *wrench* dan respons *thruster* (T4.2).
  * **DoD (T2.3):** `/odom/filtered` terpublikasi stabil dan perintah `/cmd_wrench` menggerakkan 8 *thruster* BlueROV2 sesuai sumbu 6-DOF.

* **`ros2_ws/src/auv_perception_baseline/`** — *PIC: Anggota 4 (Sub-tim 2 — Bebas / CPU-Only)*
  * **Isi:** `auv_perception_baseline/defect_detector_node.py`, `baseline_pid_node.py`, `config/`, `launch/`.
  * **Tugas:**
    * Membangun `defect_detector_node` berbasis OpenCV / *lightweight* CNN untuk mendeteksi *concrete cracks*, *corrosion*, dan *biofouling* dari `/cam/rgb` yang dikombinasikan dengan `/sonar` dan `/odom/filtered` $\rightarrow$ `/inspect_surface`.
    * Mengembangkan `baseline_pid_node` (**6-DOF PID + APF**) sebagai kontroler pembanding utama melawan agen Deep RL ($\rightarrow$ `/cmd_wrench`).
    * Mendukung integrasi *end-to-end* (T4.1) dan benchmark deteksi cacat serta eksperimen PID (T5.1).
  * **DoD (T2.4):** Detektor cacat mengenali retakan/korosi dari `/cam/rgb` beserta koordinat 3D, dan 6-DOF PID mampu mengikuti *waypoints* inspeksi di Gazebo.

* **`rl_training/envs/`** — *PIC: Anggota 5 (Sub-tim 3 — iGPU / CPU-Only)*
  * **Isi:** `submerged_inspect_env.py`, `__init__.py`.
  * **Tugas:**
    * Membangun `SubmergedInspectEnv` (Python/NumPy Gymnasium) menggunakan persamaan Fossen 6-DOF ($M\dot{\nu} + C(\nu)\nu + D(\nu)\nu + g(\eta) = \tau$) yang memuat parameter dari `contracts/hydrodynamics_params.yaml`.
    * Mengimplementasikan *raycasting* pilar 3D ($3 \times 5 = 15$ sektor sonar) dan *Domain Randomization* (arus lateral acak $0\text{--}0.6\text{ m/s}$, variasi *drag*, dan *sensor noise*).
    * Mendukung *ablation study* DR (T3.2) dan kalibrasi *Sim-to-Sim gap* (T4.2).
  * **DoD (T2.5):** Env Fossen 6-DOF lulus `check_env()` Stable-Baselines3 dengan throughput $> 1000\text{ FPS}$.

* **`rl_training/training/`** — *PIC: Anggota 6 (Sub-tim 3 — iGPU / CPU-Only)*
  * **Isi:** `train.py`, `export_onnx.py`, `configs/default_config.yaml`.
  * **Tugas:**
    * Melakukan *reward shaping*, *hyperparameter tuning*, dan *training* `inspect_policy` menggunakan **SAC** dan **PPO** (minimal 3 *random seeds* per algoritma, dibantu eksekusi paralel tim).
    * Menjalankan *ablation study* (*with DR* vs *without DR*), mengelola dashboard W&B/TensorBoard, dan mengekspor model terbaik ke `ros2_ws/src/auv_autonomy/models/inspect_policy.onnx`.
    * Membantu kalibrasi *Sim-to-Sim gap* / *re-training* singkat dengan range DR diperlebar jika terjadi osilasi di Gazebo (T4.2).
  * **DoD (T3.1 & T3.2):** *Reward curve* konvergen di minimal 3 *random seeds* dengan *mission success rate* $\ge 90\%$ dan *station-keeping error* $< 0.15\text{ m}$ di Fossen env; model pembanding DR dan `inspect_policy.onnx` siap diintegrasikan.

* **`ros2_ws/src/auv_autonomy/`** — *PIC: Anggota 7 (Sub-tim 4 — RTX untuk Demo)*
  * **Isi:** `auv_autonomy/mission_planner_node.py`, `sensor_processor_node.py`, `rl_policy_node.py`, `models/`, `config/`, `launch/`.
  * **Tugas:**
    * Setup awal Git repository & experiment tracking bersama Anggota 8 (T1.2).
    * Membangun `mission_planner_node` (3D inspection waypoints + FSM `TRANSIT` / `INSPECT_SCAN` / `STATION_KEEP` + `/mission/markers`).
    * Membangun `sensor_processor_node` (kompresi 15 sektor sonar + *relative target pose* via `tf2_ros` $\rightarrow$ `/rl/observation`).
    * Membangun `rl_policy_node` (ONNX Runtime *inference* `inspect_policy.onnx` $\rightarrow$ `/cmd_wrench`).
    * Melakukan integrasi *end-to-end* seluruh 4 lapisan ROS 2 di Gazebo (T4.1) termasuk *switch* kontroler RL vs PID, serta membantu kalibrasi *Sim-to-Sim gap* (T4.2).
  * **DoD (T2.6 & T4.1):** Alur FSM & ONNX *dummy inference* terverifikasi; seluruh sistem berhasil menjalankan inspeksi pilar 3D, *station-keeping*, dan logging cacat secara *end-to-end* di Gazebo.

* **`evaluation/` & `docs/`** — *PIC: Anggota 8 (Sub-tim 4 — + Semua Anggota untuk Laporan)*
  * **Isi:** `evaluation/scripts/evaluate_bag.py`, `evaluation/rviz/`, `evaluation/results/`, `docs/`.
  * **Tugas:**
    * Setup experiment tracking & struktur dokumentasi bersama Anggota 7 (T1.2).
    * Membuat skrip evaluasi otomatis dari `ros2 bag record` untuk menghitung seluruh 6 metrik validasi (Trajectory RMSE, Defect Detection Accuracy, Control Loop Latency, Settling Time, Energy Proxy, Sim-to-Sim Gap).
    * Setup visualisasi RViz2 (*3D path*, *sonar cone*, *defect markers*).
    * Menjalankan eksperimen kuantitatif E1–E4 bersama Anggota 4 & 2 (T5.1), menghasilkan grafik analisis, merekam video demo *split-screen* (Gazebo + RViz2 + Camera Defect Overlay), serta memimpin penyusunan laporan akhir & *slide* presentasi (T5.2).
  * **DoD (T5.1 & T5.2):** Data rekaman lengkap terkumpul untuk SAC, PPO, dan 6-DOF PID pada seluruh skenario arus; grafik, video demo *split-screen*, laporan akhir, dan *slide* presentasi selesai.

---

## 4. Alur Milestone & Dependensi

1. **Milestone 1 — Interface Contract & Foundation:**
   * `T1.1` Finalisasi `contracts/` *(Semua Sub-tim)*
   * `T1.2` Setup Git Repo & W&B/TensorBoard *(Anggota 7, 8)*
2. **Milestone 2 — Parallel Development:**
   * `T2.1` URDF/SDF BlueROV2 & Hydrodynamics *(Anggota 1 | dep: T1.1)*
   * `T2.2` 3D Submerged Pier World & Bridge *(Anggota 2 | dep: T1.1)*
   * `T2.3` EKF Fusion & Thruster Allocator *(Anggota 3 | dep: T1.1, T2.1)*
   * `T2.4` Defect Detector & Baseline 6-DOF PID *(Anggota 4 | dep: T1.1, T2.2, T2.3)*
   * `T2.5` Gymnasium Env (`SubmergedInspectEnv`) + DR *(Anggota 5 | dep: T1.1)*
   * `T2.6` Mission Planner, Sensor Processor & RL Policy Node *(Anggota 7 | dep: T1.1, T1.2)*
3. **Milestone 3 — Offline Deep RL Training (Parallel across 8 Laptops):**
   * `T3.1` Training & Tuning SAC vs PPO *(Anggota 6 + Tim | dep: T2.5)*
   * `T3.2` DR Ablation & Export `inspect_policy.onnx` *(Anggota 5, 6 | dep: T3.1)*
4. **Milestone 4 — Full-Stack Integration & Sim-to-Sim Validation:**
   * `T4.1` Integrasi `inspect_policy.onnx` & `defect_detector_node` di Gazebo *(Anggota 7, 1, 2, 4 | dep: T2.2, T2.3, T2.4, T2.6, T3.2)*
   * `T4.2` Sim-to-Sim Gap Calibration *(Anggota 5, 6, 3, 7 | dep: T4.1)*
5. **Milestone 5 — Experiments, Analysis & Finalization:**
   * `T5.1` Quantitative Experiment Runs (`ros2 bag` & Defect Benchmark) *(Anggota 8, 4, 2 | dep: T4.2)*
   * `T5.2` Analysis Plotting, Split-Screen Demo Video & Final Report *(Anggota 8 + Semua | dep: T5.1)*

---

## 5. Rencana Eksperimen & Metrik Evaluasi

### Strategi Paralelisme 8 Laptop
* **Laptop iGPU / CPU-Only:** Menjalankan *training* variasi *random seeds* (minimal 3 *seeds* untuk SAC & PPO), *reward shaping*, dan *DR ablation* di `SubmergedInspectEnv`.
* **Laptop RTX:** Menjalankan simulasi Gazebo Harmonic (GUI + `gpu_lidar` + Stereo RGB-D), evaluasi `defect_detector_node`, dan perekaman `ros2 bag`.

### Gazebo Experiment Matrix (10 Trials per Kontroler: SAC, PPO, 6-DOF PID)
* **E1 (Calm Water Inspection):** $v_{\text{current}} = 0.0\text{ m/s}$ — Validasi dasar *Trajectory RMSE*, *stand-off distance*, dan akurasi deteksi cacat.
* **E2 (Constant Cross-Current):** $v_{\text{current}} = 0.5\text{ m/s}$ lateral flow — Target benchmark RMSE $< 0.10\text{ m}$ tanpa *thruster saturation*.
* **E3 (Dynamic / Turbulent Current):** $v_{\text{current}} \in [0.2, 0.6]\text{ m/s}$ berubah arah & magnitudo — Uji keunggulan adaptasi Deep RL dibanding 6-DOF PID statis saat *station-keeping*.
* **E4 (Sim-to-Sim Ablation):** Kondisi E3: RL *with DR* vs RL *without DR* — Mengukur efektivitas *Domain Randomization*.

### 6 Metrik Validasi
1. **Trajectory & Station-Keeping RMSE (m)** terhadap *3D inspection path* dan titik *station-keeping*.
2. **Disturbance Rejection & Control Loop Latency:** *Settling time* ($\text{s}$) saat *step lateral current*, *thruster saturation rate*, dan latensi loop EKF + Policy + TAM ($\text{ms}$).
3. **Defect Detection Accuracy / Recall (%):** Persentase *cracks* & *corrosion* yang terdeteksi di bawah pencahayaan *turbid*.
4. **Obstacle Clearance & Collision Rate (%):** Frekuensi tabrakan serta deviasi *stand-off distance* dari $1.5\text{ m}$.
5. **Control Effort / Energy Proxy:**
   $$E_{\text{proxy}} = \sum_{t=0}^{T} \sum_{i=1}^{8} \tau_{i,t}^2 \Delta t$$
6. **Sim-to-Sim Transfer Gap:** Perbandingan *success rate* dan *RMSE* antara Fossen Python env vs Gazebo Harmonic.

---

## 6. Risk Management & Fallback Plan

* **EKF Sensor Fusion sulit dituning / *drift*:** Gunakan paket standar `robot_localization` (`ekf_node`) dengan konfigurasi minimal (orientasi IMU + *linear velocity* DVL + *z* depth), atau fallback sementara ke `/odom` *ground truth* + *Gaussian noise* terukur saat *debugging* kontroler.
* **Sim-to-Sim Gap saat langsung output `/cmd_wrench`:** Ubah output `rl_policy_node` menjadi *high-level velocity command* (`/cmd_vel`) lalu teruskan ke *inner-loop velocity PID* sebelum masuk ke `thruster_allocator_node`.
* **Beban komputasi tinggi (RGB-D + `gpu_lidar` + Defect CNN bersamaan):** Turunkan resolusi `/cam/rgb` ke $640 \times 480$ @ $15\text{ fps}$ dan gunakan metode OpenCV (*edge/color thresholding* + kontur) sebagai alternatif ringan jika CNN terlalu berat.

---

## 7. Git Workflow (Anti-Conflict)

1. **Kunci `contracts/` dulu (T1.1).** Jangan ubah nama topik, tipe *message*, atau parameter fisika tanpa diskusi tim.
2. **Satu branch per anggota:**
   ```bash
   git checkout -b feat/a1-bluerov-urdf      # Anggota 1
   git checkout -b feat/a2-pier-world        # Anggota 2
   git checkout -b feat/a3-ekf-tam           # Anggota 3
   git checkout -b feat/a4-defect-pid        # Anggota 4
   git checkout -b feat/a5-fossen-env        # Anggota 5
   git checkout -b feat/a6-rl-training       # Anggota 6
   git checkout -b feat/a7-autonomy-nodes    # Anggota 7
   git checkout -b feat/a8-eval-rviz         # Anggota 8
   ```
3. **Edit hanya di folder/package milik sendiri.** Jika butuh perubahan di `contracts/` atau `auv_interfaces/`, buat Pull Request terpisah dan kabari tim.

---

## 8. Quickstart

### Build ROS 2 Workspace (ROS 2 Humble / Jazzy / Lyrical)
```bash
# Sesuaikan distro ROS 2 (/opt/ros/humble, /opt/ros/jazzy, atau /opt/ros/lyrical)
source /opt/ros/lyrical/setup.bash
cd ros2_ws
colcon build --symlink-install
source install/setup.bash
```

*(Jika memakai ROS 2 Lyrical, pastikan paket berikut terpasang untuk `auv_control_lowlevel`: `sudo apt install -y ros-lyrical-robot-localization python3-scipy`.)*

### Menjalankan Simulasi Penuh (1 Terminal — Recommended)
```bash
# Default: world oil_rig.sdf + ikan dinamis (marine_life:=true) + GUI + Camera Preview
# Sesuaikan distro ROS 2 (/opt/ros/humble, /opt/ros/jazzy, atau /opt/ros/lyrical)
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
ros2 launch auv_gazebo full_simulation.launch.py
# (Opsional ganti world: world:=submerged_pier.sdf | matikan ikan: marine_life:=false)
# (Opsional mode Laut Jawa: tambahkan offshore_physics:=true java_sea_preset:=java_sea_west_monsoon)
# (Opsional tanpa GUI: tambahkan headless:=true | tanpa target otomatis: publish_target_pose:=false)
```

### Menjalankan Simulasi Penuh + Camera Preview (4 Terminal Terpisah)
```bash
# Terminal 1 — Gazebo + BlueROV2 Heavy + Camera Preview (pojok kanan atas)
source /opt/ros/lyrical/setup.bash && source ros2_ws/install/setup.bash
ros2 launch auv_gazebo simulation.launch.py scenario:=E1 headless:=false camera_preview:=true
# (Opsional mode Laut Jawa: tambahkan offshore_physics:=true java_sea_preset:=java_sea_west_monsoon)

# Terminal 2 — EKF Sensor Fusion + Thruster Allocator (Anggota 3)
source /opt/ros/lyrical/setup.bash && source ros2_ws/install/setup.bash
ros2 launch auv_control_lowlevel lowlevel.launch.py contract_path:="$(pwd)/contracts/hydrodynamics_params.yaml"

# Terminal 3 — Defect Detector (CNN ONNX) + Baseline 6-DOF PID+APF (Anggota 4)
source /opt/ros/lyrical/setup.bash && source ros2_ws/install/setup.bash
ros2 launch auv_perception_baseline perception_baseline.launch.py use_sim_time:=true

# Terminal 4 — Kirim Target Pose agar robot bergerak (atau jalankan mission_planner_node A7)
source /opt/ros/lyrical/setup.bash && source ros2_ws/install/setup.bash
ros2 topic pub -r 10 /target_pose geometry_msgs/msg/PoseStamped "{header: {frame_id: 'odom'}, pose: {position: {x: 1.5, y: 0.5, z: -3.65}, orientation: {w: 1.0}}}"
```

### Demo Visual Ombak Laut Jawa + Camera Preview Orbit
```bash
source /opt/ros/lyrical/setup.bash && source ros2_ws/install/setup.bash
ros2 launch auv_gazebo java_sea_visual_demo.launch.py java_sea_preset:=java_sea_west_monsoon headless:=false
```

### Setup Python Environment (Offline RL Training)
```bash
cd rl_training
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 9. Sumber Data Oseanografi (Laut Jawa)

- **Copernicus Marine Service:** [https://data.marine.copernicus.eu/](https://data.marine.copernicus.eu/)
  - Produk Fisika Laut (`GLOBAL_MULTIYEAR_PHY_001_030` / GLORYS12V1): digunakan sebagai acuan profil arus laut (`uo`, `vo`), suhu (`thetao`), dan salinitas (`so`) lintas kedalaman untuk skenario simulasi lepas pantai Laut Jawa.

---

## 10. Dataset Deteksi Kerusakan Oil Rig (Multimodal RGB + 360° LiDAR)

- **Kaggle Dataset (Public):** [https://www.kaggle.com/datasets/melekbengi/auv-oil-rig-multimodal-corrosion-dataset](https://www.kaggle.com/datasets/melekbengi/auv-oil-rig-multimodal-corrosion-dataset)
  - Berisi **600 sampel multimodal tersinkronisasi** dari kamera depan `bluerov2_heavy` (`/cam/rgb`, `640×480`) dan point cloud LiDAR 360° (`/lidar/points`, `.npz` + fitur spasial di `manifest.csv`) untuk 2 kelas (`none`: 300, `corrosion`: 300).
