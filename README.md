# BlueROV2 Heavy untuk Inspeksi Struktur Bawah Laut

**[Tonton video demo di Google Drive](https://drive.google.com/drive/folders/1Ltk3iqD2RwVnjToMw6IXbEYe5oYdwKVh?usp=sharing)** · [Unduh pitch deck](ppt/Pitch%20Deck.pptx)

Final Project Robotika, Kategori A (Autonomous Navigation). Tim beranggotakan 8 orang mengembangkan simulasi BlueROV2 Heavy dengan 6 derajat kebebasan dan 8 thruster. Robot bergerak menuju titik inspeksi, menjaga posisi di dekat struktur, dan mengirim data dari kamera, sonar, serta LiDAR ke ROS 2.

[Quickstart](#quickstart) · [Demo RL E3](#demo-rl-e3) · [Hasil pengujian](#hasil-pengujian) · [Evaluasi ulang](#evaluasi-ulang) · [Struktur repo](#struktur-repo)

## Lingkup simulasi

- **Oil rig** (`oil_rig.sdf`) adalah world demo. Ground truth berisi [15 retakan, `Crack_01` sampai `Crack_15`](evaluation/config/oil_rig_defect_ground_truth.json). Label `CORROSION` yang muncul pada sebagian rekaman adalah prediksi CIELAB yang keliru untuk retakan tersebut.
- **Submerged pier** (`submerged_pier.sdf`) adalah world uji terpisah dengan [aset retakan, karat, dan biofouling](ros2_ws/src/auv_gazebo/config/defect_ground_truth.json).
- **Fisika** memakai langkah 1 ms, densitas air laut nominal 1.025 kg/m³, dan parameter hidrodinamika di [kontrak Fossen](contracts/hydrodynamics_params.yaml). Mode offshore menambahkan arus berlapis, turbulensi, dan gelombang. Preset Laut Jawa berasal dari profil [Copernicus Marine](contracts/java_sea_env_profile.json).

## Quickstart

### 1. Siapkan ROS 2 dan Gazebo

Gunakan Ubuntu 26.04 dengan ROS 2 Lyrical dan Gazebo Jetty. Data uji Gazebo E3 di bawah diambil dengan Jazzy dan Harmonic pada Ubuntu 24.04. Lihat [pasangan ROS 2 dan Gazebo yang didukung](https://gazebosim.org/docs/jetty/ros_installation/).

Contoh pemasangan dependensi di Ubuntu 26.04 setelah repositori APT ROS 2 dikonfigurasi:

```bash
sudo apt update
sudo apt install ros-lyrical-ros-base ros-lyrical-ros-gz \
  ros-lyrical-gz-sim-vendor ros-lyrical-robot-localization \
  ros-lyrical-xacro ros-lyrical-robot-state-publisher ros-lyrical-cv-bridge \
  ros-lyrical-ament-cmake-pytest ros-lyrical-rviz2 \
  python3-colcon-common-extensions python3-scipy python3-opencv \
  python3-onnxruntime python3-matplotlib
```

Di CachyOS, jalankan langkah Ubuntu di dalam `distrobox enter ros2` jika container itu sudah tersedia. Kalau prompt memakai fish, ketik `bash` dulu untuk membaca `setup.bash`.

### 2. Build dari root repo

```bash
export PATH="/usr/bin:$PATH"
source /opt/ros/lyrical/setup.bash
(cd ros2_ws && colcon build --symlink-install --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3)
source ros2_ws/install/setup.bash
```

Jalankan dua perintah `source` lagi di setiap terminal baru. Kalau build lama mengambil Python dari PlatformIO atau virtual environment, buka Bash baru dan build ulang dengan `--cmake-clean-cache`.

### 3. Jalankan Gazebo dengan PID + APF

```bash
ros2 launch auv_gazebo full_simulation.launch.py \
  controller:=pid world:=oil_rig.sdf scenario:=E1 \
  offshore_physics:=false java_sea_preset:='' marine_life:=false \
  headless:=false camera_preview:=true
```

Gunakan `headless:=true camera_preview:=false` untuk berjalan tanpa jendela. Jika Gazebo di Distrobox tidak menemukan world, coba `export GZ_IP=127.0.0.1` untuk demo satu mesin. Jika GUI bermasalah di Wayland, coba `QT_QPA_PLATFORM=xcb QSG_RHI_BACKEND=opengl` sebelum perintah launch.

## Demo RL E3

Perintah berikut menggunakan `rl_model` dan argumen spawn yang ditambahkan di [integrasi end-to-end](https://github.com/ferriprasetya/fp_robotik_auv/pull/38). Jika `ros2 launch auv_gazebo full_simulation.launch.py --show-args` belum menampilkan argumen tersebut di `main`, build branch `feat/end-to-end` di worktree tersendiri:

```bash
git fetch origin
git worktree add --detach ../fp_robotik_auv-e3 origin/feat/end-to-end
cd ../fp_robotik_auv-e3
```

Di worktree itu, ulangi langkah build dan sourcing di [Quickstart](#quickstart). Pastikan Python ROS 2 dapat memuat `rclpy` dan `onnxruntime`. Jika ONNX Runtime ada di virtual environment yang memakai versi Python yang sama dengan ROS 2, tambahkan `rl_python:=/path/ke/venv/bin/python` pada perintah launch.

```bash
ros2 launch auv_gazebo full_simulation.launch.py \
  controller:=rl rl_model:=inspect_policy.onnx \
  scenario:=E3 offshore_physics:=true marine_life:=true \
  spawn_x:=-26.0 spawn_y:=-16.0 spawn_z:=-0.25 \
  target_x:=9.6 target_y:=7.0 target_z:=-6.0
```

- **Spawn** memakai koordinat Gazebo `world`. **Target** dipublikasikan dalam frame `odom`, dengan X dan Y relatif ke posisi spawn dan Z mengikuti kedalaman absolut. Dalam contoh ini target setara dengan `(-16.4, -9.0, -6.0)` di `world`. Baca [kontrak frame dan topik](contracts/topics_contract.md).
- Contoh memakai preset default `java_sea_west_monsoon`. Untuk memakai profil dasar E3, kosongkan preset dengan `java_sea_preset:=''`. Matikan `offshore_physics` juga bila ingin mengisolasi profil arus dasar benchmark dari gelombang dan turbulensi.
- Launcher menerbitkan satu target tetap. Demo beberapa waypoint di laporan Worker 1 adalah skenario tersendiri.
- Ganti ke `controller:=pid` untuk pembanding, atau gunakan `rl_model:=inspect_policy_nodr.onnx` untuk policy SAC yang dilatih tanpa domain randomization.

Pantau simulasi dari terminal kedua setelah sourcing:

```bash
ros2 topic echo /odom/filtered --field pose.pose.position
ros2 topic hz /rl/observation
rviz2 -d evaluation/rviz/inspection_monitor.rviz --ros-args -p use_sim_time:=true
```

## Hasil pengujian

### Gazebo E3 dengan policy SAC

[Percobaan live Worker 1](https://github.com/ferriprasetya/fp_robotik_auv/blob/c3bce3e5a5bd14859283c649930583e935f39afe/evaluation/results/anggota_6/README.md) memakai `inspect_policy.onnx` dengan target `(1.5, 0.0, -6.0)` dalam frame `odom`. Ini berbeda dari contoh spawn dan target di atas.

| Metrik | Hasil |
| --- | ---: |
| Telemetri | 480 sampel selama 9,58 detik simulasi |
| Galat posisi awal → akhir | 1,645 → 0,128 m |
| Galat posisi terkecil | 0,078 m |
| RMSE posisi pada 5 detik terakhir | **0,126 m** |
| Selisih terhadap RMSE offline seed 3000–3019 | 0,012 m |

[Data CSV](https://github.com/ferriprasetya/fp_robotik_auv/blob/c3bce3e5a5bd14859283c649930583e935f39afe/evaluation/results/anggota_6/gazebo_sim2sim_e3.csv) · [Grafik live](https://github.com/ferriprasetya/fp_robotik_auv/blob/c3bce3e5a5bd14859283c649930583e935f39afe/evaluation/results/anggota_6/gazebo_sim2sim_live.png) · [Demo waypoint (GIF)](https://github.com/ferriprasetya/fp_robotik_auv/blob/c3bce3e5a5bd14859283c649930583e935f39afe/evaluation/results/anggota_6/gazebo_rl_live_demo.gif)

### Evaluasi offline di simulator Fossen

DR berarti *domain randomization*. Tabel membedakan DR saat pelatihan dan saat evaluasi.

| Policy | Kondisi evaluasi | Misi berhasil | RMSE posisi |
| --- | --- | ---: | ---: |
| SAC Worker 1, dilatih dengan DR | DR aktif, seed 2500–2519 | **19/20 (95%)** | **0,075 m** |
| SAC Worker 1, dilatih dengan DR | DR nonaktif, seed 2000–2019 | 17/20 (85%) | 0,162 m |
| SAC Worker 1, dilatih dengan DR | DR aktif, seed 3000–3019 | 18/20 (90%) | 0,114 m |
| PPO seed 42, dilatih dengan DR | DR aktif, seed 3000–3019 | 18/20 (90%) | 0,073 m |
| PPO seed 101, dilatih dengan DR | DR aktif, seed 3000–3019 | 19/20 (95%) | 0,082 m |
| SAC Worker 6, dilatih tanpa DR | DR aktif, seed 2500–2519 | 8/20 (40%) | 0,992 m |
| SAC Worker 6, dilatih tanpa DR | DR nonaktif, seed 2000–2019 | 8/20 (40%) | 0,496 m |

Sumber data mencakup [SAC Worker 1](https://github.com/ferriprasetya/fp_robotik_auv/blob/c3bce3e5a5bd14859283c649930583e935f39afe/evaluation/results/worker1_sac_offline_metrics.json), [hasil PPO](evaluation/results/anggota_3/README.md), dan [SAC Worker 6](evaluation/results/worker6_nodr_offline_metrics.json). Strategi fallback S202 dilaporkan terpisah di [TRAINING_PLAN.md](TRAINING_PLAN.md). Seed dan metode agregasi RMSE berbeda antarblok. Benchmark SAC, PPO, dan PID di Gazebo pada protokol yang sama belum tersedia.

Validasi [world dan sensor](docs/anggota_2_implementation_report.md) mencatat 12/12 tes paket Gazebo lulus, DVL 10 Hz, dan sonar sekitar 15 Hz dalam laporan tersebut.

## Evaluasi ulang

| Skenario | Profil dasar | Tujuan |
| --- | --- | --- |
| E1 | Air tenang, 0 m/s | Cek sensor dan kontrol dasar |
| E2 | Arus silang, 0,5 m/s | Ukur kemampuan menjaga posisi |
| E3 | Arus dinamis, 0,2–0,6 m/s | Ukur respons terhadap gangguan |
| E4 | Profil dasar E3 | Bandingkan SAC dengan dan tanpa DR |

Rekam dari terminal lain ketika simulasi sudah berjalan. Contoh ini memakai konfigurasi E3 dengan spawn bawaan:

```bash
bash evaluation/scripts/record_experiment_bag.sh E3 sac 01 120
python3 evaluation/scripts/evaluate_bag.py \
  --bag evaluation/bags/E3/sac/trial_01 --world oil_rig \
  --output-dir evaluation/results/E3_sac_trial_01
```

CLI evaluator memakai offset spawn bawaan untuk pemetaan `odom` ke `world`. Untuk spawn khusus, pakai offset X dan Y yang sesuai saat memanggil `evaluate_telemetry(..., spawn_offset_xy=...)`, terutama untuk mencocokkan titik retakan dengan ground truth. Lihat [panduan evaluasi](evaluation/README.md) untuk agregasi trial, plot, dan evaluasi model offline.

## Struktur repo

| Folder | Isi |
| --- | --- |
| [`ros2_ws/src/`](ros2_ws/src/) | Model BlueROV2, Gazebo dan bridge, EKF dan alokasi thruster, persepsi/PID, inferensi RL, dan pesan ROS 2 |
| [`contracts/`](contracts/) | Topik, frame, parameter hidrodinamika, dan profil arus |
| [`rl_training/`](rl_training/) | Simulator Fossen, pelatihan SAC/PPO, konfigurasi DR, dan ekspor ONNX |
| [`evaluation/`](evaluation/) | Ground truth, perekam rosbag, evaluator, RViz, dan hasil |
| [`docs/`](docs/) dan [`ppt/`](ppt/) | Laporan simulasi, dokumentasi, dan pitch deck |

Model `inspect_policy.onnx` menerima 40 fitur: 9 untuk keadaan relatif dan gerak, 15 sektor sonar, dan 16 sektor LiDAR. Model menghasilkan 4 aksi (surge, sway, heave, yaw). `sensor_processor_node` menyusun observasi, `rl_policy_node` mengirim `/cmd_wrench`, dan `thruster_allocator_node` menerjemahkannya menjadi perintah untuk 8 thruster. Lihat [panduan pelatihan](rl_training/README.md) dan [kontrak observasi](contracts/topics_contract.md#3-deep-rl-space-contract-o_t--a_t).
