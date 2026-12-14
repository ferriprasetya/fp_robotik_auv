# BlueROV2 Heavy untuk Inspeksi Struktur Bawah Laut

**[Tonton video demo di Google Drive](https://drive.google.com/drive/folders/1Ltk3iqD2RwVnjToMw6IXbEYe5oYdwKVh?usp=sharing)** · [Buka pitch deck PDF](ppt/Pitch%20Deck.pptx.pdf)

Final Project Robotika, Kategori A (Autonomous Navigation). Tim beranggotakan 8 orang mengembangkan simulasi BlueROV2 Heavy dengan 6 derajat kebebasan dan 8 thruster. Robot bergerak menuju titik inspeksi, menjaga posisi di dekat struktur, dan mengirim data dari kamera, sonar, serta LiDAR ke ROS 2.

[Gambaran sistem](#gambaran-sistem) · [Quickstart](#quickstart) · [Demo RL E3](#demo-rl-e3) · [Latihan AI](#environment-latihan-ai) · [Hasil](#hasil-pengujian) · [Struktur repo](#struktur-repo)

![BlueROV2 di Gazebo pada lingkungan oil rig](docs/assets/readme/gazebo-oil-rig.png)

*Cuplikan simulasi Gazebo milik tim. BlueROV2 berada di dekat struktur oil rig; GUI juga memuat kamera dan monitor PID/LiDAR.*

## Gambaran sistem

Robot membaca gerakan dan lingkungan menggunakan sensor. Kontroler menghitung dorongan menuju target, lalu thruster allocator membagi dorongan ke delapan thruster.

```mermaid
flowchart LR
    G["Gazebo: robot, sensor, oil rig, arus"] -->|ros_gz_bridge| S["ROS 2: data sensor"]
    S --> E["EKF: posisi dan orientasi"]
    S --> V["Persepsi: kamera dan jarak"]
    E --> C["Kontroler: PID + APF atau RL"]
    W["Target / waypoint"] --> C
    C -->|/cmd_wrench| A["Thruster allocator"]
    A -->|8 perintah thruster| G
    V --> D["/inspect_surface"]
```

| Komponen | Fungsi utama |
| --- | --- |
| Gazebo dan `ros_gz_bridge` | Menjalankan dunia 3D dan menjembatani sensor serta perintah thruster |
| EKF | Menggabungkan IMU, DVL, dan kedalaman menjadi estimasi `/odom/filtered` |
| Persepsi | Mengolah kamera dan data jarak untuk mengirim hasil ke `/inspect_surface` |
| Mission planner | Mengirim waypoint ke `/target_pose` untuk rute mengelilingi oil rig |
| PID + APF atau RL | Menghitung permintaan gaya dan torsi pada `/cmd_wrench` |
| Thruster allocator | Membagi permintaan gaya ke `/thrusters/cmd_1` sampai `/thrusters/cmd_8` |

![BlueROV2 mendekati retakan pada oil rig di Gazebo](docs/assets/readme/gazebo-crack-inspection.png)

*BlueROV2 mendekati retakan dalam rekaman demo. Panel kiri menampilkan prediksi CIELAB `CORROSION`; ground truth oil rig mengidentifikasi objek sebagai retakan.*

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

### 3. Jalankan Gazebo dengan cascaded controller

Jalankan dari root repo setelah build workspace. Perintah ini membuka Gazebo dan preview kamera:

```bash
source /opt/ros/lyrical/setup.bash
source ros2_ws/install/setup.bash

ros2 launch auv_gazebo full_simulation.launch.py \
  controller:=cascaded \
  headless:=false \
  camera_preview:=true
```

Secara default, simulasi memakai world oil rig dan mission planner mengirim waypoint mengelilingi rig. Tekan `Ctrl+C` di terminal untuk menghentikan simulasi.

### Alternatif: PID + APF dengan skenario E1

```bash
ros2 launch auv_gazebo full_simulation.launch.py \
  controller:=pid world:=oil_rig.sdf scenario:=E1 \
  offshore_physics:=false java_sea_preset:='' marine_life:=false \
  headless:=false camera_preview:=true
```

Gunakan `headless:=true camera_preview:=false` untuk berjalan tanpa jendela. Jika Gazebo di Distrobox tidak menemukan world, coba `export GZ_IP=127.0.0.1` untuk demo satu mesin. Jika GUI bermasalah di Wayland, coba `QT_QPA_PLATFORM=xcb QSG_RHI_BACKEND=opengl` sebelum perintah launch.

## Demo RL E3

Integrasi `rl_model` dan argumen spawn sudah tersedia di `main`. Setelah build dan sourcing seperti di atas, pastikan Python ROS dapat mengimpor `rclpy` dan `onnxruntime`:

```bash
/usr/bin/python3 -c "import rclpy, onnxruntime; print('ROS 2 dan ONNX Runtime siap')"
```

Jalankan dari root repo untuk membuka Gazebo, mengaktifkan arus dan ikan, lalu mengirim robot ke target tertentu. Jika ONNX Runtime ada di virtual environment dengan versi Python yang sama dengan ROS 2, tambahkan `rl_python:=/path/ke/venv/bin/python`.

```bash
ros2 launch auv_gazebo full_simulation.launch.py \
  controller:=rl rl_model:=inspect_policy.onnx \
  scenario:=E3 offshore_physics:=true marine_life:=true \
  spawn_x:=-26.0 spawn_y:=-16.0 spawn_z:=-0.25 \
  target_x:=9.6 target_y:=7.0 target_z:=-6.0
```

- **Spawn** memakai koordinat Gazebo `world`. **Target** dipublikasikan dalam frame `odom`, dengan X dan Y relatif ke posisi spawn dan Z mengikuti kedalaman absolut. Dalam contoh ini target setara dengan `(-16.4, -9.0, -6.0)` di `world`. Baca [kontrak frame dan topik](contracts/topics_contract.md).
- Contoh memakai preset default `java_sea_west_monsoon`. Untuk memakai profil dasar E3, kosongkan preset dengan `java_sea_preset:=''`. Matikan `offshore_physics` juga bila ingin mengisolasi profil arus dasar benchmark dari gelombang dan turbulensi.
- Jika `orbit_rig:=true` dan target tidak diisi, mission planner mengirim rute waypoint mengelilingi rig. Mengisi `target_x`, `target_y`, atau `target_z` seperti contoh di atas memilih satu target tetap. Rute orbit memakai offset spawn yang ditentukan dalam kode mission planner; sesuaikan rute jika mengubah spawn.
- Ganti ke `controller:=pid` atau `controller:=cascaded` untuk menjalankan kontroler non-RL, atau gunakan `rl_model:=inspect_policy_nodr.onnx` untuk policy SAC yang dilatih tanpa domain randomization. Launch saat ini meneruskan kedua pilihan non-RL ke node kontrol yang sama.

Pantau simulasi dari terminal kedua setelah sourcing:

```bash
ros2 topic echo /odom/filtered --field pose.pose.position
ros2 topic hz /rl/observation
rviz2 -d evaluation/rviz/inspection_monitor.rviz --ros-args -p use_sim_time:=true
```

## Environment latihan AI

Latihan berlangsung di `SubmergedInspectEnv`, environment Python berbasis Gymnasium dengan model gerak Fossen. Setiap episode menempatkan robot dan target pada skenario oil rig. AI menerima **40 angka observasi** dan menghasilkan **4 aksi**.

| Observasi | Isi |
| --- | --- |
| 9 keadaan robot | Posisi relatif target, kesalahan arah, kecepatan linear dan yaw |
| 15 sektor sonar | Perkiraan jarak di depan robot |
| 16 sektor LiDAR | Perkiraan jarak di sekeliling robot |

Empat aksi mengatur surge (maju/mundur), sway (geser), heave (naik/turun), dan yaw (berputar). Environment menghitung gerakan menggunakan massa, drag, gaya apung, arus, dan gelombang. Reward mempertimbangkan kemajuan menuju target, jarak aman, gerakan, dan tabrakan.

Konfigurasi utama menggunakan dua lintasan: **7 waypoint** di sekitar kaki rig, atau **5 waypoint** melewati celah pipa. Probabilitas memilih celah pipa adalah 35%. Domain randomization memvariasikan kondisi latihan, termasuk arus, drag, dan noise sensor.

```text
Fossen / Gymnasium → pelatihan SAC atau PPO → ekspor ONNX → ROS 2 + Gazebo
```

![Grafik reward PPO selama evaluasi berkala](evaluation/results/anggota_3/ppo_eval.png)

*Grafik evaluasi PPO dari latihan offline. Rincian seed dan metode tersedia pada [laporan Worker 5](evaluation/results/anggota_3/README.md).*

Baca [penjelasan environment](rl_training/envs/README.md), [konfigurasi latihan](rl_training/training/configs/v2_main.yaml), dan [panduan training](rl_training/README.md).

## Hasil pengujian

Hasil berikut berasal dari catatan eksperimen tim. Kondisi, seed, dan simulator dicantumkan agar tiap angka dapat ditafsirkan sesuai percobaannya.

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

Rekam dari terminal lain ketika simulasi sudah berjalan. Contoh berikut merekam trial E3:

```bash
bash evaluation/scripts/record_experiment_bag.sh E3 sac 01 120
python3 evaluation/scripts/evaluate_bag.py \
  --bag evaluation/bags/E3/sac/trial_01 --world oil_rig \
  --output-dir evaluation/results/E3_sac_trial_01
```

CLI evaluator memakai offset `(-17, -9)` untuk oil rig, sedangkan spawn default launch saat ini `(-19.5, 0.0)`. Untuk spawn default saat ini maupun spawn khusus, pakai offset X dan Y yang sesuai saat memanggil `evaluate_telemetry(..., spawn_offset_xy=...)`, terutama untuk mencocokkan titik retakan dengan ground truth. Lihat [panduan evaluasi](evaluation/README.md) untuk agregasi trial, plot, dan evaluasi model offline.

## Struktur repo

| Folder | Isi |
| --- | --- |
| [`ros2_ws/src/`](ros2_ws/src/) | Model BlueROV2, Gazebo dan bridge, EKF dan alokasi thruster, persepsi/PID, inferensi RL, dan pesan ROS 2 |
| [`contracts/`](contracts/) | Topik, frame, parameter hidrodinamika, dan profil arus |
| [`rl_training/`](rl_training/) | Simulator Fossen, pelatihan SAC/PPO, konfigurasi DR, dan ekspor ONNX |
| [`evaluation/`](evaluation/) | Ground truth, perekam rosbag, evaluator, RViz, dan hasil |
| [`docs/`](docs/) dan [`ppt/`](ppt/) | Laporan simulasi, dokumentasi, dan pitch deck |

Model `inspect_policy.onnx` menerima 40 fitur: 9 untuk keadaan relatif dan gerak, 15 sektor sonar, dan 16 sektor LiDAR. Model menghasilkan 4 aksi (surge, sway, heave, yaw). `sensor_processor_node` menyusun observasi, `rl_policy_node` mengirim `/cmd_wrench`, dan `thruster_allocator_node` menerjemahkannya menjadi perintah untuk 8 thruster. Lihat [panduan pelatihan](rl_training/README.md) dan [kontrak observasi](contracts/topics_contract.md#3-deep-rl-space-contract-o_t--a_t).
