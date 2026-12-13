# `auv_gazebo` — lingkungan inspeksi AUV (Anggota 2)

Package ini menyediakan world inspeksi struktur bawah laut, defect lokal yang terlihat kamera, profil arus E1–E4, bridge ROS 2–Gazebo, dan satu launch yang menjalankan model robot dari `auv_description`. Nama topic dan tipe message mengikuti [`contracts/topics_contract.md`](../../../contracts/topics_contract.md); parameter hidrodinamika mengikuti [`contracts/hydrodynamics_params.yaml`](../../../contracts/hydrodynamics_params.yaml).

## Cakupan dan arsitektur

Anggota 2 mengerjakan T2.2 dan menyiapkan interface untuk T4.1 serta data eksperimen T5.1. Package tidak mengambil alih EKF, controller, detector, mission planner, atau training DRL anggota lain.

```mermaid
flowchart LR
  L[simulation.launch.py] --> W[Gazebo Harmonic: submerged_pier]
  L --> A1[auv_description: BlueROV2 Heavy]
  W --> G[Struktur, seabed, collision, lighting]
  A1 --> B[ros_gz_bridge]
  C[current_disturbance_node] -->|Vector3| B
  B -->|Vector3d| H[Hydrodynamics current topic]
  B --> D[DVL raw]
  D --> R[dvl_stamp_relay]
  R -->|/dvl/vel, dvl_link, sim time| A3[EKF Anggota 3]
  B --> S[IMU, depth, RGB, sonar, thrusters]
  C --> CL[Current CSV]
  R --> RC[Robot response CSV]
```

## Isi package

| Path | Fungsi |
| --- | --- |
| `worlds/submerged_pier.sdf` | World ENU, physics 1 ms, sistem sensor, seabed, struktur, lampu |
| `models/submerged_pier/`, `models/steel_pile/` | Pier, footing, pipa baja, collision geometry, material |
| `models/concrete_cracks/` | Tiga patch foto SDNET2018 ber-UV pada permukaan silinder, masing-masing 60×60 mm dan berwarna bawah air |
| `models/steel_corrosion/`, `models/marine_biofouling/` | Mesh dan decal procedural untuk dua kelas defect selain retak |
| `config/scenarios.json` | Parameter current E1–E4 |
| `config/defect_ground_truth.json` | ID, kelas, koordinat, orientasi, ukuran, objek, dan asset defect |
| `config/ros_gz_bridge.yaml` | Topic bridge sensor, current, dan delapan thruster |
| `launch/simulation.launch.py` | Menyalakan Gazebo, spawn robot A1, bridge, current, DVL relay, recorder |
| `scripts/current_profile.py` | Fungsi profil current deterministik dan pure Python |
| `scripts/current_disturbance_node.py` | Publisher `/environment/ocean_current` dan logger CSV |
| `scripts/dvl_stamp_relay.py` | Menambahkan stamp clock ROS dan frame `dvl_link` pada DVL raw |
| `scripts/robot_response_recorder.py` | Merekam kecepatan DVL robot ke CSV |
| `scripts/measure_sensor_rates.py` | Mengukur rate dari header timestamp simulasi; opsional menyimpan frame RGB PNG |
| `scripts/thruster_surge_probe.py` | Probe T1–T4 seimbang yang selalu mengirim nol setelah pulse |
| `scripts/thruster_channel_probe.py` | Pulse T1–T8 satu per satu dan merekam ringkasan respons DVL |
| `scripts/generate_defect_meshes.py`, `generate_defect_textures.py` | Generator geometri defect dan tekstur material lokal |
| `scripts/generate_sdnet_underwater_textures.py` | Mengubah foto retak SDNET2018 menjadi tekstur cyan dengan haze, red-channel absorption, blur ringan, lampu ROV, dan partikel halus |
| `models/soft_coral_set/meshes/` | 24 mesh karang GLB terpisah, diekspor dari `soft_coral_set.glb` yang disediakan di root project |
| `models/seabed_ground/meshes/seabed_ground.glb` | Permukaan pasir 30 × 30 m dengan relief rendah dan material pasir bertekstur |
| `scripts/generate_coral_environment.py` | Membuat 160 instance karang dalam gugus yang tersebar, dengan variasi aset, skala, dan rotasi baru di setiap build |
| `test/test_environment_contract.py` | Tes kontrak file, bridge, asset, konfigurasi, dan reproducibility |

Build `auv_gazebo` membuat layout 160 karang acak dan memasang world hasilnya di `install/auv_gazebo/share/auv_gazebo/worlds/submerged_pier.sdf`. Layout baru dipilih pada setiap build. Untuk membuat layout tetap saat menjalankan generator langsung, gunakan `--seed <angka>`; area pendekatan ke pier dan posisi awal ROV dibiarkan kosong. Karang adalah visual tanpa collision, sedangkan collision seabed tetap berupa slab datar agar fisika robot stabil.

## Koordinat dan layout

REP-103/ENU digunakan: `+X` ke depan, `+Y` ke kiri, `+Z` ke atas, permukaan air konseptual di `z=0`, dan seabed di sekitar `z=-7.85 m`.

| Objek | Posisi / ukuran |
| --- | --- |
| Pier shaft | pusat `(3.0, 0.0, -3.65) m`, radius `0.55 m`, tinggi `7.0 m` |
| Footing | pusat relatif `(0, 0, -3.85) m`, ukuran `2.8 × 2.8 × 0.7 m` |
| Pipa baja | pusat `(5.2, 2.5, -4.45) m`, radius `0.14 m`, tinggi `6.8 m` |
| BlueROV2 default | CoM `(0.95, 0, -3.65) m`, yaw `0 rad`; berjarak `1.50 m` dari shaft |
| Inspection region pier | orbit dan inspeksi beberapa elevasi di sekitar shaft; detector/controller anggota lain menentukan lintasan |

`spawn_x`, `spawn_y`, `spawn_z`, dan `spawn_yaw` dapat diubah pada launch. Decal tidak mempunyai collision; shaft, footing, pipe, dan seabed mempunyai collision geometry. Buoyancy dibatasi ke displacement volume `bluerov2_heavy::base_link`, sehingga struktur statis tidak ikut mendapat gaya apung.

Pencahayaan teal dan sedikit partikel memberi kesan air keruh. Ini bukan scattering optik, plume sedimen dinamis, gelombang, atau CFD. Tekstur crack memakai foto SDNET2018 yang diberi augmentasi lokal; corrosion dan biofouling tetap aset procedural lokal.

## Defect dan ground truth

Tiga kelas yang disediakan: `crack`, `corrosion`, dan `biofouling`. Retak sekarang memakai tiga foto cracked bridge-deck SDNET2018, dipetakan ke panel mesh melengkung pada silinder beton. Citra sumbernya berupa subimage `60×60 mm`; panel simulasi diperbesar `5×` menjadi `30×30 cm` supaya crack tetap terbaca oleh kamera 640×480 dari jarak inspeksi 1.5 m. Varian air mengubah warna dan kejernihan, tetapi mempertahankan pola crack pada foto sumber. Ground truth mencatat ID file sumber, faktor skala, dan tekstur hasil untuk setiap crack. Korosi masih berupa patch oranye dan biofouling patch hijau.

Untuk membangun ulang tekstur dan patch dari sampel sumber yang tersimpan:

```bash
cd ros2_ws
source /opt/ros/jazzy/setup.bash
python3 src/auv_gazebo/scripts/generate_sdnet_underwater_textures.py
python3 src/auv_gazebo/scripts/generate_defect_meshes.py
```

File `config/defect_ground_truth.json` memuat ID dan posisi masing-masing cacat, ukuran visual, sudut, objek induk, dan path asset. Daftar `negative_samples` berisi lokasi permukaan bersih untuk benchmark. Pengukuran detector, precision/recall, dan pengumpulan dataset menjadi bagian A4/A8.

## Physics dan current disturbance

World memakai DART, FCL, gravity `0 0 -9.81 m/s²`, timestep `0.001 s`, `1000 Hz`, densitas air `1025 kg/m³`, Sensors OGRE2, IMU, buoyancy, UserCommands, dan SceneBroadcaster. Model A1 membawa hydrodynamics dan thruster system sesuai kontrak.

| Skenario | Profil yang diterbitkan |
| --- | --- |
| E1 | Air tenang, `0 m/s` |
| E2 | Arus lateral world `+Y`, `0.5 m/s`, arah `90°` |
| E3 | Besar arus seeded `0.2–0.6 m/s`, arah berubah; knot tiap `8 s` waktu simulasi |
| E4 | Profil current sama dengan E3 untuk seed sama; dipakai untuk eksperimen ablation DR anggota 5/6 |

Node menerbitkan pada 10 Hz waktu simulasi. CSV mencatat waktu, skenario, trial, seed, besar, arah, dan komponen XYZ. Current masuk ke `/model/bluerov2_heavy/ocean_current`, yang diterima oleh hydrodynamics plugin A1; ia bukan sekadar animasi.

## ROS–Gazebo interface

| ROS 2 | Tipe | Peran |
| --- | --- | --- |
| `/clock` | `rosgraph_msgs/msg/Clock` | Clock simulasi |
| `/imu/data` | `sensor_msgs/msg/Imu` | IMU, frame `imu_link` |
| `/dvl/vel` | `geometry_msgs/msg/TwistWithCovarianceStamped` | DVL, frame `dvl_link`, stamp simulation time |
| `/depth` | `sensor_msgs/msg/FluidPressure` | Tekanan, frame `depth_link` |
| `/cam/rgb` | `sensor_msgs/msg/Image` | Kamera depan RGB 640×480 |
| `/sonar` | `sensor_msgs/msg/PointCloud2` | Aproksimasi multibeam 5×3 sektor, 15 Hz |
| `/environment/ocean_current` | `geometry_msgs/msg/Vector3` | ROS-to-Gazebo current vector |
| `/thrusters/cmd_1` … `/thrusters/cmd_8` | `std_msgs/msg/Float64` | Perintah thrust per channel sesuai kontrak |

Gazebo DVL dijembatani ke `/dvl/vel_raw`, lalu hanya `dvl_stamp_relay` menerbitkan topic kontrak `/dvl/vel`. Pola ini mencegah dua publisher pada topic kontrak.

## Dependencies dan build

Runtime yang telah dipakai: Ubuntu 24.04 di WSL2, ROS 2 Jazzy, Gazebo Harmonic / Gazebo Sim `8.15.0`, `ros_gz_sim`, `ros_gz_bridge`, Python `3.12.3`, CMake `3.28.3`, GCC `13.3`. WSLg tersedia (`DISPLAY=:0`, `WAYLAND_DISPLAY=wayland-0`). GPU vendor tidak diukur. Dependency package: `auv_description`, `ros_gz_sim`, `ros_gz_bridge`, `launch`, `launch_ros`, `rclpy`, `geometry_msgs`, `sensor_msgs`, `robot_state_publisher`, `xacro`, dan `ament_cmake_pytest`.

Di Ubuntu bersih, dependency sistem yang dipakai saat menyiapkan WSL:

```bash
sudo apt update
sudo apt install ros-jazzy-ros-gz ros-jazzy-xacro ros-jazzy-robot-state-publisher ros-jazzy-ament-cmake-pytest
```

Build dan tes yang telah dijalankan:

```bash
cd ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-up-to auv_gazebo
source install/setup.bash
colcon test --packages-select auv_gazebo
colcon test-result --verbose
```

Hasil verifikasi terakhir: 2 package terbangun (`auv_description`, `auv_gazebo`); 12 tes lulus, 0 error, 0 failure, 0 skipped.

## Menjalankan E1–E4

Setelah `source install/setup.bash`, jalankan satu skenario per terminal:

```bash
ros2 launch auv_gazebo simulation.launch.py scenario:=E1 headless:=true trial_id:=e1_001 seed:=1
ros2 launch auv_gazebo simulation.launch.py scenario:=E2 headless:=true trial_id:=e2_001 seed:=1
ros2 launch auv_gazebo simulation.launch.py scenario:=E3 headless:=true trial_id:=e3_001 seed:=42
ros2 launch auv_gazebo simulation.launch.py scenario:=E4 headless:=true trial_id:=e4_001 seed:=42
```

GUI diuji dengan `headless:=false`; simulator dibuka lewat WSLg. `simulation.launch.py` menambahkan resource path model dan system plugin A1 dari package index, jadi `GZ_SIM_SYSTEM_PLUGIN_PATH` tidak perlu diset manual. Hanya ada satu proses Gazebo; launch A1 dipakai untuk spawn robot dan bridge.

Secara default, current dan response CSV ada di `~/.ros/auv_gazebo/`. Override dengan `current_log:=/path/file.csv` dan `response_log:=/path/file.csv`. Contoh sudut inspeksi pipa baja:

```bash
ros2 launch auv_gazebo simulation.launch.py scenario:=E1 spawn_x:=3.56 spawn_y:=2.5 spawn_z:=-5.55 spawn_yaw:=0.0
```

## Pengukuran dan validasi runtime

Saat simulator sedang aktif, alat ukur berikut menghitung rate dari `header.stamp`, bukan wall time, dan dapat mengambil frame kamera pertama:

```bash
ros2 run auv_gazebo measure_sensor_rates.py --duration 20 --output sensor_rates.json --camera-output camera_frame.png
```

Hasil runtime E1 yang direkam: IMU `~193–200 Hz`, DVL `10 Hz`, depth `20 Hz`, kamera `~20–22 Hz` pada WSL, sonar `15 Hz`. Kontrak kamera `15–30 Hz` terpenuhi; kapasitas WSL membuat rate di bawah update rate model `30 Hz`.

Untuk pulse surge seimbang terbatas (probe selalu mengirim `0 N` di akhir):

```bash
ros2 run auv_gazebo thruster_surge_probe.py --duration 5 --thrust 1.0
```

Command di atas hanya untuk validasi dengan simulator uji. Verifikasi semua arah thrust memakai pola allocator A3 pada area aman.

## Hasil eksperimen yang tersimpan

File aktual ada di [`evaluation/results/anggota_2/`](../../../evaluation/results/anggota_2/): current dan response CSV E1–E4, rate sensor JSON, frame kamera, validasi kontak, hasil pulse individual delapan thruster, dan catatan runtime. Pada run yang direkam, E1 menghasilkan mean besar kecepatan DVL sekitar `0.00348 m/s`; E2 dengan current `0.5 m/s` menghasilkan sekitar `0.459 m/s`. Nilai E3/E4 tergantung jendela sampling dan seed; detailnya ada di CSV dan implementation report. Ini demonstrasi efek environment, bukan skor controller atau RL.

## Integrasi anggota lain

1. Build dari root `ros2_ws`, source `install/setup.bash`, lalu launch satu skenario.
2. A3 dapat subscribe `/imu/data`, `/dvl/vel`, dan `/depth`; DVL sudah memiliki frame dan clock.
3. A4/A7 dapat subscribe `/cam/rgb` dan `/sonar`; A7 dapat membandingkan inspeksi dari beberapa `spawn_z`/`spawn_yaw`.
4. A3 mengirim delapan channel `/thrusters/cmd_1` sampai `_8`; bridge meneruskannya ke joint A1. `thruster_channel_probe.py` menguji tiap channel secara terpisah dan menyimpan ringkasan DVL.
5. A5/A6 membandingkan E3/E4 dengan seed dan trial ID yang dicatat di current CSV.
6. A8 menggabungkan output detector/evaluator dengan current dan response CSV; controller, `/odom/filtered`, `/inspect_surface`, dan `/fsm/state` harus diluncurkan dari package anggota pemiliknya.

Bag-of-recording untuk full-stack setelah topic anggota lain tersedia:

```bash
ros2 bag record -o evaluation_run /clock /odom/filtered /dvl/vel /depth /cam/rgb /sonar /cmd_wrench /thrusters/pwm /inspect_surface /fsm/state
```

## Keterbatasan yang diketahui

- Current adalah gangguan deterministik berarah, bukan CFD/turbulensi atau gelombang.
- Air keruh hanya diwakili warna, pencahayaan, dan partikel visual; belum ada scattering optik atau plume sedimen.
- Crack adalah foto dataset yang diberi augmentasi visual bawah air. Ukuran panel diperbesar 5× untuk kamera simulasi, jadi skala fisiknya tidak langsung sama dengan subimage sumber. Korosi dan biofouling masih berupa patch procedural. SDNET2018 menyediakan label kelas per patch, bukan pixel mask; tekstur simulasi ini bukan anotasi segmentation ground-truth.
- Uji kontrol bebas bergerak dari `x=0.95 m` ke `x=2.20 m` saat T1–T4 diberi 2 N selama 6 s; probe kontak dengan perintah sama di `x=2.30 m` tertahan dekat pier. Lintasan orbit penuh dan tabrakan dari pendekatan kontinu belum diuji dengan controller.
- Tiap channel T1–T8 sudah dipulse sendiri dan respons DVL terekam. Ini pemeriksaan fungsional dasar, bukan identifikasi penuh TAM, kalibrasi gaya, atau validasi kontrol yaw/roll/pitch.
- GUI berjalan di WSLg, tetapi penghentian GUI lewat Ctrl+C pada sesi ini perlu eskalasi sinyal; headless berhenti bersih.
- `gz_frame_id` pada sensor model A1 memunculkan warning parser SDF yang tidak mengenal extension tersebut; runtime tetap menerbitkan frame yang disepakati.
- Tidak ada controller, EKF, detector, mission planner, atau model DRL anggota lain di scope package ini.

## Atribusi aset

Foto crack berasal dari SDNET2018 (Maguire, Dorafshan & Thomas, Utah State University, 2018), dataset CC BY 4.0. Tiga file yang disimpan adalah `7003-16.jpg`, `7006-134.jpg`, dan `7009-238.jpg` dari subkelas bridge-deck/cracked; source JPG tetap disertakan di `models/concrete_cracks/materials/`, sedangkan PNG adalah hasil augmentasi lokal. Data diambil dari [repositori sampel SDNET2018](https://github.com/tomardivyanshu26/Crack-Detection-Dataset) yang mengidentifikasi sumber dan sitasi dataset. Sitasi: Maguire, M., Dorafshan, S., & Thomas, R. J. (2018), [SDNET2018: A concrete crack image dataset for machine learning applications](https://digitalcommons.usu.edu/all_datasets/48/), DOI `10.15142/T3TD19`.

Aset beton umum, corrosion, dan biofouling dibuat lokal oleh script package. Model visual BlueROV2 dimiliki `auv_description`; ikuti atribusi di package A1.
