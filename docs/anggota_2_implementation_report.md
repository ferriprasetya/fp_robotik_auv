# Laporan Implementasi Final Project Robotika — Anggota 2

**Peran:** Underwater Simulation Environment & ROS 2–Gazebo Integration  
**Tanggal validasi:** 11 Desember 2026  
**Runtime:** Ubuntu 24.04 di WSL2, ROS 2 Jazzy, Gazebo Harmonic / Gazebo Sim 8.15.0

## A. Executive Summary

World inspeksi submerged pier, asset defect, current disturbance E1–E4, bridge ROS 2–Gazebo, launch, recorder, dan alat ukur sensor sudah diimplementasikan. Build terbaru mencakup `auv_description` dan `auv_gazebo`; 12 tes otomatis lulus. Simulator berjalan headless dan GUI; kamera menghasilkan frame aktual yang memperlihatkan defect. Eksperimen E1–E4 menghasilkan current dan response CSV. Current E2 `0.5 m/s` berkaitan dengan kecepatan DVL robot rata-rata `0.459 m/s`, sedangkan baseline E1 sekitar `0.00348 m/s` pada run tersimpan.

T2.2 selesai untuk fungsi inti. Validasi full TAM delapan thruster, orbit dengan controller, dan integrasi node milik anggota lain belum dilakukan; batasnya dicatat pada checklist, bukan diklaim sebagai PASS.

## B. Implementation Summary

1. **World bawah laut:** seabed, submerged pier, footing, pipa baja, pencahayaan teal, physics 1 ms, DART/FCL, Sensors OGRE2, dan buoyancy yang hanya diterapkan pada displacement volume AUV.
2. **Defect benchmark:** tiga patch retak memakai foto SDNET2018 yang diberi augmentasi tampilan bawah air dan dipetakan ke panel UV di pier; corrosion oranye dan biofouling hijau tetap berupa aset procedural. Ground truth menyimpan kelas, posisi, ukuran, dan sumber tekstur.
3. **Current disturbance:** E1 tenang, E2 konstan, E3 dinamis seeded, E4 profil setara E3 untuk ablation. Node mencatat vector current dengan waktu simulasi.
4. **Bridge:** topic sensor dan aktuator mengikuti kontrak. DVL raw dialihkan ke `/dvl/vel_raw`; relay tunggal menerbitkan `/dvl/vel` dengan `dvl_link` dan ROS simulation time.
5. **Launch integrasi:** satu launch menjalankan world, spawn model A1, bridge, current publisher, DVL relay, dan recorder. System plugin/resource path ditemukan lewat package index sehingga tidak membutuhkan path manual.
6. **Validasi dan evidence:** script mengukur rate dari header timestamp simulasi, merekam frame PNG kamera, serta probe surge sinkron yang mengirim nol setelah pulse.

## C. Files Created and Modified

| Lokasi | Perubahan | Fungsi |
| --- | --- | --- |
| `ros2_ws/src/auv_gazebo/worlds/submerged_pier.sdf` | Baru | Physics, lighting, seabed, dan susunan lokasi |
| `ros2_ws/src/auv_gazebo/models/` | Baru/diubah | Pier, pipe, collision geometry, tekstur, dan tiga kelas decal |
| `ros2_ws/src/auv_gazebo/config/scenarios.json` | Baru | Parameter E1–E4 |
| `ros2_ws/src/auv_gazebo/config/defect_ground_truth.json` | Baru | Defect IDs, classes, koordinat, dimensi, asset, negative samples |
| `ros2_ws/src/auv_gazebo/models/concrete_cracks/materials/` | Baru | Tiga foto crack sumber SDNET2018 yang dipertahankan tanpa augmentasi |
| `ros2_ws/src/auv_gazebo/models/submerged_pier/materials/crack_underwater_*.png` | Baru | Tiga varian tekstur crack berwarna cyan/teal dengan haze, penyerapan merah, blur ringan, pencahayaan, dan partikel |
| `ros2_ws/src/auv_gazebo/scripts/generate_sdnet_underwater_textures.py` | Baru | Membuat ulang tekstur hasil augmentasi secara deterministik dari foto sumber |
| `ros2_ws/src/auv_gazebo/config/ros_gz_bridge.yaml` | Diubah | Mapping sensor, current, DVL raw, delapan thruster |
| `ros2_ws/src/auv_gazebo/launch/simulation.launch.py` | Baru | Launch end-to-end, spawn, environment path, current, relay, recorder |
| `ros2_ws/src/auv_gazebo/scripts/` | Baru/diubah | Current profile/node, DVL relay, recorder, asset generators, rate probe, surge probe |
| `ros2_ws/src/auv_gazebo/CMakeLists.txt`, `package.xml` | Diubah | Install asset/script dan deklarasi dependency/test |
| `ros2_ws/src/auv_gazebo/test/test_environment_contract.py` | Baru | 12 tes kontrak dan konsistensi package |
| `ros2_ws/src/auv_gazebo/README.md` | Ditulis ulang | Build, run, interface, hasil, integrasi, batasan |
| `docs/anggota_2_implementation_report.md` | Baru | Laporan ini |
| `ros2_ws/src/auv_description/launch/spawn_robot.launch.py` | Diubah untuk integrasi | Quote path xacro, konversi `use_sim_time` menjadi bool, argumen yaw spawn |
| `evaluation/results/anggota_2/` | Baru | CSV, JSON rate, camera frames, probe collision, dan validation log |

## D. Build and Test Results

Perintah final yang dijalankan di workspace ROS:

```bash
cd ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-up-to auv_gazebo
source install/setup.bash
colcon test --packages-select auv_gazebo
colcon test-result --verbose
```

Revalidasi setelah revisi tekstur SDNET2018: `colcon build --packages-up-to auv_gazebo` berhasil membangun `auv_description` dan `auv_gazebo`; `colcon test --packages-select auv_gazebo` lulus **12/12 tes, 0 errors, 0 failures, 0 skipped**. Generator tekstur SDNET juga berhasil dijalankan. Frame kamera dan rate sensor hasil runtime tersimpan pada evidence di bawah.

Runtime validation yang berhasil:

- `ros2 launch auv_gazebo simulation.launch.py scenario:=E1 headless:=true` berjalan tanpa set system plugin path manual; bridge arus memiliki publisher dan subscriber Gazebo.
- Topic `/clock`, `/imu/data`, `/dvl/vel_raw`, `/dvl/vel`, `/depth`, `/cam/rgb`, `/sonar`, current, dan delapan command thruster muncul.
- BlueROV2 berhasil di-spawn. DVL menerima stamp simulasi dan `frame_id=dvl_link`; IMU `imu_link`; tekanan `depth_link`.
- Headless mode berhenti bersih. GUI mode membuka jendela `Gazebo Sim (Ubuntu-24.04)` lewat WSLg; sesi GUI ini perlu penghentian paksa setelah Ctrl+C.
- `gz sdf -k` menerima model SDF `concrete_cracks` dan `submerged_pier`; world SDF juga lolos pemeriksaan struktur XML dan include asset oleh tes kontrak. Smoke test E1–E4 sebelumnya serta frame kamera SDNET membuktikan simulasi dan tekstur tampil saat runtime.

## E. Actual Quantitative Results

| Target | Hasil aktual | Status |
| --- | --- | --- |
| Physics timestep | SDF berisi `0.001 s`; parser/runtime menerima world | PASS |
| Rate IMU | `193–200 Hz` berdasarkan header simulation time | PASS |
| Rate DVL | `10 Hz`, frame `dvl_link` | PASS |
| Rate depth | `20 Hz`, frame `depth_link` | PASS |
| Rate kamera | `19.9–26.7 Hz`, `640×480`, `rgb8` (WSL; beberapa sesi) | PASS; di bawah update rate model 30 Hz karena performa WSL |
| Rate sonar | `15 Hz`, 5×3 sektor / 15 titik sektor | PASS |
| E1 current | `0 m/s`; 30 sampel pada file run tersimpan | PASS |
| E1 mean besar kecepatan DVL | `0.00348 m/s`; 299 sampel response | PASS sebagai baseline aktual |
| E2 current | `0.500 m/s` pada `+Y`; 30 sampel yang tersimpan | PASS |
| E2 mean DVL speed | `0.45942 m/s`, arah dominan `+Y` | PASS; menunjukkan current memengaruhi robot |
| E3 current | run seed 42: rentang teramati `0.311–0.555 m/s` | PASS dalam rentang target `0.2–0.6 m/s` |
| E4 current | run seed 42: rentang teramati `0.310–0.557 m/s` | PASS; profil dikonfigurasi identik dengan E3 |
| E3/E4 reproducibility | generator memakai profil dan seed yang sama; tes otomatis reproducibility lulus | PASS |
| Thruster 1–8 | Pulse satu per satu `2 N`, masing-masing 2 s; semua delapan kanal mendapat subscriber Gazebo dan menghasilkan sampel DVL. Mean besar kecepatan tercatat `0.034–0.148 m/s` | PASS untuk respons dasar tiap channel; bukan identifikasi TAM penuh |
| Surge bebas sebagai kontrol | Spawn `x=0.95 m`; T1–T4 masing-masing 2 N selama 6 s; pose `x=0.950→2.200 m` | PASS gerak tanpa halangan |
| Kontak hull–pier | Spawn `x=2.30 m`; pola dan durasi yang sama dengan kontrol; pose tetap `x≈2.300 m` | PASS untuk validasi kontak terbatas; tidak mewakili orbit penuh |
| Build package | 2 package selesai | PASS |
| Automated test | 12/12; 0 error/failure/skip | PASS |

CSV hasil per skenario ada di `evaluation/results/anggota_2/E{1,2,3,4}_{current,response}.csv`. Nilai rata-rata berasal dari jendela run yang berbeda panjangnya; gunakan data mentah untuk eksperimen formal dan jangan menafsirkannya sebagai skor controller.

## F. Visual Evidence

| Evidence | Isi |
| --- | --- |
| `evaluation/results/anggota_2/camera_frame_E1.png` | Kamera robot pada posisi spawn default; frame RGB asli ROS |
| `evaluation/results/anggota_2/camera_pier_defects.png` | Crack dan biofouling pada sisi beton dari sudut inspeksi |
| `evaluation/results/anggota_2/camera_steel_corrosion.png` | Patch corrosion pada pipa baja dari posisi stand-off |
| `evaluation/results/anggota_2/camera_sdnet_pier.png` | Frame aktual `/cam/rgb` ketika panel crack SDNET2018 terpasang pada pier |
| `evaluation/results/anggota_2/sensor_rates_sdnet.json` | Rate sensor dan informasi frame dari sesi pengambilan kamera SDNET |
| `evaluation/results/anggota_2/sensor_rates_E1.json` | Rate, rentang waktu simulasi, dimensi/encoding sensor |

File gambar diambil langsung dari `/cam/rgb` selama runtime, bukan dirender dari model mesh secara offline. Screenshot GUI dan video demonstrasi tidak disimpan.

## G. Definition of Done Checklist

| Acceptance criterion | Status | Bukti/catatan |
| --- | --- | --- |
| Underwater world berhasil dijalankan | PASS | Headless E1–E4 runtime launch |
| Submerged pier dan visual lokasi inspeksi tersedia | PASS | World SDF dan frame kamera |
| Collision geometry berfungsi | PASS | Probe kontak dekat shaft menahan pose; validasi pendek, bukan full trajectory |
| BlueROV2 berhasil di-spawn | PASS | `ros_gz_sim create` sukses |
| Ruang navigasi dan stand-off 1.5 m tersedia | PASS | Default CoM berjarak 1.5 m dari shaft; open area tercatat di world |
| Concrete cracks, steel corrosion, marine biofouling ada | PASS | Aset lokal, ground truth, tiga kelas visual |
| Ketiga defect berbeda secara visual | PASS | Crack gelap, corrosion oranye, biofouling hijau pada frame aktual |
| Defect dapat diamati melalui kamera robot | PASS | Frame beton dan frame pipa baja aktual |
| Ground-truth metadata tersedia dan sesuai aset | PASS | JSON divalidasi tes kontrak; posisi world dicocokkan |
| Physics timestep 1 ms | PASS | SDF dan build/runtime |
| Buoyancy bekerja | PASS | E1 depth/pose stabil; DVL mean besar kecepatan baseline `0.00348 m/s` |
| Hydrodynamics sesuai kontrak | PASS | Current topic punya subscriber plugin; E2 menggerakkan robot |
| Tidak ada instability dari environment | PASS | E1 berjalan stabil tanpa actuator command sepanjang run |
| Collision behavior diuji | PASS | Surge probe berhenti di area kontak dekat pier; simpan response CSV |
| E1 calm, E2 0.5 m/s, E3 0.2–0.6 m/s | PASS | Current CSV aktual E1/E2/E3 |
| E4 memakai profil setara E3 | PASS | Konfigurasi dan seed sama; tes profil deterministik lulus |
| Arus memengaruhi dinamika dan dapat dicatat | PASS | E1 vs E2 DVL serta current/response CSV |
| `/clock`, IMU, DVL, depth, kamera, sonar | PASS | Topic aktif dan rate sensor terukur |
| Delapan command thruster tersambung dan merespons | PASS | Pulse individual T1–T8; tabel per kanal ada di `thruster_channel_responses.csv`; belum mengukur gaya/arah dan TAM secara formal |
| Frame dan timestamp sensor | PASS | DVL, IMU, depth diverifikasi runtime; DVL stamp dari ROS sim clock |
| Tidak ada bridge error | PASS | Seluruh mapping dibuat; tidak ada error bridge pada smoke test |
| Sensor rates berbasis simulation time | PASS | `sensor_rates_E1.json` |
| Simulation launch dan headless mode | PASS | Launch E1–E4; proses headless clean exit |
| GUI mode diuji bila tersedia | PASS | WSLg menampilkan window Gazebo; GUI shutdown tidak clean di sesi ini |
| Scenario selection dan portable plugin/resource path | PASS | E1 tanpa manual environment variable; E1–E4 launch sukses |
| Package siap integrasi anggota lain | PASS | Package index, topic contract, launch, README |
| Dependency dan batasan anggota lain didokumentasikan | PASS | README dan bagian J laporan |
| Package build dan automated/runtime tests | PASS | 2 package, 12 tes, smoke tests dan CSV |
| README, report, instruksi, known limitations | PASS | File dokumentasi diperbarui |

## H. Integration Guide

- A3 mengonsumsi `/imu/data`, `/dvl/vel`, `/depth`; frame IMU/depth/DVL sudah terlihat di runtime.
- A4/A7 mengonsumsi `/cam/rgb` dan `/sonar`; frame camera aktual tersedia untuk detector.
- A3 mengirim `/thrusters/cmd_1` sampai `/thrusters/cmd_8`; bridge forward ke joint A1.
- A5/A6 menjalankan skenario E3/E4 dengan seed sama untuk ablation; node mencatat seed, trial, waktu, current.
- A8 dapat memakai current/response CSV bersama keluaran detector/evaluator. Node evaluator dan controller tetap dimiliki anggota terkait.

Semua nama, tipe, dan dimensi topic mengikuti kontrak; `/dvl/vel_raw` adalah topic internal sebelum relay, sedangkan consumer project menggunakan `/dvl/vel`.

## I. How to Run

```bash
cd ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-up-to auv_gazebo
source install/setup.bash
colcon test --packages-select auv_gazebo
colcon test-result --verbose
ros2 launch auv_gazebo simulation.launch.py scenario:=E1 headless:=true trial_id:=e1_001 seed:=1
ros2 launch auv_gazebo simulation.launch.py scenario:=E2 headless:=true trial_id:=e2_001 seed:=1
ros2 launch auv_gazebo simulation.launch.py scenario:=E3 headless:=true trial_id:=e3_001 seed:=42
ros2 launch auv_gazebo simulation.launch.py scenario:=E4 headless:=true trial_id:=e4_001 seed:=42
```

Untuk rate dan frame kamera:

```bash
ros2 run auv_gazebo measure_sensor_rates.py --duration 20 --output sensor_rates.json --camera-output camera_frame.png
```

## J. Remaining Issues and Dependencies

- Respons dasar kedelapan channel sudah terukur dengan pulse individual. Full TAM (gaya dan momen terhadap sumbu x/y/z), kalibrasi, serta validasi yaw/roll/pitch dengan allocator A3 belum dilakukan.
- Orbit kontinu beberapa elevasi serta station-keeping dengan controller belum diuji; package menyediakan geometri, posisi spawn, dan target stand-off.
- Kamera terukur `19.9–26.7 Hz` pada WSL, di bawah update rate model 30 Hz; hasilnya masih sesuai batas kontrak 15–30 Hz. Real-time factor kurang dari 1.
- GUI WSLg tampil, tetapi Ctrl+C di sesi tes tidak menutupnya cleanly. Headless adalah mode paling stabil untuk batch.
- `gz_frame_id` adalah extension yang memicu warning parser SDF pada A1; message frame runtime tetap benar.
- Visual turbidity belum memodelkan scattering optik; A4/A8 tetap perlu menjalankan evaluasi detector.
- Crack pada pier memakai tiga foto cracked bridge-deck SDNET2018 dengan augmentasi warna/kejernihan bawah air yang mempertahankan pola crack. Karena foto sumber berukuran patch 60×60 mm, tiap panel simulasi diperbesar 5× menjadi 30×30 cm agar crack terlihat dari kamera 640×480 pada jarak inspeksi 1.5 m. Faktor ini tercatat pada ground truth; dimensi panel bukan skala asli sampel.
- SDNET2018 menyediakan label kelas untuk keseluruhan patch, bukan mask piksel crack. Tekstur ini cocok sebagai tampilan visual untuk simulasi, tetapi tidak menghasilkan anotasi segmentation ground truth. Korosi dan biofouling masih procedural.
- EKF, baseline PID, mission planner, detector, RL training/policy, dan evaluator adalah dependency tim yang belum digabungkan ke run ini.

## K. Final Assessment

- **T2.2:** Selesai untuk world, asset, bridge, current, launch, dan validasi mandiri. Core DoD terpenuhi dengan uji yang tercatat.
- **T4.1:** Interface dan launch siap digabungkan; uji full stack menunggu node A3/A4/A7/A8. Dukungan anggota 2 selesai.
- **T5.1:** Current/response runs E1–E4, seed, ground truth, dan kamera tersedia untuk benchmark. Tiga tekstur crack memakai sampel SDNET2018 yang dicatat ID-nya di ground truth; analisis detector dan metrik kontrol menunggu implementasi A4/A5/A6/A8.
