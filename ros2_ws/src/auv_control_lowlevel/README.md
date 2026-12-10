# auv_control_lowlevel | Anggota 3

Paket T2.3 menjalankan EKF 3D dan alokasi thrust BlueROV2 Heavy. EKF memadukan
orientasi dan laju sudut IMU, kecepatan linear DVL, serta posisi Z dari sensor
kedalaman. Outputnya /odom/filtered dan TF odom ke base_link pada 50 Hz.
Posisi XY terintegrasi dari kecepatan DVL sehingga drift XY tetap perlu diukur.

Allocator membangun setiap kolom TAM dari arah gaya dan hasil r x d dalam
base_link (FLU). Wrench feasible memakai solusi minimum-norm. Di luar batas
aktuator, allocator meminimalkan residual wrench berbobot terhadap kapasitas
tiap sumbu dengan batas per thruster dari kontrak. /thrusters/cmd_1 hingga
/thrusters/cmd_8 dan /thrusters/pwm membawa perintah gaya dalam Newton, urut
T1 sampai T8. Bila perintah berhenti, output kembali nol setelah 0,25 detik
waktu ROS. Koreksi roll/pitch memakai orientasi dan laju sudut odometri yang
masih segar. Untuk baseline PID 6-DOF, matikan koreksi internal.

## Build dan uji offline

Ekstrak ZIP di root repo agar file masuk ke ros2_ws/src/auv_control_lowlevel.
Jalankan dari root repo pada lingkungan ROS 2 tim.

```bash
export AUV_REPO="$PWD"
cd "$AUV_REPO/ros2_ws"
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-select auv_description auv_gazebo auv_control_lowlevel
source install/setup.bash
colcon test --packages-select auv_control_lowlevel
colcon test-result --verbose
```

## Uji dengan world Anggota 1

Jalankan di dua terminal yang sudah men-source install/setup.bash. Awali
robot di bawah permukaan agar sensor tekanan berada dalam daerah pengukuran.

```bash
ros2 launch auv_description spawn_robot.launch.py start_gazebo:=true headless:=true spawn_x:=-3.0 spawn_z:=-1.0 \
  bridge_config:="$(ros2 pkg prefix auv_gazebo)/share/auv_gazebo/config/ros_gz_bridge.yaml"
```

```bash
ros2 launch auv_control_lowlevel lowlevel.launch.py \
  contract_path:="$AUV_REPO/contracts/hydrodynamics_params.yaml"
```

Gunakan use_sim_time:=false untuk sumber sensor yang memakai waktu sistem.
Untuk PoseWithCovarianceStamped pada /depth, gunakan depth_type:=pose.
Pose harus menyatakan Z base_link dalam frame odom dengan Z positif ke atas.
Untuk FluidPressure, adapter memakai z = -(p - 101325)/(rho*g) - offset.
Offset +0.067992 m mengikuti implementasi tetap plugin A1. Sampel di sekitar
tekanan atmosfer dilewati karena sensor jenuh di permukaan. DVL dengan stamp
nol diberi waktu ROS lokal saat diterima. DVL A1 mengukur kecepatan pusat massa.

```bash
ros2 topic hz /odom/filtered
ros2 topic echo /odom/filtered --once
ros2 run tf2_ros tf2_echo odom base_link
ros2 topic pub -r 20 /cmd_wrench geometry_msgs/msg/WrenchStamped \
  '{header: {frame_id: base_link}, wrench: {force: {z: 10.0}}}'
```

Sebelum dan sesudah mengirim wrench, cek /thrusters/pwm, /thrusters/cmd_1
sampai /thrusters/cmd_8, serta /dvl/vel. Untuk heave +10 N dengan robot datar,
ekspektasinya sekitar +2.5 N di T5 sampai T8 dan nol di T1 sampai T4. Hentikan
publisher dan cek seluruh kanal kembali nol setelah timeout. Untuk uji
sumbu tunggal, jalankan dengan stabilize_roll_pitch:=false dan ulangi input
bertanda positif serta negatif untuk surge, sway, heave, roll, pitch, dan yaw.
Pisahkan uji keseimbangan roll/pitch dengan stabilize_roll_pitch:=true.
Bandingkan TF, tanda kecepatan, dan drift keadaan diam terhadap ground truth
A1 pada interval waktu simulasi yang sama.

## T4.2 | Kalibrasi Sim-to-Sim

1. Rekam /clock, /cmd_wrench, /thrusters/pwm, /dvl/vel, dan /odom/filtered.
   Gunakan waktu simulasi saat membandingkan sampel.
2. Di air tenang, berikan step wrench bertanda positif dan negatif pada
   surge, sway, heave, dan yaw dari kondisi awal yang sama. Mulai pada 25%
   batas wrench kontrak, lalu ulangi pada 50% dan 100% jika skenario memungkinkan.
3. Hitung wrench yang dikirim ke aktuator sebagai B @ thrust dari kanal log.
   Bandingkan dengan input /cmd_wrench. Untuk profil RL, ikuti urutan aksi
   [surge, sway, heave, yaw] dan skala wrench_limits kontrak.
4. Jalankan profil yang sama di env Fossen ketika sudah tersedia. Bandingkan
   percepatan awal, kecepatan tunak, settling time, tanda respons, dan fraksi
   sampel tersaturasi. Ulangi pada world A2 dengan arus untuk validasi.
   Model Gazebo A1 saat ini menonaktifkan added mass hidrodinamika; catat ini
   saat mendiagnosis selisih percepatan.
5. Tuning gain roll/pitch dari kurva sudut dan laju sudut. Koordinasikan
   perubahan skala bersama A5/A6/A7 bila hasil pengukuran menunjukkan
   selisih. Gain awal pada config belum dikalibrasi.

World final A2 harus memasok /clock dan bridge sesuai kontrak. Pekerjaan A3
tetap diluncurkan sebagai paket tersendiri dari world uji A1 atau world A2.
