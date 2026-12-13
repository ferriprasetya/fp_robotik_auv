# `auv_autonomy` — PIC: Anggota 7

## Tugas Utama (T2.6 & T4.1)
1. **`mission_planner_node`**: Mengatur *3D inspection waypoints* di sekeliling pilar dan FSM (`TRANSIT` $\rightarrow$ `INSPECT_SCAN` $\rightarrow$ `STATION_KEEP` 5 detik saat deteksi cacat).
2. **`sensor_processor_node`**: Menggabungkan 15 sektor sonar, 16 sektor LiDAR, posisi dan orientasi target relatif, serta kecepatan dari odometri menjadi `/rl/observation` berdimensi 40.
3. **`rl_policy_node`**: Menjalankan *inference* ONNX Runtime pada `models/inspect_policy.onnx` $\rightarrow$ `/cmd_wrench`.
4. **Full-stack Integration (`launch/`)**: Launch file utama yang menyatukan seluruh 4 lapisan ROS 2 + *plug-and-play switch* (`controller:=rl` vs `controller:=pid`).

## Menjalankan model di full simulation

Dari root repo, setelah build workspace dan menyiapkan Python yang bisa mengimpor ROS 2 serta `onnxruntime`, jalankan:

```bash
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
ros2 launch auv_gazebo full_simulation.launch.py controller:=rl \
  rl_model:=inspect_policy.onnx rl_python:="$PWD/rl_training/.venv/bin/python"
```

Jika Python bawaan ROS 2 memiliki `onnxruntime`, argumen `rl_python` opsional. Untuk mencoba model lain, isi `rl_model` dengan nama model yang terpasang atau path file ONNX. Model menerima 40 elemen observasi dan menghasilkan 4 aksi yang diteruskan ke thruster allocator melalui `/cmd_wrench`. Launcher memakai target pose tetap secara default. Gunakan `controller:=pid` untuk pembanding PID+APF.

Dengan `headless:=false camera_preview:=true` (default), kamera 3D otomatis mengikuti AUV setelah model muncul. Tombol di kiri atas mengembalikan kamera ke tampilan awal. Untuk mengecek perpindahan dengan angka, pantau `ros2 topic echo /odom/filtered --field pose.pose.position`. Ubah `target_x`, `target_y`, dan `target_z` untuk mencoba target tetap lain dalam frame `odom`.

## Definition of Done
* Alur FSM dan *dummy ONNX inference* terverifikasi (T2.6).
* Seluruh 4 lapisan berjalan *end-to-end* di Gazebo (T4.1).

