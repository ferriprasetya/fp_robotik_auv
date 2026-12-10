# `auv_autonomy` — PIC: Anggota 7

## Tugas Utama (T2.6 & T4.1)
1. **`mission_planner_node`**: Mengatur *3D inspection waypoints* di sekeliling pilar dan FSM (`TRANSIT` $\rightarrow$ `INSPECT_SCAN` $\rightarrow$ `STATION_KEEP` 5 detik saat deteksi cacat).
2. **`sensor_processor_node`**: Kompresi `/sonar` menjadi 15 sektor ($3 \times 5$) + *relative target pose* via `tf2_ros` $\rightarrow$ `/rl/observation` (24-dim, sesuai `contracts/topics_contract.md`).
3. **`rl_policy_node`**: Menjalankan *inference* ONNX Runtime pada `models/inspect_policy.onnx` $\rightarrow$ `/cmd_wrench`.
4. **Full-stack Integration (`launch/`)**: Launch file utama yang menyatukan seluruh 4 lapisan ROS 2 + *plug-and-play switch* (`controller:=rl` vs `controller:=pid`).

## Definition of Done
* Alur FSM dan *dummy ONNX inference* terverifikasi (T2.6).
* Seluruh 4 lapisan berjalan *end-to-end* di Gazebo (T4.1).

