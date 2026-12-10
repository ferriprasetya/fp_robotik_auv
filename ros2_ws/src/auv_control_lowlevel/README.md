# `auv_control_lowlevel` — PIC: Anggota 3

## Tugas Utama (T2.3)
1. **`ekf_fusion_node`** (atau konfigurasi `robot_localization` di `config/`): Fusi `/imu/data`, `/dvl/vel`, dan `/depth` $\rightarrow$ `/odom/filtered`.
2. **`thruster_allocator_node`**: Memetakan 6-DOF `/cmd_wrench` ke 8 channel `/thrusters/pwm` menggunakan *Thruster Allocation Matrix* (TAM) BlueROV2 Heavy + inner-loop stabilisasi Roll/Pitch.

## Definition of Done
* `/odom/filtered` terpublikasi stabil tanpa drift berlebih.
* Perintah `/cmd_wrench` menggerakkan 8 *thruster* BlueROV2 sesuai sumbu 6-DOF (sesuai `contracts/hydrodynamics_params.yaml`).

