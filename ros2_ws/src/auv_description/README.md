# `auv_description` — PIC: Anggota 1

## Tugas Utama (T2.1)
1. Setup & modifikasi URDF/SDF **BlueROV2 Heavy** (`urdf/`) beserta 8 *thruster* dan seluruh sensor:
   * IMU (`200 Hz`)
   * DVL (`10 Hz`)
   * Stereo RGB-D / RGB Camera (`30 fps`, atau `640x480 @ 15 fps` jika berat)
   * Multibeam Sonar (`gpu_lidar` `15 Hz`)
   * Depth sensor (`20 Hz`)
2. Konfigurasi plugin Gazebo Harmonic:
   * `buoyancy` ($\rho = 1025\text{ kg/m}^3$, *neutral buoyancy*)
   * `hydrodynamics` (added mass, linear & quadratic drag — sinkron dengan `contracts/hydrodynamics_params.yaml`)
   * `thruster` (8 channels)
   * Physics solver step `1 ms` (`1000 Hz`)

## Definition of Done
* BlueROV2 mencapai *neutral buoyancy* stabil di Gazebo Harmonic.
* 4 stream sensor aktif pada frekuensi target dan sesuai dengan `contracts/topics_contract.md`.

