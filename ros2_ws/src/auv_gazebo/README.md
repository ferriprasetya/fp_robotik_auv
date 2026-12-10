# `auv_gazebo` — PIC: Anggota 2

## Tugas Utama (T2.2)
1. Membangun 3D *submerged pier* / *offshore foundation world* di `worlds/` dan aset mesh/tekstur di `models/` (*concrete cracks*, *steel corrosion*, *marine biofouling*, pencahayaan *turbid water*).
2. Konfigurasi gangguan arus lateral (*lateral cross-current*) hingga $0.5\text{ m/s}$ (konstan untuk E2 dan dinamis $0.2\text{--}0.6\text{ m/s}$ untuk E3).
3. Konfigurasi `config/ros_gz_bridge.yaml` untuk menjembatani seluruh topik sensor & aktuator sesuai `contracts/topics_contract.md`.
4. Membuat *simulation launch file* (`launch/`) untuk menjalankan Gazebo + spawn BlueROV2 (`auv_description`) + `ros_gz_bridge`.

## Definition of Done
* World pilar bawah laut dengan cacat visual/3D berjalan stabil, arus lateral $0.5\text{ m/s}$ aktif, dan `ros_gz_bridge` berjalan tanpa error.

