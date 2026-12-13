# Dynamic Marine Life Obstacles (`auv_gazebo`)

Implementasi fitur **Randomized Dynamic Marine Life Obstacles** pada branch `feat/dynamic-marine-life` (berbasis `origin/main` `40d6405`) untuk meningkatkan realisme simulasi bawah laut dan menguji *obstacle avoidance* robot pada lingkungan dinamis.

---

## 1. Repository Audit & Kesesuaian Implementasi Aktual

* **Target Proyek vs Lingkungan Uji Lokal:** Repositori menargetkan ROS 2 Humble + Gazebo Harmonic (`gz-sim8`). Lingkungan WSL2 lokal menggunakan ROS 2 Lyrical + Gazebo Sim 10.5.0 (`gz-sim10`, `ros-gz 3.0.10`), yang tetap kompatibel penuh untuk SDF 1.9, `ros_gz_bridge`, dan service `ros_gz_interfaces` (`/world/<world>/create`, `/set_pose`, `/remove`).
* **World & Sensor Aktual:**
  * World: `submerged_pier_inspection` (`submerged_pier.sdf` dan `java_sea_offshore.sdf`), zona `30 x 30 m`, permukaan air `z = 0.0`, dasar laut `z = -7.85 m`, pilar `submerged_pier` di `(3.0, 0.0)` (`r = 0.55 m`), dan `steel_pile` di `(5.2, 2.5)` (`r = 0.35 m`).
  * Sensor BlueROV2 Heavy (`bluerov2_heavy.sdf`): kamera RGB depan (`/cam/rgb`, `640x480`) dan aproksimasi sonar `gpu_lidar` 5×3 (`/sonar`, `PointCloud2`, `range 0.1–6.0 m`, Ogre2).
* **Obstacle Avoidance Aktual:**
  * `baseline_pid_node` (`auv_perception_baseline`) sudah memiliki 6-DOF PID + Artificial Potential Field (`compute_apf_repulsion`) berbasis `/sonar` (`safe_distance = 1.2 m`).
  * `auv_autonomy` (`mission_planner_node`, `sensor_processor_node`, `rl_policy_node`) masih berupa *stub* pada `origin/main`. Dimensi dan kontrak *observation space* RL ($O_t \in \mathbb{R}^{24}$) tidak diubah sama sekali.

---

## 2. Asset Processing & Lisensi

* **Sumber:** Animated Fish Pack by @Quaternius — https://quaternius.com/packs/animatedfish.html
* **Lisensi:** **CC0 1.0 Universal (Public Domain Dedication)** — detail tersimpan di `ros2_ws/src/auv_gazebo/models/marine_life/ATTRIBUTION.md`.
* **Inventarisasi & Konversi (Blender 5.2 LTS):**
  * Semua 7 model asli (`.blend`) diinspeksi: low-poly (`228–368` polygon), arah kepala `-Y`, memiliki armature & action `Swim`.
  * **5 spesies dipilih dan dikonversi ke `.glb` runtime** (`export_yup=False`, geometri tervalidasi, material PBR tertanam, terpusat di origin, kepala menghadap `+X`, punggung `+Z`):

| Runtime Mesh | Sumber | Polygon | Ukuran Dasar `(X, Y, Z)` m | Kategori & Rentang Acak | Kecepatan | Max Aktif |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| `shark.glb` | `Shark.blend` | 328 | `2.50 x 0.93 x 0.82` | Shark (`2.0–3.0 m`) | `0.5–1.0 m/s` | 1 |
| `manta_ray.glb` | `Manta ray.blend` | 368 | `1.74 x 1.25 x 0.17` | Manta ray (`1.0–1.5 m` wingspan) | `0.3–0.6 m/s` | 1 |
| `medium_fish_1.glb` | `Fish1.blend` | 295 | `0.80 x 0.12 x 0.26` | Medium fish (`0.6–1.0 m`) | `0.3–0.7 m/s` | 3 *(gabungan)* |
| `medium_fish_2.glb` | `Fish2.blend` | 270 | `0.75 x 0.10 x 0.46` | Medium fish (`0.6–1.0 m`) | `0.3–0.7 m/s` | 3 *(gabungan)* |
| `small_fish.glb` | `Fish3.blend` | 356 | `0.30 x 0.04 x 0.16` | Small fish (`0.2–0.4 m`) | `0.2–0.5 m/s` | 8 |

* `Whale.blend` dan `Dolphin.blend` sengaja tidak digunakan karena ukuran fisiknya tidak proporsional untuk kedalaman situs inspeksi `7.85 m`.

---

## 3. Arsitektur & Perilaku

1. **`ros2_ws/src/auv_gazebo/scripts/marine_life_engine.py`** (Pure Python/NumPy):
   * *Seeded RNG* (`numpy.random.default_rng`) untuk reproduksibilitas penuh.
   * **Collision-safe Spawn:** Spawn di tepi zona (`radius 8.5–11.5 m`), di luar `min_spawn_distance_from_robot` (`7.0 m` > jangkauan sonar `6.0 m`), di luar pilar/pile, dan dalam rentang kedalaman `[-7.10, -0.90] m`.
   * **Smooth 3D Swimming:** Spline Catmull-Rom 3D dengan penolakan lintasan yang memotong pilar dan orientasi kontinu (`yaw`/`pitch` mengikuti tangen lintasan + undulasi renang prosedural halus).
   * **Natural Despawn & Object Pooling:** Entitas hanya di-despawn setelah menyelesaikan lintasan dan berada di luar jarak aman sensor, lalu diparkir di `z = -50.0 m` (object pooling) agar tidak terjadi penumpukan entity atau *memory leak*.
   * **Collision Geometry:** Setiap entity dibuat dengan SDF 1.9 (`<static>true</static>`) berisi visual `.glb` berskala acak + `<collision><geometry><box>` ketat (`85%` bounding box) untuk kontak FCL yang stabil tanpa instabilitas gravitasi/buoyancy.
2. **`ros2_ws/src/auv_gazebo/scripts/marine_life_manager_node.py`** (ROS 2 Node):
   * Berjalan menggunakan *simulation time* (`/clock`), memanggil `/world/submerged_pier_inspection/{create,set_pose,remove}` pada `15 Hz`.
   * Subscribes `/odom/filtered` **hanya** untuk validasi jarak aman spawn/despawn. Posisi ground truth hanya dipublikasikan ke `/marine_life/status` dan `/marine_life/markers` (RViz2/evaluasi), **tidak pernah** dikirim ke kontroler RL atau PID.

---

## 4. Konfigurasi, Presets & Cara Menjalankan

Konfigurasi dan 4 preset tersimpan di `ros2_ws/src/auv_gazebo/config/marine_life.yaml`:
* `decorative` (max 5 aktif, interval 12–28 s, encounter 0.05)
* `standard` (max 13 aktif, interval 5–20 s, encounter 0.30)
* `stress_test` (max 13 aktif, interval 2–6 s, encounter 0.75)
* `controlled_encounter` (ikan melintas deterministik di depan jalur robot untuk pengujian obstacle avoidance)

### Build & Launch (ROS 2 Humble / Gazebo Harmonic)
```bash
cd ros2_ws
colcon build --symlink-install
source install/setup.bash

# Default (fitur nonaktif — identik dengan perilaku sebelumnya)
ros2 launch auv_gazebo simulation.launch.py scenario:=E1 marine_life:=false

# Aktifkan marine life (preset standard / decorative / stress_test / controlled_encounter)
ros2 launch auv_gazebo simulation.launch.py scenario:=E1 headless:=false \
  marine_life:=true marine_life_preset:=standard marine_life_seed:=42

# Demo visual Laut Jawa dengan marine life
ros2 launch auv_gazebo java_sea_visual_demo.launch.py marine_life:=true marine_life_preset:=standard
```

---

## 5. Hasil Pengujian Aktual

1. **Unit & Regression Tests (`pytest -v test/` di `auv_gazebo`):**
   * **28 passed, 48 subtests passed (0 failed)** — mencakup `test_marine_life.py`, `test_environment_contract.py`, dan `test_dave_offshore_current.py`.
2. **Test A–D (Live Gazebo Sim 10.5.0 + `ros_gz_bridge`):**
   * **Test A (Asset Validation):** Semua 5 spesies (`shark`, `manta_ray`, `medium_fish_1`, `medium_fish_2`, `small_fish`) berhasil di-spawn (`success=true`) tanpa error mesh/material.
   * **Test B (Lifecycle):** `set_pose` dan `remove` berhasil (`true`); uji 300 detik simulasi pada unit test mengonfirmasi batas entity, despawn natural, dan object pooling.
   * **Test C (Sensor Validation):** Kamera menerima frame RGB (`240x320`) dan `gpu_lidar` (`/sonar`) mendeteksi `shark.glb` pada jarak **`0.581 m`** (dibanding `Infinity` pada air terbuka tanpa ikan).
   * **Test D (Obstacle Avoidance APF):** Point cloud `/sonar` dari `shark.glb` yang dimasukkan ke `compute_apf_repulsion` (`baseline_pid_node.py`) menghasilkan gaya repulsif **`[-28.639, 0.0, 6.113] N`** menjauhi rintangan.
3. **Test E (Performance / RTF Benchmark di Gazebo Sim 10.5.0):**
   * `marine_life:=false`: **RTF = `1.000`** (`4.977 s` sim / `4.978 s` wall).
   * `marine_life:=true` (`standard`, 4 ikan aktif berenang pada `t = 6 s`): **RTF = `0.999`** (`5.956 s` sim / `5.960 s` wall).

---

## 6. Known Limitations & Rekomendasi Lanjutan

* **Animasi Skeletal:** Model `.glb` diekspor sebagai mesh statis dengan undulasi renang prosedural (`yaw`/`roll`) agar stabil dan ringan di Gazebo Ogre2; animasi skeletal ekor/sirip dapat ditambahkan kemudian melalui `<actor>` atau *skinning* bila diperlukan.
* **Integrasi Closed-Loop Penuh:** Pengujian misi inspeksi penuh dengan `bluerov2_heavy` + `auv_autonomy` (RL) belum dapat dijalankan di mesin WSL ini karena `auv_description` menargetkan CMake `gz-sim8` (Harmonic) dan node `auv_autonomy` (Anggota 7) masih *stub* di `main`.
* **Sim-to-Sim RL:** Jika nanti RL policy ingin dilatih langsung terhadap *dynamic obstacles*, `MarineLifeEngine` dapat dihubungkan ke *raycasting* `SubmergedInspectEnv` secara opsional tanpa mengubah dimensi observasi 24-dim.
