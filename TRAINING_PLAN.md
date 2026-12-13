# Rencana Training Ulang Deep RL Paralel (6–8 Orang)

Dokumen ini menjadi kerangka pembagian **training ulang (`inspect_policy`)** secara paralel untuk **6–8 orang** setelah pembaruan lingkungan simulasi:
1. **Struktur Oil Rig Baru** ([oil_rig.sdf](./ros2_ws/src/auv_gazebo/worlds/oil_rig.sdf) + [rig.obj](./ros2_ws/src/auv_gazebo/models/oil_rig/rig.obj)) — struktur *jacket* 3D kompleks yang menuntut AUV bermanuver di **sela-sela pipa**.
2. **Sensor Baru: LiDAR 3D 360° (`lidar_360_sensor`)** ([bluerov2_heavy.sdf](./ros2_ws/src/auv_description/urdf/bluerov2_heavy.sdf), [ros_gz_bridge.yaml](./ros2_ws/src/auv_gazebo/config/ros_gz_bridge.yaml)) — menyediakan scan 360° horizontal × 16 channel vertikal (`±20°`, range `0.15–12.0 m`) pada topik `/lidar/points` (`PointCloud2`) dan `/scan` (`LaserScan`), melengkapi sonar depan (`5×3`, `6.0 m`) untuk deteksi cacat 3D & penghindaran rintangan 360° (pipa *bracing* & ikan).
3. **Kondisi Bawah Laut & Gelombang Laut Baru** *(masih dalam pengerjaan — detail final `TBD`)*.
4. **Obstacle Dinamis Baru: Ikan yang Berenang** *(masih dalam pengerjaan — detail final `TBD`)*.

> **Catatan Status (WIP):** Untuk bagian **bawah laut/gelombang** dan **ikan** yang masih dikerjakan, dokumen ini **tidak mengunci** parameter fisika, bobot reward baru, maupun flag CLI yang belum ada. Bagian yang bergantung pada hasil akhir keduanya ditandai **`TBD`** dan diisi di **Fase 0**. Sebaliknya, analisis geometri **oil rig** di bawah ini mengacu langsung pada mesh aktual `ros2_ws/src/auv_gazebo/models/oil_rig/rig.obj` yang sudah ada di repository.

---

## 1. Mengapa Training Ulang Wajib Dilakukan (Termasuk Analisis Bentuk Oil Rig)

Model lama ([inspect_policy.onnx](./ros2_ws/src/auv_autonomy/models/inspect_policy.onnx) dan [inspect_policy_nodr.onnx](./ros2_ws/src/auv_autonomy/models/inspect_policy_nodr.onnx)) dilatih pada [submerged_inspect_env.py](./rl_training/envs/submerged_inspect_env.py) dengan asumsi **1 pilar silinder vertikal tunggal** (`r = 0.55 m`, dasar laut `-7.85 m`) dan tanpa obstacle dinamis.

### Karakteristik Aktual Oil Rig (`rig.obj`) di Bawah Air (`z <= 0`)
Dari inspeksi geometri aktual [rig.obj](./ros2_ws/src/auv_gazebo/models/oil_rig/rig.obj):
* **Dimensi Jacket Bawah Air:** Bentang sekitar `36 m × 66 m` (`x ∈ [-18.2, 18.2] m`, `y ∈ [-33.2, 33.2] m`) dengan kedalaman hingga `z ≈ -40 m`.
* **8 Kaki Utama Miring (*Battered Legs*):** Bukan silinder tegak lurus, melainkan miring dari permukaan hingga dasar laut (diameter kaki sekitar `~1.2 m`).
* **Pipa *Horizontal Framing* & *Diagonal X-Bracing*:** Rangka pipa horizontal (di sekitar `z ≈ -12 m` dan `-38 m`) serta pipa *X-bracing* diagonal menyilang antar kaki di seluruh bentang kedalaman. Robot harus menghindari pipa yang datang dari arah **atas, bawah, dan diagonal**, bukan hanya di bidang X-Y.
* **Conductor / Riser Pipe Bay (Celah Pipa Sempit):** Di area `x ∈ [3, 9] m`, `y ∈ [12, 26] m` terdapat susunan rapat **3 × 6 (18 pipa vertikal)** dengan jarak antar pusat pipa sekitar `2.2–2.5 m` (celah bersih antar permukaan pipa hanya sekitar `~1.5–1.8 m`, sementara diameter efektif BlueROV2 Heavy sekitar `~0.6 m`).
* **15 Titik Cacat (`Crack_01` – `Crack_15`):** Tersebar di 4 kaki utama bagian dalam (`x ≈ ±15..17.5 m`, `y ≈ ±9 m`) lintas kedalaman `z ≈ -4 m` hingga `-35 m`.

### Konsekuensi Langsung terhadap Training RL
1. **Navigasi Celah Sempit 3D (*Tight Pipe-Gap Traversal*):** Policy harus belajar masuk/keluar sela-sela pipa (*conductor bay*, *X-bracing*, dan *horizontal beams*) tanpa tersangkut atau menabrak struktur di sisi/atas/bawah.
2. **Konflik Aturan *Stand-Off* di Sela Pipa:** Pada env lama, reward selalu memaksa jarak `1.5 m` dari satu pilar tunggal. Di dalam celah pipa berjarak `~1.5–1.8 m`, menjaga jarak `1.5 m` dari satu pipa justru bisa mendorong robot menabrak pipa di seberangnya. Perlu evaluasi cara menghitung `distance_to_shaft` / `w3_standoff` dan `w5_proximity` di Fase 0.
3. **Pemanfaatan Sensor LiDAR 360° (Mengatasi Blind-Spot Sonar Depan):** Robot kini sudah dilengkapi **LiDAR 3D 360°** (`/lidar/points`: `360 × 16` ray, range `0.15–12.0 m`, dan `/scan`: 360° 2D `LaserScan`) selain sonar depan (`±60°` azimuth, `±15°` elevation, 15 sektor). Di Gazebo, `defect_detector_node` dan `baseline_pid_node` sudah memakai `/lidar/points` untuk inspeksi anomali permukaan (*crack*/*corrosion*) dan APF 360° menghindari ikan/pipa. Namun **`SubmergedInspectEnv` (env RL offline) dan `sensor_processor_node` (`auv_autonomy`) belum memakai LiDAR 360°** — keduanya masih membaca 15 sektor sonar depan ($O_t[9..23]$). Hal ini harus diselaraskan di Fase 0 agar policy RL juga mendapat persepsi 360° saat melintasi sela-sela pipa *bracing* dan menghindari ikan dari samping/belakang.
4. **Kombinasi dengan Gelombang Baru & Ikan (`TBD`):** Robot harus tetap stabil di celah pipa meskipun terkena gangguan gelombang/arus baru dan mampu menghindar bila ikan melintas di jalur atau di dekat celah pipa.

---

## 2. Fase 0 — Prasyarat & Sinkronisasi Sebelum Training Paralel (Gate Wajib)

Training paralel oleh 6–8 orang **baru boleh dimulai** setelah lingkungan simulasi dan environment RL offline disinkronkan pada satu versi yang sama.

### Checklist Gate Fase 0
1. **Finalisasi Lingkungan Simulasi (Gazebo):**
   * Pengerjaan kondisi bawah laut/gelombang dan obstacle ikan selesai dan di-merge.
2. **Pembaruan Geometri Oil Rig di [submerged_inspect_env.py](./rl_training/envs/submerged_inspect_env.py):**
   * *PIC sesuai README:* Anggota 5 (`rl_training/envs/`) & Anggota 6 (`rl_training/training/`), berkoordinasi dengan tim simulasi.
   * Mengganti/memperluas model 1 silinder tunggal agar mencakup **struktur multi-pipa 3D** yang merepresentasikan `rig.obj`:
     * Kaki miring (*battered leg*) + *horizontal/diagonal bracing*.
     * Skenario **sela-sela pipa sempit** (seperti *conductor pipe bay* 3×6 atau koridor antar-pipa).
     * Rentang kedalaman kerja sesuai oil rig (tidak terbatas di `-7.85 m`).
   * *Keputusan desain di Fase 0:* Menentukan apakah *raycasting* offline memakai aproksimasi segmen silinder/kapsul 3D dari `rig.obj`, *signed distance field* (SDF/voxel), atau *mesh raycast* (harus tetap cukup cepat untuk training RL).
3. **Integrasi Gelombang/Bawah Laut & Proksi Ikan (`TBD`):**
   * Menyelaraskan gangguan gelombang/arus dan proksi obstacle ikan di `SubmergedInspectEnv` mengikuti hasil final tim simulasi.
4. **Integrasi LiDAR 360° & Review Kontrak Observasi, Waypoint, Reward:**
   * Menambahkan simulasi **raycast LiDAR 360°** (kompresi sektor 360° yang setara dengan `/lidar/points` / `/scan` di `bluerov2_heavy.sdf`) ke dalam `SubmergedInspectEnv` dan menyinkronkannya dengan `sensor_processor_node` (`auv_autonomy`).
   * Memutuskan di [contracts/topics_contract.md](./contracts/topics_contract.md) apakah kontrak observasi $O_t \in \mathbb{R}^{24}$ (yang saat ini hanya memakai 15 sektor sonar depan pada indeks `9..23`) **diperluas** dengan sektor LiDAR 360° (misalnya 8–16 sektor horizontal + elevasi atas/bawah) atau **tetap** $O_t \in \mathbb{R}^{24}$ dengan `/lidar/points` sebagai *safety shield* APF 360° di layer kontrol.
   * Menyesuaikan fungsi reward *stand-off* (`w3_standoff`) dan *proximity* (`w5_proximity`) agar tidak saling bertentangan saat robot berada di sela-sela pipa.
5. **Verifikasi & Freeze Versi:**
   * `SubmergedInspectEnv` lulus `check_env()` Stable-Baselines3 dan berjalan stabil di [train.py](./rl_training/training/train.py).
   * Menentukan config YAML untuk tiap slot training, lalu freeze commit/tag dasar sebelum seluruh tim `git pull`.

---

## 3. Fase 1 — Pembagian Training Paralel (6–8 Orang)

Setiap orang menjalankan **1 slot eksperimen independen** di mesin masing-masing. Pembagian ini mencakup validitas multi-seed, perbandingan SAC vs PPO, **manuver sela-sela pipa oil rig**, ketahanan gangguan, serta *ablation study*.

### 3.1 Pembagian untuk 8 Orang

| Slot | PIC | Peran Eksperimen | Algoritma | Seed | DR (`--dr` / `--no-dr`) | Fokus Skenario / Variasi Config | Rekomendasi Mesin |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **Worker 1** | `TBD` | Main Policy — Seed 1 | **SAC** | `42` | `--dr` | Config utama Env oil rig (kaki + bracing + celah pipa + gelombang + ikan `TBD`) | GPU / CPU multi-core |
| **Worker 2** | `TBD` | Main Policy — Seed 2 | **SAC** | `101` | `--dr` | Replikasi seed ke-2 (untuk grafik *mean ± std*) | GPU / CPU multi-core |
| **Worker 3** | `TBD` | Main Policy — Seed 3 | **SAC** | `202` | `--dr` | Replikasi seed ke-3 (untuk grafik *mean ± std*) | CPU / iGPU |
| **Worker 4** | `TBD` | Pembanding Algoritma — PPO | **PPO** | `42`, `101` | `--dr` | Pembanding on-policy pada config utama yang sama | CPU-only (cocok untuk PPO) |
| **Worker 5** | `TBD` | Spesialis Celah Pipa (*Tight Pipe-Gap / Bracing*) | **SAC** | `42` | `--dr` | Proporsi episode lebih tinggi di sela-sela pipa rapat (*conductor bay* & *X-bracing*) + tuning penalti proximity/collision (`TBD`) | GPU / CPU |
| **Worker 6** | `TBD` | Robustness Gelombang & Obstacle Ikan | **SAC** | `42` | `--dr` | Variasi rentang DR gelombang/arus & kepadatan ikan lebih menantang (`TBD`) | GPU / CPU |
| **Worker 7** | `TBD` | Ablation — Without DR (E4) | **SAC** | `42` | `--no-dr` | Menghasilkan pembanding *without DR* untuk skenario E4 | CPU / GPU |
| **Worker 8** | `TBD` | Ablation — Obstacle Dinamis / Cadangan Tuning | **SAC** | `42` | `--dr` | Pembanding tanpa obstacle ikan *(jika opsi tersedia di Fase 0)* atau variasi reward/curriculum ke-2 (`TBD`) | CPU / GPU |

### 3.2 Penyesuaian Jika Hanya 6 Orang yang Training

Jika 2 orang sedang fokus di integrasi ROS 2 / Gazebo / evaluasi, gunakan **6 Worker prioritas** berikut:

| Slot | PIC | Cakupan Eksperimen |
| :--- | :---: | :--- |
| **Orang 1** | `TBD` | Worker 1 — Main **SAC** (Seed `42`) |
| **Orang 2** | `TBD` | Worker 2 — Main **SAC** (Seed `101`) |
| **Orang 3** | `TBD` | Worker 5 — Spesialis Celah Pipa (*Tight Pipe-Gap / Bracing*) |
| **Orang 4** | `TBD` | Worker 4 — Pembanding **PPO** (Seed `42` & `101`) |
| **Orang 5** | `TBD` | Worker 6 — Robustness Gelombang & Obstacle Ikan (atau Worker 3 Seed `202` jika kurva Main sudah cukup kuat) |
| **Orang 6** | `TBD` | Worker 7 — Ablation `--no-dr` (E4), dilanjutkan Worker 8 jika masih ada waktu |

---

## 4. Cara Menjalankan Training (Mengacu pada `train.py` Saat Ini)

### 4.1 Setup Lingkungan Python
```bash
git pull origin main
cd rl_training
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4.2 Perintah Dasar ([train.py](./rl_training/training/train.py))
Flag yang saat ini tersedia di `rl_training/training/train.py` adalah `--config`, `--algo`, `--seed`, `--total-timesteps`, `--n-envs`, `--device`, `--dr` / `--no-dr`, dan `--wandb`.

```bash
# Contoh menjalankan SAC dengan DR (ganti <config_slot>.yaml dan <seed> sesuai slot)
python training/train.py \
  --config training/configs/<config_slot>.yaml \
  --algo sac \
  --seed <seed> \
  --dr \
  --n-envs 4

# Contoh menjalankan PPO di CPU
python training/train.py \
  --config training/configs/<config_slot>.yaml \
  --algo ppo \
  --seed <seed> \
  --dr \
  --n-envs 4 \
  --device cpu

# Contoh Ablation Without DR (E4)
python training/train.py \
  --config training/configs/<config_slot>.yaml \
  --algo sac \
  --seed 42 \
  --no-dr \
  --n-envs 4
```
*(Nama file `<config_slot>.yaml`, jumlah `--total-timesteps`, `--n-envs`, dan opsi tambahan env akan ditetapkan bersama pada Fase 0.)*

### 4.3 Monitoring Progres
```bash
tensorboard --logdir rl_training/logs/tensorboard
```
Pantau `ep_rew_mean`, `ep_len_mean`, dan hasil evaluasi berkala (`eval_logs`). Jika pada skenario sela-sela pipa robot terlalu sering *early-terminate* karena tabrakan, segera lapor ke PIC RL untuk penyesuaian *curriculum* atau *reward shaping*.

---

## 5. Fase 2 — Seleksi Model, Export ONNX & Validasi Gazebo

1. **Pengumpulan & Evaluasi Silang Offline:**
   * Kumpulkan `best_model.zip` dan `run_config.yaml` dari semua worker, lalu bandingkan pada skenario evaluasi seragam yang mencakup:
     * Inspeksi kaki miring (*battered leg* & area *cracks*).
     * Traversing **sela-sela pipa** (*bracing* & *conductor pipe bay*).
     * Gangguan gelombang/arus baru & obstacle ikan (`TBD`).
   * **Target dasar (mengacu pada [README.md](./README.md)):** *mission success rate* $\ge 90\%$ dan *station-keeping error* $< 0.15\text{ m}$ di Fossen env.
   * **Target tambahan (celah pipa oil rig, gelombang baru, & avoidance ikan):** `TBD` *(ditentukan di Fase 0)*.
2. **Export ke ONNX ([export_onnx.py](./rl_training/training/export_onnx.py)):**
   ```bash
   python training/export_onnx.py \
     --model checkpoints/<run_terbaik>/best_model.zip \
     --algo <sac|ppo> \
     --output ../ros2_ws/src/auv_autonomy/models/inspect_policy.onnx
   ```
   Pastikan verifikasi ONNX mencetak `[Verify] OK`. Export juga model pembanding (`inspect_policy_nodr.onnx` untuk E4 dan pembanding PPO bila diperlukan).
3. **Validasi Sim-to-Sim di Gazebo (`oil_rig.sdf`):**
   * Uji model `.onnx` terbaik di Gazebo (menggunakan laptop RTX) pada jalur inspeksi kaki luar, **jalur masuk sela-sela pipa / bracing oil rig**, skenario arus/gelombang, ikan final, serta verifikasi konsistensi antara observasi RL dan input **LiDAR 360° (`/lidar/points`, `/scan`)**.
   * Jika ditemukan *Sim-to-Sim gap* (misal tersangkut di *diagonal bracing* atau osilasi akibat gelombang), lakukan penyesuaian env/reward di Fase 0 dan 1 siklus training ulang terfokus.

---

## 6. Aturan Git & Anti-Konflik

* **Jangan commit file checkpoint besar (`.zip`) maupun folder log TensorBoard ke Git.** Simpan di penyimpanan bersama tim (Google Drive / W&B) dengan penamaan folder yang memuat `<algo>_<slot>_dr<0|1>_s<seed>`.
* **File yang masuk ke Git:** kode environment/training, file config YAML final, model `.onnx` terpilih di `ros2_ws/src/auv_autonomy/models/`, dan ringkasan metrik/grafik evaluasi di `evaluation/results/`.
* Jangan mengubah [contracts/](./contracts/) di tengah sesi training paralel tanpa kesepakatan seluruh tim.

---

## 7. Pelacakan Progres Paralel (Diisi Saat Eksekusi)

| Slot | PIC | Config / Variasi | Algo | Seed | Status | Best Eval Reward | Catatan / Link Checkpoint |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Worker 1 | `TBD` | Main (`TBD`) | SAC | `42` | `PENDING` | - | - |
| Worker 2 | `TBD` | Main (`TBD`) | SAC | `101` | `PENDING` | - | - |
| Worker 3 | `TBD` | Main (`TBD`) | SAC | `202` | `PENDING` | - | - |
| Worker 4 | `TBD` | Main (`TBD`) | PPO | `42`, `101` | `PENDING` | - | - |
| Worker 5 | `TBD` | Tight Pipe-Gap / Bracing (`TBD`) | SAC | `42` | `PENDING` | - | - |
| Worker 6 | `TBD` | Waves & Fish Robustness (`TBD`) | SAC | `42` | `PENDING` | - | - |
| Worker 7 | `TBD` | Ablation `--no-dr` | SAC | `42` | `PENDING` | - | - |
| Worker 8 | `TBD` | Ablation / Cadangan (`TBD`) | SAC | `42` | `PENDING` | - | - |
