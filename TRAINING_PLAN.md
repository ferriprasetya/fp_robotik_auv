# Rencana Training Ulang Deep RL Paralel (6–8 Orang) & Finalisasi Kontrol/Persepsi

> **Status Environment: LOCKED.** Seluruh lingkungan simulasi Gazebo (`oil_rig.sdf` + dasar laut & karang + gelombang & arus Laut Jawa + marine life 7 spesies + LiDAR 360° di `full_simulation.launch.py`) sudah final dan **dikunci**. Tidak ada perubahan world/fisika selama siklus training dan evaluasi agar seluruh hasil antar-anggota konsisten.

Dokumen ini menjadi panduan eksekusi paralel (**6–8 orang**) untuk menuntaskan seluruh target **Final Project ([README.md](./README.md))** pada environment final:
1. **Training Ulang Deep RL (`inspect_policy`)** secara paralel untuk navigasi 6-DOF, *tight pipe-gap traversal*, *station-keeping* 5 detik, dan *marine life avoidance*.
2. **Perbaikan & Re-tuning Baseline 6-DOF PID + APF** agar perbandingan RL vs PID valid (*fair baseline*).
3. **Validasi / Fine-tuning Detektor Cacat (`defect_cnn.onnx`)** pada visual & pencahayaan `oil_rig.sdf` (+ *false-positive check* terhadap ikan/karang).
4. **Integrasi End-to-End (`auv_autonomy`) & Evaluasi Kuantitatif 6 Metrik (`evaluation/`)** sesuai spesifikasi [README.md](./README.md).

### Ringkasan Environment Terkunci (`full_simulation.launch.py`)
1. **Struktur Oil Rig & Bawah Laut** ([oil_rig.sdf](./ros2_ws/src/auv_gazebo/worlds/oil_rig.sdf), [rig.obj](./ros2_ws/src/auv_gazebo/models/oil_rig/rig.obj), `seabed_ground.glb`, `soft_coral_set`) — struktur *jacket* 3D sedalam `-40.15 m` dengan sela-sela pipa, dasar laut bertekstur, dan 200 karang visual.
2. **Sensor LiDAR 3D 360° (`lidar_360_sensor`)** ([bluerov2_heavy.sdf](./ros2_ws/src/auv_description/urdf/bluerov2_heavy.sdf), [ros_gz_bridge.yaml](./ros2_ws/src/auv_gazebo/config/ros_gz_bridge.yaml)) — scan 360° × 16 channel vertikal (`±20°`, `0.15–12.0 m`) pada `/lidar/points` & `/scan`, melengkapi sonar depan (`5×3`, `6.0 m`).
3. **Fisika Gelombang & Arus Laut Jawa** ([dave_offshore_current.py](./ros2_ws/src/auv_gazebo/scripts/dave_offshore_current.py), [java_sea_env_profile.json](./contracts/java_sea_env_profile.json), [wave_surface_animator.py](./ros2_ws/src/auv_gazebo/scripts/wave_surface_animator.py)) — aktif default (`offshore_physics:=true`, `java_sea_preset:=java_sea_west_monsoon`): arus terstratifikasi + turbulensi Gauss-Markov 3D + gelombang orbital Trochoid 3-komponen + permukaan `water_surface.glb` & `water_flow_0..3`.
4. **Obstacle Dinamis: Marine Life** ([marine_life.yaml](./ros2_ws/src/auv_gazebo/config/marine_life.yaml), [marine_life_engine.py](./ros2_ws/src/auv_gazebo/scripts/marine_life_engine.py)) — 7 spesies dengan kolisi aktif (`small_fish` `0.25–0.45 m`, `medium_fish_1/2` `0.6–1.0 m`, `manta_ray` `1.2–1.8 m`, `dolphin` `1.8–2.6 m`, `shark` `2.2–3.4 m`, `whale` `5.5–8.5 m`; kecepatan `0.15–1.8 m/s`; maks 24 aktif di `standard`, 28 di `stress_test`).

---

## 1. Mengapa Training Ulang RL & Perbaikan PID Wajib Dilakukan

Model RL lama ([inspect_policy.onnx](./ros2_ws/src/auv_autonomy/models/inspect_policy.onnx), [inspect_policy_nodr.onnx](./ros2_ws/src/auv_autonomy/models/inspect_policy_nodr.onnx)) dan gain PID lama ([perception_baseline.yaml](./ros2_ws/src/auv_perception_baseline/config/perception_baseline.yaml)) dibuat pada skenario **1 pilar silinder tunggal** (`r = 0.55 m`, kedalaman `-7.85 m`) tanpa gelombang orbital 3D dan tanpa marine life.

### Karakteristik Aktual Lingkungan Simulasi Final
* **Geometri Oil Rig (`rig.obj`, `z <= 0`):**
  * Bentang *jacket* `36 m × 66 m` (`x ∈ [-18.2, 18.2] m`, `y ∈ [-33.2, 33.2] m`), dasar laut `z = -40.15 m` (karang `soft_coral` hanya visual, tidak menambah kolisi).
  * **8 kaki utama miring (*battered legs*)** diameter `~1.2 m`, plus **horizontal framing** (`z ≈ -12 m`, `-38 m`) dan **diagonal X-bracing** menyilang antar-kaki.
  * **Conductor / Riser Pipe Bay (`x ∈ [3, 9] m`, `y ∈ [12, 26] m`):** 3 × 6 (18 pipa vertikal) dengan jarak antar pusat `2.2–2.5 m` (celah bersih antar permukaan pipa hanya `~1.5–1.8 m`, sementara diameter efektif BlueROV2 Heavy `~0.6 m`).
  * **15 titik cacat (`Crack_01` – `Crack_15`):** tersebar di 4 kaki bagian dalam lintas kedalaman `z ≈ -4 m` hingga `-35 m`.
* **Gelombang & Arus Laut:**
  * Arus terstratifikasi + turbulensi Gauss-Markov 3D + gelombang orbital 3-komponen ($e^{k_i z}$ meluruh terhadap kedalaman: kuat di dekat permukaan `z ≈ -1..-10 m`, makin tenang di kedalaman `-25..-40 m`), densitas air Laut Jawa `1016.97–1021.89 kg/m³` (sedikit di bawah nominal buoyancy `1025 kg/m³`).
  * *Catatan sinkronisasi:* tabel kedalaman di `java_sea_env_profile.json` saat ini sampai `-9.573 m` (nilai di bawahnya di-*clamp* konstan) — perlu dijaga konsisten antara Gazebo dan env RL.
* **Marine Life (7 Spesies):**
  * Rentang ukuran sangat lebar (`0.25 m` ikan kecil hingga `8.5 m` paus) dan kecepatan hingga `1.8 m/s` (`dolphin`) yang melintas di koridor oil rig (`z ∈ [-18.0, -1.4] m`).

### Konsekuensi Teknis untuk Deep RL
1. **Navigasi Celah Sempit 3D (*Tight Pipe-Gap Traversal*):** Policy harus bisa melewati celah antar-pipa dan *X-bracing* tanpa menabrak struktur di sisi/atas/bawah.
2. **Konflik Aturan *Stand-Off* di Sela Pipa:** Memaksa jarak `1.5 m` dari satu pipa saat berada di celah selebar `~1.5–1.8 m` dapat mendorong robot menabrak pipa di seberangnya. Perlu penyesuaian `w3_standoff` dan `w5_proximity`.
3. **Integrasi LiDAR 360° ke RL:** Di Gazebo, `defect_detector_node` dan `baseline_pid_node` sudah memakai `/lidar/points`, namun **`SubmergedInspectEnv` dan `sensor_processor_node` (`auv_autonomy`) belum memakai LiDAR 360°** (masih 15 sektor sonar depan). Harus diselaraskan di Fase 0 agar RL punya persepsi 360° terhadap pipa *bracing* dan ikan dari samping/belakang.
4. **Obstacle Avoidance Dinamis:** Env RL offline belum menyertakan obstacle bergerak (proksi marine life) pada raycast & deteksi kolisi.

---

## 2. Plan Perbaikan & Re-tuning Baseline 6-DOF PID + APF (Paralel — PIC: Anggota 4)

Agar perbandingan **Deep RL vs Baseline PID** tetap sahih (*fair baseline*) pada lingkungan baru, `baseline_pid_node` ([baseline_pid_node.py](./ros2_ws/src/auv_perception_baseline/auv_perception_baseline/baseline_pid_node.py), [perception_baseline.yaml](./ros2_ws/src/auv_perception_baseline/config/perception_baseline.yaml)) **perlu diperbaiki dan di-tune ulang secara paralel** dengan Fase 0 / Fase 1 RL:

### Masalah Aktual pada PID+APF Saat Ini
1. **APF `safe_distance: 1.2 m` menghalangi masuk celah pipa oil rig:**
   * Pada *conductor bay* (celah bersih `~1.5–1.8 m`), jarak robot ke pipa kiri & kanan masing-masing `~0.75–0.9 m` (`< 1.2 m`). Dengan `repulsive_gain: 18.0` pada APF 360° (`/lidar/points`), robot berisiko tertolak keluar atau terjebak *local minimum* di mulut celah pipa.
2. **Gain PID & `integral_limit` belum dikalibrasi terhadap gelombang orbital 3D + densitas Laut Jawa:**
   * Gain saat ini (`kp=[36, 36, 42]`, `ki=[10, 10, 10]`, `kd=[22, 22, 25]`, `integral_limit=3.0` → gaya integral maks `30 N`) di-tune sebelum gelombang orbital (`T = 4.5–5.5 s`) dan variasi densitas (`~1019.8` vs `1025 kg/m³`) aktif. Gelombang periodik pada *surge/sway/heave* berisiko memicu osilasi atau *integral windup*.

### Langkah Perbaikan PID+APF (Target: Selesai Sebelum Evaluasi Gazebo Fase 2)
1. **Tuning APF untuk Celah Pipa & Marine Life:**
   * Evaluasi penurunan `apf.safe_distance` (misalnya ke rentang `0.75–0.95 m`) dan penyesuaian `repulsive_gain` / `max_repulsive_force` agar robot tetap bisa masuk celah pipa `1.5–1.8 m` sambil tetap menolak tabrakan dengan pipa dan ikan/hiu/paus.
   * Uji skenario *local minimum* di mulut *conductor bay* dan *X-bracing* (pertimbangkan komponen tangensial ringan jika robot macet saat gaya repulsif berlawanan arah dengan gaya tarik target).
2. **Re-tuning Gain PID & Anti-Windup untuk Gelombang & Arus Baru:**
   * Uji respon step dan *station-keeping* di `oil_rig.sdf` dengan `offshore_physics:=true` (`java_sea_transition` dan `java_sea_west_monsoon`) pada kedalaman dangkal (`z ≈ -5..-6 m`, efek gelombang kuat) dan dalam (`z ≈ -15..-25 m`).
   * Kalibrasi `kd` (redaman osilasi orbital gelombang) dan `ki` / `integral_limit` (menahan *steady-state offset* akibat arus lateral & selisih buoyancy densitas tanpa *windup* atau saturasi thruster).
3. **Verifikasi Regression Test:**
   * Pastikan unit test `auv_perception_baseline` (`test_baseline_pid.py`) tetap lulus dan simpan konfigurasi final ke [perception_baseline.yaml](./ros2_ws/src/auv_perception_baseline/config/perception_baseline.yaml).

### Validasi / Re-training Detektor Cacat (`defect_cnn.onnx`) & Blocker Integrasi Akhir
Sesuai 3 kapabilitas utama & milestone di [README.md](./README.md), ada **3 pekerjaan paralel wajib** di luar training RL agar proyek mencapai *end-to-end demo* & evaluasi akhir:
1. **Validasi & Fine-tuning `defect_cnn.onnx` (PIC: Anggota 4):**
   * Model [defect_cnn.onnx](./ros2_ws/src/auv_perception_baseline/models/defect_cnn.onnx) sebelumnya dilatih pada frame `submerged_pier.sdf`. Uji ulang akurasi/recall deteksi pada 15 titik `Crack_01..15` di `oil_rig.sdf` (pencahayaan & material rig baru) serta pastikan ikan/karang yang melintas di `/cam/rgb` **tidak memicu *false positive*** pada `/inspect_surface`. Lakukan *fine-tuning* singkat atau penyesuaian threshold di [perception_baseline.yaml](./ros2_ws/src/auv_perception_baseline/config/perception_baseline.yaml) bila *recall* turun.
2. **Implementasi Layer 3 Autonomy (`auv_autonomy` — PIC: Anggota 7):**
   * Saat ini `mission_planner_node.py`, `sensor_processor_node.py`, dan `rl_policy_node.py` di [ros2_ws/src/auv_autonomy/](./ros2_ws/src/auv_autonomy/) masih berupa *stub*. Wajib diselesaikan secara paralel dengan Fase 1 RL agar model `.onnx` hasil training bisa langsung dijalankan di Gazebo:
     * `mission_planner_node`: membangkitkan 3D *inspection waypoints* di `oil_rig.sdf` (termasuk mengunjungi `Crack_01..15` dan jalur sela-sela pipa) + FSM (`TRANSIT` → `INSPECT_SCAN` → `STATION_KEEP` **5 detik** saat cacat terdeteksi pada `/inspect_surface`).
     * `sensor_processor_node`: mengonversi `/odom/filtered`, `/target_pose`, `/sonar`, dan `/lidar/points` ke `/rl/observation` yang **100% identik** dengan `SubmergedInspectEnv`.
     * `rl_policy_node`: *inference* ONNX Runtime (`inspect_policy.onnx`) → `/cmd_wrench` + *plug-and-play switch* **RL vs Baseline PID** di `full_simulation.launch.py`.
3. **Skrip Evaluasi Otomatis & Visualisasi RViz2 (`evaluation/` — PIC: Anggota 8):**
   * Lengkapi [evaluate_bag.py](./evaluation/scripts/evaluate_bag.py) (saat ini masih *stub*) untuk menghitung seluruh **6 metrik validasi** dari `ros2 bag record` serta siapkan konfigurasi RViz2 (*3D path*, *sonar/LiDAR*, *defect markers*) untuk video demo *split-screen*.

---

## 3. Fase 0 — Sinkronisasi Env RL Offline Sebelum Training Paralel (Gate Wajib)

Training paralel oleh 6–8 orang **baru dimulai** setelah `SubmergedInspectEnv` dan `train.py` disinkronkan pada satu versi yang sama:

### Checklist Gate Fase 0 (PIC: Anggota 5 & Anggota 6)
1. **Geometri Multi-Pipa Oil Rig di [submerged_inspect_env.py](./rl_training/envs/submerged_inspect_env.py):**
   * Perluas model 1 silinder tunggal agar mencakup kaki miring (*battered leg*), *horizontal/diagonal bracing*, celah pipa sempit (*conductor bay* 3×6), dan kedalaman kerja oil rig (`z` hingga `-40 m`).
   * Tentukan metode *raycasting* cepat (aproksimasi segmen silinder/kapsul 3D atau SDF/voxel) agar throughput training tetap tinggi.
2. **Proksi Marine Life (7 Kategori Ukuran & Kecepatan) di `SubmergedInspectEnv`:**
   * Tambahkan *moving obstacles* (elipsoid/kapsul bergerak `0.15–1.8 m/s`, ukuran mewakili `small_fish` hingga `shark`/`whale`, termasuk *crossing encounter*) ke raycast sensor dan deteksi kolisi tanpa membocorkan koordinat ground-truth ikan ke observasi.
3. **Sinkronisasi Fisika Gelombang & Arus:**
   * Verifikasi keselarasan `_update_offshore_current()` di `submerged_inspect_env.py` dengan [dave_offshore_current.py](./ros2_ws/src/auv_gazebo/scripts/dave_offshore_current.py) dan [java_sea_env_profile.json](./contracts/java_sea_env_profile.json), termasuk perilaku arus di kedalaman `< -9.573 m`.
4. **Integrasi LiDAR 360° & Kontrak Observasi/Reward:**
   * Tambahkan simulasi raycast LiDAR 360° ke `SubmergedInspectEnv` dan sinkronkan dengan `sensor_processor_node` (`auv_autonomy`).
   * Putuskan di [contracts/topics_contract.md](./contracts/topics_contract.md) apakah $O_t \in \mathbb{R}^{24}$ diperluas dengan sektor LiDAR 360° atau tetap 24-dim dengan `/lidar/points` sebagai *safety shield* di layer kontrol.
   * Sesuaikan reward `w3_standoff` & `w5_proximity` agar tidak konflik di sela-sela pipa.
5. **Verifikasi & Freeze Versi:**
   * Env lulus `check_env()` Stable-Baselines3, file config YAML untuk tiap slot siap, lalu freeze commit/tag dasar sebelum seluruh tim `git pull`.

---

## 4. Fase 1 — Pembagian Training RL Paralel (6–8 Orang)

Setiap orang menjalankan **1 slot eksperimen independen** di mesin masing-masing:

### 4.1 Pembagian untuk 8 Orang

| Slot | PIC | Peran Eksperimen | Algoritma | Seed | DR (`--dr` / `--no-dr`) | Fokus Skenario / Variasi Config | Rekomendasi Mesin |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **Worker 1** | `TBD` | Main Policy — Seed 1 | **SAC** | `42` | `--dr` | Config utama Env final (Oil Rig + Java Sea Waves + Marine Life `standard` + LiDAR 360°) | GPU / CPU multi-core |
| **Worker 2** | `TBD` | Main Policy — Seed 2 | **SAC** | `101` | `--dr` | Replikasi seed ke-2 (grafik *mean ± std*) | GPU / CPU multi-core |
| **Worker 3** | `TBD` | Main Policy — Seed 3 | **SAC** | `202` | `--dr` | Replikasi seed ke-3 (grafik *mean ± std*) | CPU / iGPU |
| **Worker 4** | `TBD` | Pembanding Algoritma — PPO | **PPO** | `42`, `101` | `--dr` | Pembanding on-policy pada config utama yang sama | CPU-only (cocok untuk PPO) |
| **Worker 5** | `TBD` | Spesialis Celah Pipa (*Tight Pipe-Gap / Bracing*) | **SAC** | `42` | `--dr` | Proporsi episode lebih tinggi di *conductor bay* & *X-bracing* + tuning `w5_proximity` / `w3_standoff` | GPU / CPU |
| **Worker 6** | `TBD` | Robustness Gelombang & Marine Life Stress-Test | **SAC** | `42` | `--dr` | Rentang DR West Monsoon ekstrem + kepadatan marine life `stress_test` (termasuk *shark/dolphin/whale*) | GPU / CPU |
| **Worker 7** | `TBD` | Ablation — Without DR (E4) | **SAC** | `42` | `--no-dr` | Menghasilkan `inspect_policy_nodr.onnx` untuk skenario E4 | CPU / GPU |
| **Worker 8** | `TBD` | Ablation — Without Marine Life / Tuning Cadangan | **SAC** | `42` | `--dr` | Pembanding tanpa obstacle dinamis *(atau variasi tuning reward/curriculum ke-2)* | CPU / GPU |

*(Catatan: Anggota 4 dapat tetap fokus pada perbaikan & re-tuning **Baseline PID+APF** di Bagian 2 atau berbagi slot PPO bila waktu memungkinkan.)*

### 4.2 Penyesuaian Jika Hanya 6 Orang yang Training RL

Jika 2 orang fokus di perbaikan PID+APF (Anggota 4) dan integrasi `auv_autonomy`/evaluasi (Anggota 7/8), gunakan **6 Worker prioritas**:

| Slot | PIC | Cakupan Eksperimen |
| :--- | :---: | :--- |
| **Orang 1** | `TBD` | Worker 1 — Main **SAC** (Seed `42`) |
| **Orang 2** | `TBD` | Worker 2 — Main **SAC** (Seed `101`) |
| **Orang 3** | `TBD` | Worker 5 — Spesialis Celah Pipa (*Tight Pipe-Gap / Bracing*) |
| **Orang 4** | `TBD` | Worker 4 — Pembanding **PPO** (Seed `42` & `101`) |
| **Orang 5** | `TBD` | Worker 6 — Robustness Gelombang & Marine Life Stress-Test (atau Worker 3 Seed `202`) |
| **Orang 6** | `TBD` | Worker 7 — Ablation `--no-dr` (E4), dilanjutkan Worker 8 bila sempat |

---

## 5. Cara Menjalankan Training (Mengacu pada `train.py` Saat Ini)

### 5.1 Setup Lingkungan Python
```bash
git pull origin main
cd rl_training
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 5.2 Perintah Dasar ([train.py](./rl_training/training/train.py))
Flag yang saat ini tersedia di `rl_training/training/train.py` adalah `--config`, `--algo`, `--seed`, `--total-timesteps`, `--n-envs`, `--device`, `--dr` / `--no-dr`, dan `--wandb`.

```bash
# SAC dengan DR (ganti <config_slot>.yaml dan <seed> sesuai slot)
python training/train.py \
  --config training/configs/<config_slot>.yaml \
  --algo sac \
  --seed <seed> \
  --dr \
  --n-envs 4

# PPO di CPU
python training/train.py \
  --config training/configs/<config_slot>.yaml \
  --algo ppo \
  --seed <seed> \
  --dr \
  --n-envs 4 \
  --device cpu

# Ablation Without DR (E4)
python training/train.py \
  --config training/configs/<config_slot>.yaml \
  --algo sac \
  --seed 42 \
  --no-dr \
  --n-envs 4
```
*(File `<config_slot>.yaml` dan `--total-timesteps` ditetapkan pada Fase 0.)*

### 5.3 Monitoring Progres
```bash
tensorboard --logdir rl_training/logs/tensorboard
```
Pantau `ep_rew_mean`, `ep_len_mean`, dan `eval_logs`. Jika pada skenario celah pipa atau marine life robot terlalu sering *early-terminate* karena kolisi, laporkan ke PIC RL untuk penyesuaian *curriculum* atau *reward shaping*.

---

## 6. Fase 2 — Seleksi Model, Export ONNX & Validasi Sim-to-Sim Gazebo

1. **Evaluasi Silang Offline:**
   * Kumpulkan `best_model.zip` dan `run_config.yaml` dari semua worker, lalu bandingkan secara seragam pada:
     * Inspeksi kaki miring (*battered leg* & area *cracks*).
     * Traversing **sela-sela pipa** (*bracing* & *conductor pipe bay*).
     * Gelombang & arus Laut Jawa (`java_sea_transition`, `java_sea_west_monsoon`, `java_sea_east_monsoon`) + marine life (`standard` & `stress_test`).
   * **Target dasar ([README.md](./README.md)):** *mission success rate* $\ge 90\%$ dan *station-keeping error* $< 0.15\text{ m}$ di Fossen env.
2. **Export ke ONNX ([export_onnx.py](./rl_training/training/export_onnx.py)):**
   ```bash
   python training/export_onnx.py \
     --model checkpoints/<run_terbaik>/best_model.zip \
     --algo <sac|ppo> \
     --output ../ros2_ws/src/auv_autonomy/models/inspect_policy.onnx
   ```
   Pastikan verifikasi ONNX mencetak `[Verify] OK`. Export juga `inspect_policy_nodr.onnx` (E4) dan pembanding PPO bila diperlukan.
3. **Validasi Sim-to-Sim & Eksperimen Kuantitatif di Gazebo (Sesuai [README.md](./README.md) Section 5):**
   * Jalankan lingkungan terpadu (`oil_rig.sdf` + karang/seabed + gelombang Laut Jawa + marine life + LiDAR 360°):
     ```bash
     ros2 launch auv_gazebo full_simulation.launch.py
     ```
   * **Experiment Matrix (10 Trials per Kontroler: SAC, PPO, Baseline 6-DOF PID+APF):**
     * **E1 (Calm Water Inspection):** `offshore_physics:=false`, `marine_life:=false` — validasi dasar Trajectory RMSE, *stand-off*, navigasi celah pipa, & deteksi cacat.
     * **E2 (Constant Cross-Current):** arus konstan `0.5 m/s` — target benchmark **RMSE $< 0.10\text{ m}$** tanpa *thruster saturation*.
     * **E3 (Dynamic / Java Sea Waves & Current):** `offshore_physics:=true` (`java_sea_west_monsoon`) + `marine_life:=true` (`standard` & `controlled_encounter`) — uji adaptasi RL vs PID statis saat *station-keeping* 5 detik dan menghindar ikan.
     * **E4 (Sim-to-Sim DR Ablation):** kondisi E3 membandingkan `inspect_policy.onnx` (*with DR*) vs `inspect_policy_nodr.onnx` (*without DR*).
   * **6 Metrik Validasi Wajib (dihitung otomatis via `evaluate_bag.py`):**
     1. **Trajectory & Station-Keeping RMSE (m)** (target E2 $< 0.10\text{ m}$, *station-keeping* $< 0.15\text{ m}$ selama 5 detik).
     2. **Disturbance Rejection & Control Loop Latency:** *settling time* ($\text{s}$), *thruster saturation rate*, dan latensi loop EKF + Policy + TAM ($\text{ms}$).
     3. **Defect Detection Accuracy / Recall (%)** pada `Crack_01..15` di bawah pencahayaan *turbid* (+ *false-positive rate* saat marine life melintas).
     4. **Obstacle Clearance & Collision Rate (%):** deviasi *stand-off* dari $1.5\text{ m}$ serta tingkat tabrakan pipa/bracing dan marine life.
     5. **Control Effort / Energy Proxy:** $E_{\text{proxy}} = \sum_{t=0}^{T} \sum_{i=1}^{8} \tau_{i,t}^2 \Delta t$.
     6. **Sim-to-Sim Transfer Gap:** perbandingan *success rate* & RMSE antara Fossen Python env vs Gazebo Harmonic.
   * **Fallback Plan Sim-to-Sim Gap ([README.md](./README.md) Section 6):** Jika output langsung `/cmd_wrench` dari `rl_policy_node` mengalami osilasi/gap besar di `oil_rig.sdf`, ubah output RL menjadi *high-level velocity command* (`/cmd_vel`) yang diteruskan ke *inner-loop velocity PID* sebelum masuk ke `thruster_allocator_node`.

---

## 7. Aturan Git & Anti-Konflik

* **Jangan commit file checkpoint besar (`.zip`) maupun folder log TensorBoard ke Git.** Simpan di penyimpanan bersama tim (Google Drive / W&B) dengan penamaan `<algo>_<slot>_dr<0|1>_s<seed>`.
* **File yang masuk ke Git:** kode environment/training, config YAML final (`rl_training/training/configs/` & `perception_baseline.yaml`), model `.onnx` terpilih di `ros2_ws/src/auv_autonomy/models/`, dan ringkasan metrik/grafik evaluasi di `evaluation/results/`.
* Jangan mengubah [contracts/](./contracts/) di tengah sesi training paralel tanpa kesepakatan seluruh tim.

---

## 8. Pelacakan Progres Paralel (Diisi Saat Eksekusi)

| Slot / Track | PIC | Config / Fokus | Algo / Kontroler | Seed | Status | Best Eval / Metrik | Catatan / Link |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **PID & Defect Track** | Anggota 4 | Re-tuning PID + APF 360° & Validasi `defect_cnn.onnx` di `oil_rig.sdf` | PID+APF / CNN | - | `PENDING` | - | - |
| **Autonomy Track** | Anggota 7 | Implementasi `auv_autonomy` (FSM 5s + `sensor_processor` + ONNX + switch RL/PID) | ROS 2 | - | `PENDING` | - | - |
| **Eval & Demo Track** | Anggota 8 | Implementasi `evaluate_bag.py` (6 metrik) + RViz2 + E1–E4 10 trials + Video Split-Screen | Eval | - | `PENDING` | - | - |
| Worker 1 | `TBD` | Main (Oil Rig + Waves + Fish + LiDAR 360°) | SAC | `42` | `PENDING` | - | - |
| Worker 2 | `TBD` | Main | SAC | `101` | `PENDING` | - | - |
| Worker 3 | `TBD` | Main | SAC | `202` | `PENDING` | - | - |
| Worker 4 | `TBD` | Main (PPO Comparison) | PPO | `42`, `101` | `PENDING` | - | - |
| Worker 5 | `TBD` | Tight Pipe-Gap / Bracing | SAC | `42` | `PENDING` | - | - |
| Worker 6 | `TBD` | Waves & Marine Life Stress-Test | SAC | `42` | `PENDING` | - | - |
| Worker 7 | `TBD` | Ablation `--no-dr` (E4) | SAC | `42` | `PENDING` | - | - |
| Worker 8 | `TBD` | Ablation Without Fish / Cadangan | SAC | `42` | `PENDING` | - | - |
