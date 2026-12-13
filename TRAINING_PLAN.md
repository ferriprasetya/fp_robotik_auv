# Rencana Training Ulang Paralel (Deep RL & Defect CNN) — Environment Locked

> **Status Environment: LOCKED.** Lingkungan simulasi Gazebo (`oil_rig.sdf` + dasar laut & 200 karang + gelombang & arus Laut Jawa + marine life 7 spesies + LiDAR 360° + `CameraFollowToggle` di `full_simulation.launch.py`) sudah final dan **dikunci**.

---

## 1. Audit State Project Saat Ini (vs Tujuan Final Project di [README.md](./README.md))

| Modul / Komponen | PIC | Status Saat Ini | Aksi Lanjutan |
| :--- | :---: | :---: | :--- |
| **`auv_description`** (BlueROV2 Heavy + 8 Thrusters + **LiDAR 360°**) | Anggota 1 | **DONE** | Siap dipakai; Anggota 1 dialihkan ke slot **Training RL**. |
| **`auv_gazebo`** (`oil_rig.sdf`, karang/seabed, gelombang Laut Jawa, **7 spesies marine life**, `CameraFollowToggle`, `full_simulation.launch.py`) | Anggota 2 | **DONE (LOCKED)** | Siap dipakai; Anggota 2 dialihkan ke slot **Training RL**. |
| **`auv_control_lowlevel`** (EKF + Thruster Allocator) | Anggota 3 | **DONE** | Berjalan di `full_simulation`; Anggota 3 dialihkan ke slot **Training RL**. |
| **Baseline 6-DOF PID + APF 360°** (`baseline_pid_node`) | Anggota 4 | **DONE** | Sudah dikerjakan & terintegrasi dengan `/sonar` + `/lidar/points`. |
| **Defect Detection CNN** (`defect_cnn.onnx`) | Anggota 4 | **PERLU RE-TRAINING** | Model lama dilatih pada `submerged_pier.sdf`. Harus dilatih ulang pada `oil_rig.sdf` + kelas negatif ikan/karang (**Track A**). |
| **RL Offline Env** (`SubmergedInspectEnv`) | Anggota 5 | **PERLU UPDATE (Fase 0)** | Masih 1 silinder tunggal tanpa LiDAR 360° & tanpa marine life (**Fase 0**). |
| **Deep RL Policy** (`inspect_policy.onnx`) | Anggota 6 + Tim | **PERLU RE-TRAINING** | Model lama dilatih sebelum oil rig, celah pipa, LiDAR 360°, dan marine life (**Track B**). |
| **`auv_autonomy`** (`mission_planner`, `sensor_processor`, `rl_policy`) | Anggota 7 | **STUB (BLOCKER)** | Wajib diselesaikan paralel agar `.onnx` bisa jalan *end-to-end* di Gazebo (**Track C**). |
| **`evaluation/`** (`evaluate_bag.py`, RViz2, E1–E4 10 trials, video) | Anggota 8 | **STUB** | Wajib dilengkapi paralel untuk menghitung 6 metrik validasi README (**Track C**). |

---

## 2. Pembagian Tugas Paralel 8 Orang (Ringkasan)

Karena **PID sudah selesai** dan **Training CNN dikerjakan khusus oleh Anggota 4**, sisa **7 orang** dibagi untuk **Training RL Paralel** serta penyelesaian **integrasi `auv_autonomy` & `evaluation/`**:

| Anggota | Fokus Utama | Tugas Paralel / Sekunder |
| :--- | :--- | :--- |
| **Anggota 4** | **Track A — Training Ulang Defect CNN (`defect_cnn.onnx`)** | Capture dataset `oil_rig.sdf` + retrain + validasi bebas *false positive* ikan/karang |
| **Anggota 5** | **Fase 0 (Update `SubmergedInspectEnv`)** → **RL Worker 2 (SAC Seed `101`)** | Support perbaikan env jika ada masalah konvergensi saat training |
| **Anggota 6** | **Fase 0 (Config RL)** → **RL Worker 1 (Main SAC Seed `42`)** | Lead RL: monitoring W&B/TensorBoard, cross-eval, & export `.onnx` |
| **Anggota 1** | **RL Worker 3 — Spesialis Celah Pipa (*Tight Pipe-Gap / Bracing*, SAC)** | Uji Sim-to-Sim Gazebo (laptop RTX) setelah model `.onnx` jadi |
| **Anggota 2** | **RL Worker 4 — Robustness Gelombang & Marine Life Stress-Test (SAC)** | Uji Sim-to-Sim Gazebo (laptop RTX) pada skenario E1–E4 |
| **Anggota 3** | **RL Worker 5 — Pembanding Algoritma PPO (Seed `42` & `101`, CPU)** | Bantu kalibrasi skala wrench bila muncul *Sim-to-Sim gap* |
| **Anggota 8** | **Track C — `evaluate_bag.py` (6 metrik) + RViz2** | **RL Worker 6 — Ablation E4 (`--no-dr`, SAC Seed `42`)** berjalan di background |
| **Anggota 7** | **Track C — Implementasi `auv_autonomy` (FSM 5s + ONNX + switch RL/PID)** | **RL Worker 7 (Opsional) — SAC Seed `202`** *(atau diambil alih Anggota 1/3 setelah run pertama selesai bila laptop Anggota 7 fokus di ROS 2)* |

---

## 3. Track A — Training Ulang Defect Detection CNN (PIC: Anggota 4)

Model saat ini ([defect_cnn.onnx](./ros2_ws/src/auv_perception_baseline/models/defect_cnn.onnx), metrik di [training_metrics.json](./ros2_ws/src/auv_perception_baseline/models/training_metrics.json)) dilatih pada 1.280 sampel dari `submerged_pier.sdf`. Karena world kini adalah `oil_rig.sdf` dengan warna/pencahayaan baru, 15 mesh retakan (`Crack_01..15`), karang, dan 7 spesies marine life, perlu training ulang agar akurasi/recall tetap tinggi tanpa *false positive*:

1. **Capture Dataset Baru dari `oil_rig.sdf`:**
   * Gunakan/sesuaikan [capture_gazebo_dataset.py](./ros2_ws/src/auv_perception_baseline/scripts/capture_gazebo_dataset.py) pada `oil_rig.sdf`:
     * **Kelas Positif (`crack`, `corrosion`, `biofouling`):** ambil frame dari `Crack_01..15` pada berbagai jarak *stand-off* (`1.0–2.5 m`), sudut pandang, dan kedalaman (`-4 m` hingga `-35 m`).
     * **Kelas Negatif (`none`) — WAJIB diperluas:** pipa oil rig bersih (hijau/oranye/kuning), area sela-sela pipa, air keruh terbuka, dasar laut + karang, serta **frame saat ikan/hiu/pari/lumba-lumba/paus melintas di depan kamera** agar tidak salah terdeteksi sebagai cacat.
2. **Training & Export ONNX:**
   * Jalankan [train_defect_cnn.py](./ros2_ws/src/auv_perception_baseline/scripts/train_defect_cnn.py) untuk menghasilkan [defect_cnn.onnx](./ros2_ws/src/auv_perception_baseline/models/defect_cnn.onnx) baru dan perbarui [training_metrics.json](./ros2_ws/src/auv_perception_baseline/models/training_metrics.json).
3. **Verifikasi di Live Gazebo (`full_simulation.launch.py`):**
   * Pastikan `/inspect_surface` mendeteksi `Crack_01..15` dengan *recall* tinggi dan **tidak** memicu deteksi palsu saat marine life melintas.

---

## 4. Track B — Training Ulang Deep RL Paralel (5–7 Orang)

### 4.1 Fase 0 — Update & Freeze `SubmergedInspectEnv` (Gate Wajib | PIC: Anggota 5 & 6)
Training RL paralel **dimulai setelah Fase 0 di-merge & di-pull oleh semua worker** agar semua eksperimen menggunakan versi environment yang persis sama:

1. **Geometri Multi-Pipa Oil Rig ([submerged_inspect_env.py](./rl_training/envs/submerged_inspect_env.py)):**
   * Perluas dari 1 silinder tunggal (`r=0.55 m`, seabed `-7.85 m`) ke struktur multi-pipa 3D sesuai [rig.obj](./ros2_ws/src/auv_gazebo/models/oil_rig/rig.obj):
     * 8 kaki miring (*battered legs*, diameter `~1.2 m`), *horizontal framing* (`z ≈ -12 m`, `-38 m`), dan *diagonal X-bracing*.
     * Skenario **celah pipa sempit** (*conductor bay* 3×6, jarak pusat `2.2–2.5 m`, celah bersih `~1.5–1.8 m` vs hull BlueROV2 `~0.6 m`).
     * Rentang kedalaman kerja oil rig hingga `-40.15 m`.
2. **Proksi 7 Spesies Marine Life:**
   * Tambahkan *moving obstacles* (elipsoid/kapsul bergerak `0.15–1.8 m/s`, ukuran `0.25 m` hingga `8.5 m` sesuai [marine_life.yaml](./ros2_ws/src/auv_gazebo/config/marine_life.yaml)) ke raycast sensor dan deteksi kolisi, tanpa membocorkan koordinat ground-truth ikan ke observasi.
3. **Sinkronisasi Fisika Gelombang & Arus Laut Jawa:**
   * Pastikan `_update_offshore_current()` selaras dengan [dave_offshore_current.py](./ros2_ws/src/auv_gazebo/scripts/dave_offshore_current.py) & [java_sea_env_profile.json](./contracts/java_sea_env_profile.json) (termasuk konsistensi *depth clamp* di bawah `-9.573 m`).
4. **Integrasi LiDAR 360° & Review Reward:**
   * Tambahkan simulasi raycast **LiDAR 360°** (setara `/lidar/points` `360×16`, `0.15–12.0 m`) di `SubmergedInspectEnv` dan selaraskan dengan `sensor_processor_node` (Anggota 7).
   * Kunci keputusan di [contracts/topics_contract.md](./contracts/topics_contract.md): apakah $O_t \in \mathbb{R}^{24}$ diperluas dengan sektor LiDAR 360° atau tetap 24-dim dengan LiDAR 360° sebagai *safety shield*.
   * Sesuaikan `w3_standoff` & `w5_proximity` agar aturan *stand-off* `1.5 m` tidak konflik saat robot melintasi celah pipa `1.5–1.8 m`.
5. **Verifikasi & Freeze:**
   * Lulus `check_env()` Stable-Baselines3, siapkan config YAML per worker di `rl_training/training/configs/`, lalu kunci commit/tag dasar sebelum seluruh tim `git pull`.

### 4.2 Matriks Pembagian Slot Training RL Paralel (Sisa Anggota Selain Anggota 4)

| Worker | PIC | Peran Eksperimen | Algoritma | Seed | DR | Fokus Config / Skenario | Rekomendasi Mesin |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **Worker 1** | **Anggota 6** | **Main Policy — Seed 1** | **SAC** | `42` | `--dr` | Config utama Env final (Oil Rig + Waves + Marine Life `standard` + LiDAR 360°) | GPU / CPU multi-core |
| **Worker 2** | **Anggota 5** | **Main Policy — Seed 2** | **SAC** | `101` | `--dr` | Replikasi seed ke-2 (untuk grafik *mean ± std*) | GPU / CPU multi-core |
| **Worker 3** | **Anggota 1** | **Spesialis Celah Pipa (*Tight Pipe-Gap*)** | **SAC** | `42` | `--dr` | Proporsi tinggi episode di *conductor bay* & *X-bracing* + tuning `w5_proximity` / `w3_standoff` | GPU / RTX |
| **Worker 4** | **Anggota 2** | **Robustness Gelombang & Marine Life Stress** | **SAC** | `42` | `--dr` | DR West Monsoon ekstrem + kepadatan marine life `stress_test` (hingga 28 entitas) | GPU / RTX |
| **Worker 5** | **Anggota 3** | **Pembanding Algoritma — PPO** | **PPO** | `42`, `101` | `--dr` | Pembanding on-policy pada config utama yang sama (`--device cpu --n-envs 8`) | CPU-only |
| **Worker 6** | **Anggota 8** | **Ablation E4 — Without DR** | **SAC** | `42` | `--no-dr` | Menghasilkan `inspect_policy_nodr.onnx` untuk E4 (dijalankan sambil coding `evaluate_bag.py`) | CPU / GPU |
| **Worker 7** *(Opsional)* | **Anggota 7** *(atau estafet Anggota 1/3)* | **Main Policy — Seed 3 / Ablation No-Fish** | **SAC** | `202` | `--dr` | Melengkapi 3 random seeds Main SAC *(prioritas utama Anggota 7 tetap menyelesaikan `auv_autonomy`)* | CPU / GPU |

### 4.3 Perintah Eksekusi Standar ([train.py](./rl_training/training/train.py))
```bash
git pull origin main
cd rl_training && source .venv/bin/activate

# SAC dengan DR (Worker 1, 2, 3, 4, 7)
python training/train.py --config training/configs/<config_slot>.yaml --algo sac --seed <seed> --dr --n-envs 4

# PPO di CPU (Worker 5 — Anggota 3)
python training/train.py --config training/configs/<config_slot>.yaml --algo ppo --seed 42 --dr --n-envs 8 --device cpu

# Ablation Without DR (Worker 6 — Anggota 8)
python training/train.py --config training/configs/<config_slot>.yaml --algo sac --seed 42 --no-dr --n-envs 4

# Monitoring lokal
tensorboard --logdir logs/tensorboard
```

---

## 5. Track C — Integrasi `auv_autonomy` & Evaluasi Akhir (Paralel dengan Track B)

Agar hasil training RL dan CNN langsung bisa didemokan dan dievaluasi sesuai [README.md](./README.md), dua track ini berjalan **bersamaan** dengan training RL:

1. **Layer 3 Autonomy (`ros2_ws/src/auv_autonomy/` — PIC: Anggota 7):**
   * `mission_planner_node.py`: membangkitkan *3D inspection waypoints* di `oil_rig.sdf` (mengunjungi `Crack_01..15` dan jalur sela-sela pipa) + FSM (`TRANSIT` → `INSPECT_SCAN` → `STATION_KEEP` **5 detik** saat `/inspect_surface` mendeteksi cacat).
   * `sensor_processor_node.py`: mengonversi `/odom/filtered`, `/target_pose`, `/sonar`, dan `/lidar/points` ke `/rl/observation` yang **100% identik** dengan `SubmergedInspectEnv`.
   * `rl_policy_node.py`: ONNX Runtime *inference* (`inspect_policy.onnx`) → `/cmd_wrench` + *plug-and-play switch* **RL vs Baseline PID** di `full_simulation.launch.py`.
2. **Evaluasi & Visualisasi (`evaluation/` — PIC: Anggota 8):**
   * Lengkapi [evaluate_bag.py](./evaluation/scripts/evaluate_bag.py) untuk menghitung otomatis **6 metrik validasi** dari `ros2 bag record`.
   * Setup visualisasi RViz2 (*3D path*, *sonar/LiDAR*, *defect markers*) untuk video demo *split-screen*.

---

## 6. Fase 2 — Seleksi Model, Export ONNX & Eksperimen Kuantitatif Gazebo

1. **Cross-Evaluation Offline & Export ONNX (Anggota 6):**
   * Kumpulkan `best_model.zip` & `run_config.yaml` dari semua worker (via Google Drive / W&B, **jangan commit `.zip` atau folder `logs/` ke Git**).
   * Target offline ([README.md](./README.md)): *mission success rate* $\ge 90\%$ dan *station-keeping error* $< 0.15\text{ m}$.
   * Export via [export_onnx.py](./rl_training/training/export_onnx.py) (pastikan `[Verify] OK`):
     ```bash
     python training/export_onnx.py \
       --model checkpoints/<best_run>/best_model.zip \
       --algo <sac|ppo> \
       --output ../ros2_ws/src/auv_autonomy/models/inspect_policy.onnx
     ```
     *(Export juga `inspect_policy_nodr.onnx` dari Worker 6 dan pembanding PPO dari Worker 5.)*
2. **Gazebo Experiment Matrix (10 Trials per Kontroler: SAC, PPO, Baseline PID+APF | PIC: Anggota 8, 1, 2):**
   * Jalankan di environment terkunci: `ros2 launch auv_gazebo full_simulation.launch.py`
   * **E1 (Calm Water):** `offshore_physics:=false`, `marine_life:=false` — validasi dasar Trajectory RMSE, *stand-off*, celah pipa, & deteksi cacat CNN baru.
   * **E2 (Constant Cross-Current `0.5 m/s`):** target benchmark **RMSE $< 0.10\text{ m}$** tanpa *thruster saturation*.
   * **E3 (Java Sea Waves + Marine Life):** `offshore_physics:=true` (`java_sea_west_monsoon`) + `marine_life:=true` (`standard` & `controlled_encounter`) — uji adaptasi RL vs PID saat *station-keeping* 5 detik & avoidance marine life.
   * **E4 (DR Ablation):** kondisi E3 membandingkan `inspect_policy.onnx` (*with DR*) vs `inspect_policy_nodr.onnx` (*without DR*).
3. **6 Metrik Validasi Wajib ([README.md](./README.md)):**
   1. Trajectory & Station-Keeping RMSE ($\text{m}$)
   2. Disturbance Rejection (*Settling Time* $\text{s}$, *saturation rate*) & Control Loop Latency ($\text{ms}$)
   3. Defect Detection Accuracy / Recall (%) & *false-positive rate* di `oil_rig.sdf`
   4. Obstacle Clearance & Collision Rate (%) (deviasi *stand-off* $1.5\text{ m}$, tabrakan pipa/bracing & marine life)
   5. Control Effort / Energy Proxy: $E_{\text{proxy}} = \sum_{t=0}^{T} \sum_{i=1}^{8} \tau_{i,t}^2 \Delta t$
   6. Sim-to-Sim Transfer Gap (Fossen Python env vs Gazebo Harmonic)
4. **Fallback Plan Sim-to-Sim Gap:** Jika output langsung `/cmd_wrench` RL mengalami osilasi/gap besar di `oil_rig.sdf`, ubah output `rl_policy_node` ke *high-level velocity command* (`/cmd_vel`) → *inner-loop velocity PID* → `thruster_allocator_node`.

---

## 7. Papan Pelacakan Progres Tim (8 Orang)

| Track / Worker | PIC | Fokus Pekerjaan | Output Utama | Status | Metrik / Link |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Track A (CNN)** | **Anggota 4** | Capture dataset `oil_rig.sdf` (+ negatif ikan/karang) & retrain CNN | `defect_cnn.onnx`, `training_metrics.json` | `PENDING` | - |
| **Fase 0 (RL Env)** | **Anggota 5 & 6** | Update `SubmergedInspectEnv` (Oil Rig + LiDAR 360° + Marine Life + Waves) | Env freeze + config YAML | `PENDING` | - |
| **RL Worker 1** | **Anggota 6** | Main **SAC** (Seed `42`, `--dr`) | `best_model.zip` → `inspect_policy.onnx` | `PENDING` | - |
| **RL Worker 2** | **Anggota 5** | Main **SAC** (Seed `101`, `--dr`) | `best_model.zip` (multi-seed) | `PENDING` | - |
| **RL Worker 3** | **Anggota 1** | Spesialis Celah Pipa (*Tight Pipe-Gap / Bracing*, **SAC** Seed `42`) | `best_model.zip` | `PENDING` | - |
| **RL Worker 4** | **Anggota 2** | Robustness Gelombang & Marine Life Stress (**SAC** Seed `42`) | `best_model.zip` | `PENDING` | - |
| **RL Worker 5** | **Anggota 3** | Pembanding **PPO** (Seed `42` & `101`, CPU `--n-envs 8`) | `best_model.zip` → `inspect_policy_ppo.onnx` | `PENDING` | - |
| **RL Worker 6 + Eval** | **Anggota 8** | Ablation E4 (`--no-dr`, **SAC** Seed `42`) + `evaluate_bag.py` + RViz2 | `inspect_policy_nodr.onnx`, 6 metrik, video | `PENDING` | - |
| **Autonomy (+ RL W7)** | **Anggota 7** | Implementasi `auv_autonomy` (FSM 5s + ONNX + switch RL/PID) *(+ opsional SAC Seed `202`)* | Node ROS 2 aktif di `full_simulation` | `PENDING` | - |
