# SAC Worker 1 — Anggota 6 (`inspect_policy.onnx`)

Hasil training dan evaluasi *offline* **Main SAC (Seed 42, `--dr`)** pada environment terkunci `oil_rig` ($O_t \in \mathbb{R}^{40}$, multi-pipa + *conductor bay* 3×6, LiDAR 360°, gelombang & arus Laut Jawa Copernicus, serta 7 spesies *marine life*).

- **Hardware:** NVIDIA GeForce RTX 3050 6GB (CUDA) + 12 parallel environments (`SubprocVecEnv`)
- **Total Timesteps:** 2.000.000 steps (1,5M + 500k `--resume` dengan `replay_buffer.pkl`)
- **Model Terpilih:** `best_model.zip` @ **1.650.000 steps** (`eval_reward = +903,44 ± 102,36`)
- **Export ONNX:** [`ros2_ws/src/auv_autonomy/models/inspect_policy.onnx`](../../../ros2_ws/src/auv_autonomy/models/inspect_policy.onnx) (`[Verify] OK`, `max_diff = 1.19e-07`, input `[batch_size, 40]` → output `[batch_size, 4]`)

![Kurva Training SAC 0-2M](sac_training_curve.png)

---

## 1. Evaluasi Resmi Offline (`eval_offline_policy.py` — Ablation E4 DR vs No-DR)

Menggunakan skrip resmi [`evaluation/scripts/eval_offline_policy.py`](../../scripts/eval_offline_policy.py) (`seeds 2000–2019` No-DR, `seeds 2500–2519` With-DR) sehingga langsung kompatibel dengan `evaluate_bag.py --offline-metrics`:

| Model | Mode Eval | Success Rate | Mean Reward | Collision Rate | Structure Col | Fish Col | Station-Keep RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SAC 2,0M With DR (Worker 1, Anggota 6)** | `DR=True` (`2500–2519`) | **95,0% (19/20)** | **+862,79 ± 22,22** | **0,0%** | **0,0%** | **0,0%** | **0,075 m** |
| **SAC 1,0M No-DR (Worker 6, Anggota 8)** | `DR=True` (`2500–2519`) | 40,0% (8/20) | +381,07 ± 263,57 | 25,0% | 25,0% | 0,0% | 0,992 m |
| **SAC 2,0M With DR (Worker 1, Anggota 6)** | `DR=False` (`2000–2019`) | **85,0% (17/20)** | **+721,22 ± 328,00** | 15,0% | **0,0%** | 15,0% | 0,162 m |
| **SAC 1,0M No-DR (Worker 6, Anggota 8)** | `DR=False` (`2000–2019`) | 40,0% (8/20) | +428,59 ± 320,04 | 20,0% | 5,0% | 15,0% | 0,496 m |

File JSON baseline tersimpan di [`../worker1_sac_offline_metrics.json`](../worker1_sac_offline_metrics.json).

---

## 2. Evaluasi Silang Unseen Multi-Blok (80 Episode Total, `DR=True`)

| Blok Seed (`DR=True`) | Sukses | `battered_leg` | `pipe_gap` | Tabrakan Rig | Tabrakan Ikan | `STATION_KEEP` RMSE / Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `seeds 200–239` (40 ep) | **36/40 (90,0%)** | 29/33 (87,9%) | **7/7 (100%)** | **0** | 2 | 0,101 m (final err) |
| `seeds 3000–3019` (20 ep, [`sac_dr_3000.csv`](sac_dr_3000.csv)) | **18/20 (90,0%)** | 9/11 (81,8%) | **9/9 (100%)** | **0** | **0** | **0,114 m** (SK RMSE) |
| `seeds 2500–2519` (20 ep, `eval_offline_policy.py`) | **19/20 (95,0%)** | — | — | **0** | **0** | **0,075 m** (tail RMSE) |
| **Total 80 Episode Unseen (`DR=True`)** | **73/80 (91,3%)** | — | **16/16 (100%)**\* | **0/80 (0%)** | **2/80 (2,5%)** | **< 0,12 m** |
| **Bonus Stress Test (`300–309`, 8 ikan)** | **8/10 (80,0%)** | 6/7 (85,7%) | 2/3 (66,7%) | **0** | 2 | 0,107 m (final err) |

*\*Breakdown `pipe_gap` tercatat eksplisit pada 60 episode (`200–239` dan `3000–3019`): seluruh 16 skenario celah pipa berhasil 100% tanpa tabrakan.*

![Perbandingan Cross-Eval RL](rl_cross_eval_comparison.png)

---

## 3. Verifikasi Live Gazebo Harmonic (Sim-to-Sim Transfer — Skenario E3)

Model [`inspect_policy.onnx`](../../../ros2_ws/src/auv_autonomy/models/inspect_policy.onnx) diuji **langsung secara *live* di Gazebo Harmonic** (`oil_rig.sdf` + BlueROV2 Heavy 8 *thrusters* + `ekf_fusion_node` + `thruster_allocator_node` + `sensor_processor_node` 40-dim + gelombang & arus Laut Jawa `java_sea_west_monsoon` + 7 spesies *marine life*):

```bash
ros2 launch auv_gazebo full_simulation.launch.py \
  headless:=true camera_preview:=false controller:=rl \
  rl_model:=inspect_policy.onnx scenario:=E3 \
  offshore_physics:=true marine_life:=true
```

| Metrik Live Gazebo Harmonic (E3 — Target `(1.5, 0.0, -6.0)`) | Hasil Terukur | Target / Referensi |
| :--- | :---: | :---: |
| **Sampel Telemetri Direkam** ([`gazebo_sim2sim_e3.csv`](gazebo_sim2sim_e3.csv)) | **480 sampel** (`9,58 s` sim time, `40-dim` finite 100%) | 50 Hz `/odom/filtered` & `/rl/observation` |
| **Jarak Awal → Akhir** | `1,645 m` → **`0,128 m`** (`min = 0,078 m`) | Konvergen mulus ke target |
| **Settling Time (`< 0,15 m`)** | **`1,68 detik`** | Cepat & bebas *overshoot* ekstrem |
| **Station-Keeping RMSE (5 detik terakhir di Gazebo E3)** | **`0,126 m`** | `< 0,15 m` (**PASS**) |
| **Sim-to-Sim Transfer Gap (`|Gazebo E3 - Offline 3000–3019|`)** | **`0,012 m` (1,2 cm)** | `0,126 m` vs `0,114 m` |
| **Puncak Wrench (`/cmd_wrench`)** | `Fx=76,95 N`, `Fy=77,68 N`, `Fz=99,44 N`, `Tz=21,33 N·m` | Stabil tanpa NaN / divergensi |
| **Jarak LiDAR Terdekat (`min_lidar`)** | `6,44 m` | Aman (0 tabrakan) |

### Rekaman Live Demo Gazebo Harmonic — Multi-Waypoint Third-Person + POV (GIF Terkompresi 1,59 MB)

Misi 3-waypoint (`TRANSIT WP1` → `INSPECT WP2` → `CRACK_03 LOCK + 5,0 s STATION_KEEP`) di skenario **E3** (gelombang Laut Jawa + 7 spesies marine life) dengan spawn jauh di air terbuka `(-20.5, -11.5, -8.0)`:
- `TRANSIT WP1` tercapai di `t = 1,62 s` (`dist = 0,335 m`) → `INSPECT WP2` di `t = 3,26 s` (`dist = 0,339 m`) → **`STATION_KEEP 5,0 s` tuntas di `t = 8,94 s` dengan error `0,01–0,02 m`** (`mission_done = True`).
- Panel kiri menampilkan **kamera *third-person* live** (badan BlueROV2 Heavy terlihat jelas berenang naik mendekati kaki *oil rig* & retakan `Crack_03`), panel kanan menampilkan **POV `/cam/rgb`**, **Radar LiDAR 360°**, dan **grafik error 3D real-time**.

![Demo Live Gazebo Harmonic SAC 2.0M ONNX (E3)](gazebo_rl_live_demo.gif)

![Verifikasi Sim-to-Sim Live Gazebo E3](gazebo_sim2sim_live.png)

> **Catatan teknis yang turut diperbaiki:** `ros2_ws/src/auv_autonomy/setup.py` diperbarui agar meng-install seluruh `models/*.onnx` (sebelumnya hanya `inspect_policy_s202*.onnx`), default `rl_policy_node.py` diarahkan ke `inspect_policy.onnx`, dan argumen `rl_model:=<nama.onnx>` ditambahkan di `full_simulation.launch.py` untuk memudahkan perbandingan E4 (`inspect_policy.onnx` vs `inspect_policy_nodr.onnx`) dan PPO.
