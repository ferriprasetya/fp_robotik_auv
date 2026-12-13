# `evaluation/` — Evaluasi Kuantitatif & Visualisasi (PIC: Anggota 8)

Paket evaluasi otomatis untuk menghitung seluruh **6 metrik validasi wajib** ([README.md](../README.md) & [TRAINING_PLAN.md](../TRAINING_PLAN.md)) serta konfigurasi visualisasi RViz2 untuk demo *split-screen*.

## Struktur Folder
* `config/oil_rig_defect_ground_truth.json` — Koordinat *ground truth* 3D (`world` frame) untuk 15 retakan `Crack_01..15` yang diekstrak langsung dari `ros2_ws/src/auv_gazebo/models/oil_rig/rig.obj`.
* `scripts/evaluate_bag.py` — Skrip evaluasi otomatis ROS 2 bag (`.db3` / `.mcap`) dan JSON telemetry untuk 6 metrik + generator grafik & tabel agregasi `mean ± std` E1–E4.
* `scripts/eval_offline_policy.py` — Evaluator *offline* model `.onnx` / `.zip` pada `SubmergedInspectEnv` untuk baseline **Metrik #6 (Sim-to-Sim Transfer Gap)**.
* `scripts/record_experiment_bag.sh` — Helper perekaman `ros2 bag record` terstandarisasi untuk matriks eksperimen **E1–E4** (10 trials × SAC, PPO, PID+APF, SAC No-DR).
* `rviz/inspection_monitor.rviz` — Konfigurasi RViz2 lengkap (BlueROV2 Heavy, TF, `/odom/filtered`, `/target_pose`, `/scan`, `/lidar/points`, `/sonar`, `/mission/markers`, dan `/cam/rgb`).
* `tests/test_evaluate_bag.py` — Unit & integration test (pytest) untuk seluruh 6 metrik, CLI single-bag, batch aggregation, ground truth, dan konfigurasi RViz2.
* `results/` — Output hasil evaluasi (`metrics.json`, `summary.csv`, `experiment_matrix_summary.md`, dan grafik PNG).

---

## Cara Penggunaan

### 1. Rekam ROS 2 Bag Eksperimen (E1–E4)
```bash
# Format: record_experiment_bag.sh <E1|E2|E3|E4> <sac|ppo|pid|sac_nodr> <trial:01..10> [duration_sec]
./evaluation/scripts/record_experiment_bag.sh E2 sac 01 120
```

### 2. Evaluasi 1 Trial Bag (+ Grafik 3D & 6 Metrik)
```bash
source /opt/ros/<distro>/setup.bash
source ros2_ws/install/setup.bash

python3 evaluation/scripts/evaluate_bag.py \
  --bag evaluation/bags/E2/sac/trial_01 \
  --world oil_rig \
  --offline-metrics evaluation/results/worker6_nodr_offline_metrics.json \
  --output-dir evaluation/results/E2_sac_trial_01
```

### 3. Agregasi Matriks Eksperimen E1–E4 (10 Trials × Kontroler)
```bash
python3 evaluation/scripts/evaluate_bag.py \
  --bags-dir evaluation/bags \
  --world oil_rig \
  --output-dir evaluation/results/matrix
```
Output otomatis: `all_trials_metrics.csv`, `experiment_matrix_summary.json`, dan `experiment_matrix_summary.md`.

### 4. Evaluasi Offline Policy (Baseline Sim-to-Sim Gap)
```bash
rl_training/.venv/bin/python evaluation/scripts/eval_offline_policy.py \
  --model ros2_ws/src/auv_autonomy/models/inspect_policy_nodr.onnx \
  --config rl_training/training/configs/v2_nodr.yaml \
  --output evaluation/results/worker6_nodr_offline_metrics.json
```

### 5. Jalankan Visualisasi RViz2
```bash
rviz2 -d evaluation/rviz/inspection_monitor.rviz
```

### 6. Jalankan Unit Tests
```bash
pytest -v evaluation/tests/test_evaluate_bag.py
```
