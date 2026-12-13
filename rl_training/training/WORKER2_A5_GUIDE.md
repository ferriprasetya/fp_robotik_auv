# Panduan Training Lokal — RL Worker 2 (Anggota 5: Main SAC Seed `101`)

Panduan ini disusun khusus untuk menjalankan tugas **Anggota 5 (RL Worker 2)** di laptop lokal sesuai [TRAINING_PLAN.md](../../TRAINING_PLAN.md).

## Ringkasan Tugas Anggota 5
* **Fase 0 (`SubmergedInspectEnv`):** Sudah **DONE & LOCKED** (Oil Rig multi-pipa, LiDAR 360° $O_t \in \mathbb{R}^{40}$, 7 spesies marine life, gelombang Laut Jawa). **Jangan mengubah file di `rl_training/envs/`** agar hasil tetap konsisten dengan Worker 1 (Seed `42`) dan Worker 7 (Seed `202`).
* **RL Worker 2 (Main Policy — Seed 2):**
  * Algoritma: **SAC**
  * Config: `rl_training/training/configs/v2_main.yaml`
  * Seed: `101`
  * Domain Randomization: `--dr` (`enable_dr: true`)
  * Target timesteps: `1,200,000`
  * Output utama:
    * `rl_training/checkpoints/inspect_policy_v2_main_sac_dr1_s101/best_model.zip` *(upload ke Google Drive tim, jangan commit ke Git)*
    * `ros2_ws/src/auv_autonomy/models/inspect_policy_s101.onnx` *(commit ke Git)*
    * Ringkasan evaluasi 30 episode deterministik (`seed 1000..1029`, `--no-dr`) di `TRAINING_PLAN.md`.

---

## 1. Persiapan Repository & Branch

```bash
git fetch origin
git checkout feat/a5-worker2-sac-s101
git pull origin feat/a5-worker2-sac-s101
```

## 2. Setup Python Virtual Environment (Hanya Sekali)

Pastikan Python `3.10`–`3.12` terpasang:

```bash
cd rl_training
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Catatan GPU NVIDIA (CUDA):** Jika laptop memiliki GPU NVIDIA, pastikan PyTorch terpasang dengan dukungan CUDA. Cek dengan:
> ```bash
> python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
> ```
> Jika `CUDA: False` padahal ada GPU NVIDIA, install ulang `torch` sesuai versi CUDA di https://pytorch.org/get-started/locally/.

---

## 3. Cara Menjalankan Training

### Opsi A — Satu Perintah Otomatis (Direkomendasikan)
Skrip `run_worker2_a5.sh` menjalankan cek hardware/env → training SAC Seed `101` → evaluasi 30 episode deterministik → export & verifikasi `inspect_policy_s101.onnx`:

```bash
bash rl_training/training/run_worker2_a5.sh
```

Jika ingin menyesuaikan jumlah env atau device (mis. laptop CPU-only atau RAM terbatas):
```bash
# Laptop dengan GPU RTX/GTX (default, paling cepat):
bash rl_training/training/run_worker2_a5.sh --device cuda --n-envs 4

# Laptop tanpa GPU (CPU-only, sesuaikan --n-envs dengan jumlah core fisik):
bash rl_training/training/run_worker2_a5.sh --device cpu --n-envs 4
```

### Opsi B — Perintah Manual Langkah-demi-Langkah
```bash
cd rl_training
source .venv/bin/activate

# 1) Training Worker 2 (SAC Seed 101, --dr)
python training/train.py \
  --config training/configs/v2_main.yaml \
  --algo sac --seed 101 --dr --n-envs 4

# 2) Evaluasi 30 episode deterministik (oil_rig, --no-dr, seed 1000..1029)
python training/eval_worker.py \
  --model checkpoints/inspect_policy_v2_main_sac_dr1_s101/best_model.zip \
  --algo sac --episodes 30 --seed-start 1000 --no-dr \
  --output-json checkpoints/inspect_policy_v2_main_sac_dr1_s101/eval_best_s101.json

python training/eval_worker.py \
  --model checkpoints/inspect_policy_v2_main_sac_dr1_s101/final_model.zip \
  --algo sac --episodes 30 --seed-start 1000 --no-dr \
  --output-json checkpoints/inspect_policy_v2_main_sac_dr1_s101/eval_final_s101.json

# 3) Export ONNX + verifikasi [Verify] OK
python training/export_onnx.py \
  --model checkpoints/inspect_policy_v2_main_sac_dr1_s101/best_model.zip \
  --algo sac \
  --output ../ros2_ws/src/auv_autonomy/models/inspect_policy_s101.onnx
```

---

## 4. Monitoring Progres (TensorBoard)

Buka terminal baru saat training sedang berjalan:
```bash
cd rl_training
source .venv/bin/activate
tensorboard --logdir logs/tensorboard
```
Lalu buka `http://localhost:6006` di browser. Pantau:
* `eval/mean_reward` (target naik stabil)
* `rollout/ep_rew_mean`
* `train/ent_coef` & `train/critic_loss`

---

## 5. Cara Resume Jika Training Terhenti

Checkpoint otomatis tersimpan setiap ~50k steps di `rl_training/checkpoints/inspect_policy_v2_main_sac_dr1_s101/ckpt_*_steps.zip`. Untuk melanjutkan:

```bash
bash rl_training/training/run_worker2_a5.sh \
  --resume rl_training/checkpoints/inspect_policy_v2_main_sac_dr1_s101/ckpt_500000_steps.zip \
  --total-timesteps 700000
```
*(Sesuaikan `--total-timesteps` dengan sisa langkah yang diperlukan untuk mencapai total 1,2 juta steps.)*

Jika training sudah selesai dan hanya ingin menjalankan ulang evaluasi + export ONNX:
```bash
bash rl_training/training/run_worker2_a5.sh --skip-train
```

---

## 6. Setelah Training Selesai (Commit & Push)

1. **Perbarui `TRAINING_PLAN.md`** pada baris **RL Worker 2 (Anggota 5)**: ubah status `PENDING` → `DONE`, tautkan `inspect_policy_s101.onnx`, dan catat metrik `best_eval` serta hasil evaluasi 30 episode deterministik (`success`, `collision`, `timeout`, `success_rate_pct`).
2. **Upload file besar ke Google Drive tim** (JANGAN commit `.zip` atau `logs/`):
   * `rl_training/checkpoints/inspect_policy_v2_main_sac_dr1_s101/best_model.zip`
   * `rl_training/checkpoints/inspect_policy_v2_main_sac_dr1_s101/run_config.yaml`
   * `rl_training/checkpoints/inspect_policy_v2_main_sac_dr1_s101/eval_best_s101.json`
3. **Commit & push hanya `.onnx` dan `TRAINING_PLAN.md`:**
   ```bash
   git add ros2_ws/src/auv_autonomy/models/inspect_policy_s101.onnx TRAINING_PLAN.md
   git commit -m "feat(rl): record Worker 2 SAC seed 101 training results"
   git push origin feat/a5-worker2-sac-s101
   ```
   Lalu buat Pull Request ke `main`.

