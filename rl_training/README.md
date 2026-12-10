# `rl_training/` — Sub-tim 3 (Anggota 5 & Anggota 6)

* **`envs/` (PIC: Anggota 5):** Implementasi `SubmergedInspectEnv` (Fossen 6-DOF Python/NumPy + 3D raycasting + Domain Randomization).
* **`training/` (PIC: Anggota 6):** Skrip training SAC/PPO, konfigurasi hyperparameter & bobot reward (`configs/default_config.yaml`), ablation study, dan export ke `.onnx`.

Agar Anggota 5 dan Anggota 6 tidak saling konflik saat paralel:
* Anggota 5 mengekspos bobot reward (`reward_weights`) dan opsi `enable_dr` sebagai argumen konstruktor `SubmergedInspectEnv(config=...)`.
* Anggota 6 cukup mengubah `training/configs/*.yaml` dan skrip di `training/` tanpa mengedit file fisika di `envs/`.

