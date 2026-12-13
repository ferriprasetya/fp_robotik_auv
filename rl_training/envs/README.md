# `rl_training/envs` — PIC: Anggota 5

## Tugas Utama (T2.5 & Fase 0 Locked Env)
1. Implementasi dinamika Fossen 6-DOF ($M\dot{\nu} + C(\nu)\nu + D(\nu)\nu + g(\eta) = \tau$) di `submerged_inspect_env.py` dengan memuat parameter dari `contracts/hydrodynamics_params.yaml` dan profil Laut Jawa dari `contracts/java_sea_env_profile.json`.
2. Mendukung dua mode world:
   * **Locked v2 (`world_mode="oil_rig"`, default untuk Training Paralel):** $O_t \in \mathbb{R}^{40}$ (target relatif, heading error, vel/yaw rate, 15 sektor sonar depan `6.0 m`, **16 sektor LiDAR 360° `12.0 m`**), geometri multi-pipa *oil rig* (8 kaki miring, *horizontal framing*, *X-bracing*, *conductor bay* 3×6), 7 spesies *marine life*, dan gelombang/arus Laut Jawa.
   * **Legacy v1 (`world_mode="submerged_pier"`, `enable_lidar=False`):** $O_t \in \mathbb{R}^{24}$ dengan pilar tunggal dan 15 sektor sonar ($3\text{ elevation} \times 5\text{ azimuth}$).
3. Verifikasi dengan `stable_baselines3.common.env_checker.check_env()` dan benchmark kecepatan.

> **Status Fase 0: LOCKED.** Jangan mengubah fisika, observasi, atau reward default di `submerged_inspect_env.py` selama Training RL Paralel berlangsung agar hasil antar-worker tetap sebanding.

## Penggunaan

Jalankan dari `rl_training/`. Konstruktor menerima `reward_weights` dan
`enable_dr` langsung atau melalui `config`. Argumen langsung diutamakan.

```python
from envs import SubmergedInspectEnv

env = SubmergedInspectEnv(enable_dr=True)
observation, info = env.reset(seed=42)
```

Parameter dinamika dan skala aksi dibaca dari kontrak hidrodinamika. Sonar
menggunakan satu sinar per sektor dengan urutan elevasi lalu azimut, dari
sudut terendah ke tertinggi. Jarak dibagi jangkauan maksimum sonar, dan
sektor tanpa pantulan bernilai 1. Galat posisi disajikan dalam meter di
`base_link` dan dibatasi ke ±jangkauan sonar.

Saat DR aktif, setiap episode mengacak arus dunia ke arah +Y pada
0–0,6 m/s dan mengalikan tiap koefisien drag dengan faktor 0,8–1,2.
Noise pengukuran memakai distribusi Gaussian. Saat DR nonaktif, arus
bawaan nol, koefisien drag kembali ke nilai nominal, dan noise dimatikan.
Gunakan `env.reset(seed=42, options={'current_speed': 0.5})` untuk
membandingkan kedua mode pada arus tetap yang sama.

Misi offline menggunakan satu putaran waypoint dengan variasi kedalaman
di sekeliling pilar. Station-keeping dimulai di waypoint terakhir dan
berhasil setelah galat posisi di bawah 0,15 m selama lima detik berturut-turut.
`info` memuat fase misi, indeks waypoint, galat posisi, waktu station-keeping,
kecepatan arus, status tabrakan, dan status keberhasilan.

## Verifikasi T2.5

```bash
python - <<'PY'
from time import perf_counter

import numpy as np
from stable_baselines3.common.env_checker import check_env

from envs import SubmergedInspectEnv

actions = np.random.default_rng(42).uniform(-1, 1, (10_000, 4)).astype(np.float32)
for enable_dr in (False, True):
    env = SubmergedInspectEnv(enable_dr=enable_dr)
    check_env(env)
    env.reset(seed=42)
    start = perf_counter()
    for action in actions:
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            env.reset()
    fps = len(actions) / (perf_counter() - start)
    print(f'DR={enable_dr}: {fps:.0f} FPS')
    assert fps > 1000
PY
```

