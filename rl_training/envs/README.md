# `rl_training/envs` — PIC: Anggota 5

## Tugas Utama (T2.5)
1. Implementasi dinamika Fossen 6-DOF ($M\dot{\nu} + C(\nu)\nu + D(\nu)\nu + g(\eta) = \tau$) di `submerged_inspect_env.py` dengan memuat parameter dari `contracts/hydrodynamics_params.yaml`.
2. Implementasi *raycasting* pilar 3D ($3\text{ elevation} \times 5\text{ azimuth} = 15$ sektor) dan *Domain Randomization* (arus lateral acak $0\text{--}0.6\text{ m/s}$, variasi *drag*, *sensor noise*).
3. Verifikasi dengan `stable_baselines3.common.env_checker.check_env()` dan benchmark kecepatan $> 1000$ FPS.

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

