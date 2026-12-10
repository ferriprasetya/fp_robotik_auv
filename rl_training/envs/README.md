# `rl_training/envs` — PIC: Anggota 5

## Tugas Utama (T2.5)
1. Implementasi dinamika Fossen 6-DOF ($M\dot{\nu} + C(\nu)\nu + D(\nu)\nu + g(\eta) = \tau$) di `submerged_inspect_env.py` dengan memuat parameter dari `contracts/hydrodynamics_params.yaml`.
2. Implementasi *raycasting* pilar 3D ($3\text{ elevation} \times 5\text{ azimuth} = 15$ sektor) dan *Domain Randomization* (arus lateral acak $0\text{--}0.6\text{ m/s}$, variasi *drag*, *sensor noise*).
3. Verifikasi dengan `stable_baselines3.common.env_checker.check_env()` dan benchmark kecepatan $> 1000$ FPS.

