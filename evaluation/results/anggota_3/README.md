# PPO Worker 5 — Anggota 3

[Kaggle v3](https://www.kaggle.com/code/naufaliadl/auv-worker-5-ppo-gpu-seeds-42-and-101?scriptVersionId=382245332) selesai dalam 5.555,5 detik. Kedua run memakai v2_main, DR aktif, 8 environment dan target 2 juta langkah per seed. PPO memakai CUDA Tesla T4 sebagai pengganti CPU sesuai keputusan pemilik eksperimen.

| Seed | Langkah best_model | Reward rata-rata terbaik | Sukses saat terpilih tanpa DR | Uji lokal DR | RMSE posisi saat STATION_KEEP |
|---|---:|---:|---:|---:|---:|
| 42 | 1.280.000 | 797,14 | 5/5 | 18/20 | 0,073 m |
| 101 | 1.800.000 | 925,61 | 4/5 | 19/20 | 0,082 m |

![Evaluasi berkala dari evaluations.npz](ppo_eval.png)

Kaggle memilih checkpoint berdasarkan reward rata-rata tertinggi dari 100 evaluasi per seed. Evaluasi terakhir pada langkah 2 juta menghasilkan 5/5 untuk masing-masing seed. Setiap titik hanya mencakup lima episode.

## Uji tambahan dengan DR

Kedua best_model diuji dengan aksi deterministik pada seed skenario 3000–3019 yang sama. RMSE dihitung dari akar jumlah kuadrat jarak 3D ke target dibagi jumlah sampel fase STATION_KEEP, dengan pembagian dilakukan sebelum akar. Episode yang tidak mencapai fase ini tetap masuk hitungan keberhasilan. Lihat [data tiap episode](ppo_dr.csv).

Semua kegagalan terjadi pada pipe_gap. Seed 42 mengalami tabrakan struktur pada 3012 dan 3015. Seed 101 mengalami tabrakan ikan pada 3017. Prioritaskan pengujian celah pipa saat evaluasi silang. Selisih keberhasilan hanya satu episode. Hasil ini terbatas pada simulator Python dan belum memvalidasi Gazebo.

## Reproduksi dan serah terima

Ekstrak worker5_ppo.zip dari Output Kaggle ke rl_training/checkpoints/kaggle_v3/ lalu jalankan `python rl_training/check_worker5.py` dari root proyek. Gunakan Stable-Baselines3 2.6.0 dan Gymnasium 1.1.1. Kaggle memakai Python 3.13 dan NumPy 2.1.3. Untuk inferensi lokal Python 3.12 dan NumPy 1.26.4, load_policy menggunakan ruang observasi dan aksi dari environment serta mengabaikan state training yang tidak kompatibel. Bobot asli tetap utuh.

Anggota 6 perlu membandingkan kedua checkpoint dengan SAC pada skenario yang sama, memilih PPO dan memverifikasi ekspor inspect_policy_ppo.onnx. Jangan masukkan ZIP atau logs ke Git.
