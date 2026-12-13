# Pitch deck ITS

Gunakan [Pitch Deck ITS Gazebo Retakan](Pitch_Deck_ITS_Gazebo_Retakan.pptx) untuk presentasi. Deck terdiri dari 10 slide dan memuat catatan presenter beserta sumber.

| Slide | Materi |
| --- | --- |
| 1–3 | Konteks inspeksi, masalah, dan kapabilitas BlueROV2 |
| 4–6 | Arsitektur ROS 2, simulasi Laut Jawa, dan alur pelatihan RL |
| 7–8 | Retakan pada oil rig dan rancangan eksperimen E1–E4 |
| 9–10 | Hasil evaluasi offline, demo, pembagian tim, dan roadmap |

Slide 3 memakai render chassis, thruster T200, dan baling-baling dari [mesh proyek](../ros2_ws/src/auv_description/meshes/bluerov2_heavy), dengan posisi mengikuti [model SDF](../ros2_ws/src/auv_description/urdf/bluerov2_heavy.sdf). Kredit mesh tercantum dalam [lisensi dan notice aset](../ros2_ws/src/auv_description/meshes/licenses).

Slide 9 menyematkan cuplikan 32 detik dari Gazebo Sim. [Video demo MP4](Demo_AUV_Gazebo_Retakan.mp4) juga bisa diputar terpisah. Jalankan slide dalam mode presentasi dan klik gambar demo untuk memutarnya. Demo menampilkan simulasi PID + APF. [Ground truth oil rig](../evaluation/config/oil_rig_defect_ground_truth.json) berisi 15 anotasi, seluruhnya berkelas `crack`. Tulisan `CORROSION` pada HUD adalah keluaran backend CIELAB dalam rekaman. Angka SAC dan PPO berasal dari evaluasi offline di simulator Fossen. Skor tersebut belum menjadi hasil perbandingan ketiga kontroler di Gazebo.

Lihat [Quickstart proyek](../README.md#8-quickstart) untuk build workspace dan menjalankan simulasi.
