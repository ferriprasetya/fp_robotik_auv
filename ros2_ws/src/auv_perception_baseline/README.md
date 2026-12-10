# `auv_perception_baseline` — PIC: Anggota 4

## Tugas Utama (T2.4)
1. **`defect_detector_node`**: Deteksi *concrete cracks*, *steel corrosion*, dan *marine biofouling* berbasis OpenCV / *lightweight* CNN dari `/cam/rgb` + jarak *stand-off* `/sonar` + `/odom/filtered` $\rightarrow$ `/inspect_surface` (`auv_interfaces/msg/DefectDetection`).
2. **`baseline_pid_node`**: Kontroler **6-DOF PID + Artificial Potential Field (APF)** untuk navigasi *3D waypoints* dan *obstacle avoidance* sebagai pembanding melawan agen Deep RL ($\rightarrow$ `/cmd_wrench`).

## Definition of Done
* Detektor mengenali retakan/korosi dari `/cam/rgb` dan mencatat koordinat 3D.
* Baseline 6-DOF PID mampu mengikuti *waypoints* inspeksi di Gazebo.

