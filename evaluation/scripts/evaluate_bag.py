"""Automated ROS 2 Bag Evaluation Script (PIC: Anggota 8).

Computes the 6 quantitative metrics from ros2 bag recordings:
1. Trajectory & Station-Keeping RMSE (m)
2. Disturbance Rejection Settling Time (s) & Control Loop Latency (ms)
3. Defect Detection Accuracy / Recall (%)
4. Obstacle Clearance & Collision Rate (%)
5. Control Effort / Energy Proxy (sum of squared thrust over 8 thrusters)
6. Sim-to-Sim Transfer Gap (Fossen env vs Gazebo Harmonic)
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate AUV inspection ros2 bag')
    parser.add_argument('--bag', type=str, required=True, help='Path to ros2 bag directory')
    args = parser.parse_args()
    print(f'TODO (Anggota 8): Parse ros2 bag at {args.bag} and generate metrics/plots.')


if __name__ == '__main__':
    main()

