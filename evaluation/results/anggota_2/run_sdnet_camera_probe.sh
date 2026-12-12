#!/usr/bin/env bash
set -e
source /opt/ros/jazzy/setup.bash
source install/setup.bash
setsid ros2 launch auv_gazebo simulation.launch.py scenario:=E1 headless:=true trial_id:=sdnet_texture_check > /tmp/anggota2_sdnet_camera.log 2>&1 &
sim_pid=$!
cleanup() {
  kill -INT -- "-$sim_pid" 2>/dev/null || true
  sleep 1
  kill -TERM -- "-$sim_pid" 2>/dev/null || true
  wait "$sim_pid" 2>/dev/null || true
}
trap cleanup EXIT
ready=0
for _ in $(seq 1 90); do
  if ros2 topic list 2>/dev/null | grep -q '^/cam/rgb$'; then
    ready=1
    break
  fi
  sleep 1
done
if [ "$ready" -ne 1 ]; then
  cat /tmp/anggota2_sdnet_camera.log
  exit 2
fi
ros2 run auv_gazebo measure_sensor_rates.py --duration 15 \
  --output ../evaluation/results/anggota_2/sensor_rates_sdnet.json \
  --camera-output ../evaluation/results/anggota_2/camera_sdnet_pier.png
