#!/usr/bin/env bash
set -e
source /opt/ros/jazzy/setup.bash
source install/setup.bash
setsid ros2 launch auv_gazebo simulation.launch.py scenario:=E1 headless:=true > /tmp/anggota2_probe_sim.log 2>&1 &
sim_pid=$!
cleanup() {
  kill -INT -- "-$sim_pid" 2>/dev/null || true
  wait "$sim_pid" 2>/dev/null || true
  kill -TERM -- "-$sim_pid" 2>/dev/null || true
}
trap cleanup EXIT
ready=0
for _ in $(seq 1 90); do
  if ros2 topic list 2>/dev/null | grep -q '^/dvl/vel$'; then
    ready=1
    break
  fi
  sleep 1
done
if [ "$ready" -ne 1 ]; then
  cat /tmp/anggota2_probe_sim.log
  exit 2
fi
ros2 run auv_gazebo thruster_channel_probe.py --duration 2 --thrust 2.0 --output ../evaluation/results/anggota_2/thruster_channel_responses.csv
