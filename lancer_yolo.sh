#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

docker run -it --rm \
  --network host \
  --ipc host \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e YOLO_CONFIG_DIR=/tmp/ultralytics \
  -e ROS_DOMAIN_ID=0 \
  -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
  -v "$(pwd)/ros2_ws:/ros2_ws" \
  -v "$(pwd)/bags:/bags" \
  -v "$(pwd)/resultats:/resultats" \
  -v "$(pwd)/outils:/outils" \
  bachelor-yolo \
  bash -c 'source /opt/ros/humble/setup.bash; \
           [ -f /ros2_ws/install/setup.bash ] && source /ros2_ws/install/setup.bash; \
           cd /ros2_ws; exec bash'
