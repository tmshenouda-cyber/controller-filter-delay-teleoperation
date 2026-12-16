#!/bin/bash
# ./e4.sh            rehearse on a mock UR5e (starts the mock driver and SO-101 reader)
# ./e4.sh live       real robot: start the UR driver and External Control yourself first
cd "$(dirname "$0")"
source /opt/ros/jazzy/setup.bash; source ~/teleop_ws/install/setup.bash
driver=$(pgrep -f 'ros2_control_node' | head -1)
if [ -n "$driver" ]; then      # use the same ROS network as the running driver
  unset ROS_DOMAIN_ID ROS_AUTOMATIC_DISCOVERY_RANGE
  while IFS= read -r kv; do export "$kv"; done < <(tr '\0' '\n' </proc/$driver/environ | grep -E '^ROS_(DOMAIN_ID|AUTOMATIC_DISCOVERY_RANGE)=')
fi
started=()
cleanup() { for p in "${started[@]}"; do kill -TERM -- -"$p" 2>/dev/null; done; }
trap cleanup EXIT
start() { setsid "$@" >"/tmp/e4_$1_$$.log" 2>&1 & started+=($!); }
if [ "$1" = live ]; then
  [ -n "$driver" ] || { echo 'Start the UR driver first.'; exit 1; }
  mode=--live
else
  mode=--rehearse
  if [ -z "$driver" ]; then
    export ROS_DOMAIN_ID=42 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
    start ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur5e robot_ip:=0.0.0.0 use_mock_hardware:=true launch_rviz:=true
    echo 'starting mock UR5e...'; sleep 8
  fi
fi
pgrep -f 'lib/so101_ur5e_teleop/so101_leader_publisher' >/dev/null || { start ros2 run so101_ur5e_teleop so101_leader_publisher; sleep 3; }
python3 e4_envelope.py $mode "${@:2}"
