# Separating Controller and Filter Delay in Teleoperation of Industrial Manipulators from Low-Cost Leader Arms

Code for the paper: teleoperation of a UR5e from an SO-101
leader arm, and the experiments reported in the paper.

## Scope
End-effector **position** only; orientation is not retargeted. Code for the
Robotiq 2F-85 gripper is included but **was not evaluated** in the paper.

## Requirements
- Ubuntu 24.04, ROS 2 Jazzy (paper: `ur_robot_driver` 3.8.0, `ros2_controllers` 4.40.1)
- UR5e with the External Control URCap (or mock hardware for rehearsal)
- SO-101 leader arm (not needed for Study 1)

## Install
```bash
git clone https://github.com/tmshenouda-cyber/controller-filter-delay-teleoperation.git ~/teleop_ws
cd ~/teleop_ws
source /opt/ros/jazzy/setup.bash
sudo rosdep init   # first time only
rosdep update
rosdep install --from-paths src --ignore-src -r -y
pip install --user --break-system-packages feetech-servo-sdk==1.0.0
colcon build --symlink-install
source install/setup.bash
```
Use the system Python (3.12), not a conda environment. `e4.sh` assumes the
workspace is at `~/teleop_ws`. Add yourself to the `dialout` group for the
serial port, then log out and in.

## Models
| Model | Source |
|---|---|
| SO-101 leader URDF and meshes | `src/so101_ur5e_teleop/urdf/` (from TheRobotStudio SO-ARM100) |
| Robotiq 2F-85 (display only) | `urdf/robotiq_2f85_on_tool0.urdf.xacro`, uses `robotiq_description` |
| UR5e | `ur_description` (apt). Kinematics used for control: DH table in `config/IK.py` |

## Hardware setup
Calibrate **your** leader before using it; servo zero offsets and signs differ
between arms (`ros2 run so101_ur5e_teleop leader_calibrate`, then edit
`so101_leader_publisher.py`). Pass `leader_port:=/dev/serial/by-id/...` to the launch
files; the default is `/dev/ttyACM0`.

```bash
ros2 launch so101_ur5e_teleop sim.launch.py                          # mock UR5e
ros2 launch so101_ur5e_teleop teleop.launch.py robot_ip:=<robot-ip>  # real UR5e
```
Add `use_gripper:=false` on the real robot if there is no 2F-85.

The mock UR5e starts fully extended (singular), so the bridge will not move it
until you run, in a second terminal:
```bash
ros2 run so101_ur5e_teleop goto_start
ros2 service call /so101_ur5e_teleop_bridge/retare std_srvs/srv/Trigger
```
Without a leader, add `use_leader_hardware:=false` to the mock launch and run
`ros2 run so101_ur5e_teleop fake_leader`.

## Figures
The result figures from the paper are in [`figures/`](figures/).

## Reproducing the figures and statistics from the recorded data
The recorded data (about 700 MB) is attached to the
[v1.0-revision release](https://github.com/tmshenouda-cyber/controller-filter-delay-teleoperation/releases/tag/v1.0-revision).
Download it into the repository root and extract it, which fills `experiments/`:
`tar -xzf so101-ur5e-teleop-data.tar.gz`
```bash
cd ~/teleop_ws/experiments
python3 analyze_e1.py          # Study 1 benchmark, Tables 2 and 3
python3 analyze_e2.py > data_wrist_1/e2_stats.txt
python3 analyze_e3.py > data_e3/e3_stats.txt
python3 analyze_e1b.py         # command-rate sweep
python3 analyze_horizon.py
python3 analyze_e4_sine.py
python3 paper_figs.py          # writes figs/paper_final/
```

| File in `figs/paper_final/` | Content | Data |
|---|---|---|
| `e1_traces`, `e1_summary`, `e1_psd` | controller x prefilter benchmark | `data/` |
| `e1b_command_rate`, `horizon` | command rate, goal horizon | `data_wrist_1/` |
| `e2_delay` | filter settings | `data_wrist_1/` |
| `e3_sensitivity` | retargeting parameters | `data_e3/` |
| `e4_sine_trace`, `e4_sine_saturation` | hand-driven runs, near-singular reach | `data_e4_sine*/`, `data_sing/` |
| `e4_controllers` | controller comparison, operator in loop | `data_e4_sine*/` |

## Repeating the experiments on a robot
**These move the arm and there is no collision checking.** Clear the workspace,
keep the e-stop in reach, and do the dry run or mock rehearsal first. Start the
UR driver and External Control yourself:
```bash
ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur5e robot_ip:=<robot-ip>
```

Study 1 (dry run by default; add `--live` to move). `pose.json` is the paper's
start pose; `--home --live` moves there.
```bash
python3 joint_experiments.py e1          # benchmark
python3 joint_experiments.py e2          # filter settings and bandwidth
python3 joint_experiments.py e2kp        # tracking gain
python3 joint_experiments.py e1d         # command rate 20-500 Hz
python3 joint_experiments.py horizon     # goal horizon
```
The paper swept the shoulder lift in the first repeat only, after joint-torque
warnings (C174) under the unfiltered trajectory controller. See
`--rest-shoulder`. Sweeps other than `e1` report wrist 1 only.

Study 2
```bash
# hand-driven sinusoids: repeat for --axis forward, side, vertical
./e4.sh live --sine 0.25,0.5,1 --axis forward --repeats 4
# controller comparison
./e4.sh live --sine 0.5 --axis forward --repeats 4 --pipeline position --out data_e4_sine_position
./e4.sh live --sine 0.5 --axis forward --repeats 4 --pipeline position-integrated --out data_e4_sine_position_integrated
./e4.sh live --sine 0.5 --axis forward --repeats 4 --pipeline forward-position --out data_e4_sine_forward_position_final
# parameter sensitivity and near-singular reach (scripted, no leader)
python3 e3_sensitivity.py --live
python3 sing_reach.py --live near
python3 sing_reach.py --live past
```
Without `--live`, `./e4.sh` rehearses on a mock UR5e.

## Tests
```bash
cd ~/teleop_ws/src/so101_ur5e_teleop
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /usr/bin/python3 -m pytest test/ -q   # ROS sourced
```

## License
Apache-2.0 (see `LICENSE`).
