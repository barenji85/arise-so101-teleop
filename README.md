# os101DT — SO-101 ROS 2 Teleoperation

**Repository:** [github.com/barenji85/arise-so101-teleop](https://github.com/barenji85/arise-so101-teleop)

ROS 2 package **`os101_teleop`** for keyboard teleoperation of a **LeRobot SO-101 follower** arm, with optional **camera publishing**, a **desktop control UI** (sliders, live camera, home pose, USB port selection, **saved motion programs** with teach-and-playback), and launch files for common workflows.

**Maintainer:** Ali Barenji  
**License:** [Apache-2.0](os101_teleop/LICENSE)  
**Version:** **0.2.4** — bump in [`os101_teleop/_version.py`](os101_teleop/os101_teleop/_version.py) and [`package.xml`](os101_teleop/package.xml); history in [CHANGELOG](os101_teleop/CHANGELOG.md).

## Contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Usage](#usage)
- [Nodes and executables](#nodes-and-executables)
- [Key parameters](#key-parameters)
- [ROS interfaces](#ros-interfaces-summary)
- [Teach & play programs](#teach--play-programs)
- [Troubleshooting](#troubleshooting)
- [Tests](#tests)
- [License](#license)
- [Versioning](#versioning)

---

## Versioning

- **Runtime:** `python3 -c "from os101_teleop._version import __version__; print(__version__)"` (after install).
- **ROS:** `ros2 pkg xml os101_teleop | grep version` (uses `package.xml`).
- **UI:** Window title and footer show `os101_teleop v…`.
- **Saved programs:** JSON may include `app_version` for traceability (ignored on load).

---

## Features

| Capability | Description |
|------------|-------------|
| **Keyboard teleop** | Joint increments at a fixed control rate; optional `pynput` when no TTY is available (e.g. under some launch setups). |
| **Graphical UI** | Tkinter panel: joint sliders, live `sensor_msgs/Image` preview, **OpenCV camera index** selector (with optional probe), **color follow**, home, USB **Apply / reconnect**. |
| **ROS integration** | Publishes `camera/image_raw` (`rgb8`), `teleop/joint_goals` / accepts `teleop/joint_targets` (`sensor_msgs/JointState`) for external tools. |
| **Runtime USB & camera** | Change `serial_port` or **`camera_index`** on `follower_keyboard` from the UI or `ros2 param set`; the node reconnects and reopens the OpenCV camera. |
| **Saved programs** | Record joint **waypoints** from the UI, **save/load JSON**, **Play** to replay poses over `teleop/joint_targets` with a configurable delay between steps. |

---

## Prerequisites

- **ROS 2** — Developed and tested with **Jazzy**; other distros that provide `rclpy`, `sensor_msgs`, `std_msgs`, and `launch_ros` may work with minor adjustments.
- **Python 3** (same interpreter ROS uses for `rclpy`).
- **LeRobot** with Feetech support: `pip install 'lerobot[feetech]'`.
- **Hardware** — SO-101 follower on USB (typically `/dev/ttyACM*` or `/dev/ttyUSB*`).
- **Calibration** — Run LeRobot calibration for your robot ID and port before first use.

Optional:

- **`pynput`** — Global keyboard capture when `keyboard_backend:=pynput`.
- **OpenCV (`opencv-python-headless`)** — For **color follow** in `follower_ui` and for the standalone `camera_cv_view` node. The embedded camera preview alone uses Pillow only.

---

## Repository layout

```text
os101DT/                    # colcon workspace root
├── os101_teleop/           # ROS 2 package (ament_python)
│   ├── os101_teleop/       # Python modules (_version.py, joints.py, nodes, UI)
│   ├── launch/             # *.launch.py
│   ├── package.xml
│   └── setup.py
├── build/                  # colcon output (generated)
├── install/                # colcon output — source install/setup.bash
└── log/
```

---

## Installation

### 1. System packages

Use your distro’s ROS 2 desktop or base install for **Jazzy** (or your target distro).

### 2. Python dependencies

```bash
python3 -m pip install --user 'lerobot[feetech]' numpy Pillow --break-system-packages
```

On **PEP 668**–managed systems, `--break-system-packages` or a **venv** may be required; align the interpreter with the one used by `ros2 run`.

### 3. Setuptools and `colcon`

If `colcon build` fails with `setup.py: error: option --uninstall not recognized` (or similar), pin setuptools:

```bash
python3 -m pip install --user 'setuptools>=69.0,<80' --break-system-packages
```

### 4. Build the workspace

```bash
cd /path/to/os101DT
source /opt/ros/jazzy/setup.bash
colcon build --packages-select os101_teleop
source install/setup.bash
```

Add `source …/install/setup.bash` to your shell profile or run it in every terminal before using this package.

### 5. USB permissions (Linux)

```bash
sudo usermod -aG dialout $USER
```

Log out and back in, then verify access to the serial device.

---

## Usage

### Teleop node (robot + keyboard + camera stream)

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 run os101_teleop follower_keyboard --ros-args -p serial_port:=/dev/ttyACM0
```

Default key map (case-insensitive): **W/S** shoulder lift, **A/D** pan, **R/F** elbow, **T/G** wrist flex, **Y/H** wrist roll, **O/L** gripper; **+/-** step size; **?** help; **q** quit.

### Control UI (sliders, camera, home, USB port)

Start **`follower_keyboard` first**, then:

```bash
ros2 run os101_teleop follower_ui
```

### Keyboard + UI together

```bash
ros2 launch os101_teleop follower_keyboard_ui.launch.py serial_port:=/dev/ttyACM0
```

### Standalone camera window (OpenCV)

```bash
ros2 run os101_teleop camera_cv_view
```

---

## Nodes and executables

| Executable | Purpose |
|------------|---------|
| `follower_keyboard` | Connects to the arm via LeRobot; keyboard control; publishes `camera/image_raw`, `teleop/*`. |
| `follower_ui` | Desktop UI; subscribes/publishes joint topics; optional embedded camera; sets `serial_port` on the teleop node. |
| `camera_cv_view` | Simple OpenCV subscriber for `camera/image_raw`. |

---

## Key parameters

### `follower_keyboard`

| Parameter | Default | Notes |
|-----------|---------|--------|
| `serial_port` | `/dev/ttyACM0` | Dynamic: UI or `ros2 param set` triggers reconnect. |
| `camera_index` | `0` | OpenCV device index (`0`, `1`, …). Dynamic: UI or `ros2 param set` triggers reconnect (with `serial_port`). |
| `robot_id` | `so101_follower` | Must match calibration. |
| `publish_camera` | `true` | Disable if no camera. |
| `keyboard_backend` | `auto` | `tty`, `pynput`, or `auto`. |
| `joint_targets_topic` | `teleop/joint_targets` | Incoming `JointState` targets. |
| `joint_goals_topic` | `teleop/joint_goals` | Outgoing feedback for UIs. |

### `follower_ui`

| Parameter | Default | Notes |
|-----------|---------|--------|
| `teleop_node_name` | `follower_keyboard` | Target for USB parameter client; use `ns/node` if namespaced. |
| `show_port_selector` | `true` | USB row in the UI. |
| `show_camera` | `true` | Embedded camera panel. |
| `show_camera_selector` | `true` | OpenCV **camera index** row (only if `show_camera` is true). |
| `camera_probe_max` | `8` | **Probe** tries indices `0` … `N-1` (requires OpenCV; can conflict if the teleop node already has the camera open). |
| `camera_topic` | `camera/image_raw` | |
| `home_*` | `0.0` | Per-joint home pose (degrees / gripper %). |
| `show_program_panel` | `true` | Show teach-and-playback section. |
| `program_step_delay_ms` | `800` | Default delay between waypoints during **Play** (overridable in the UI). |
| `show_color_follow_panel` | `true` | Color-follow UI under the camera (no effect if `show_camera` is false). |
| `color_follow_preset` | `blue` | Initial dropdown: `white`, `red`, `yellow`, `blue`, `green`, `orange`, `purple`, or `custom`. |
| `color_follow_min_area` | `400` | Ignore blobs smaller than this many mask pixels. |
| `color_follow_k_pan` / `k_lift` / `k_elbow` | `3.0` / `3.0` / `1.5` | Degrees per unit normalized image error (±1 = image half-width/height). |
| `color_follow_max_step_deg` | `4.0` | Clamp per control tick (smoother motion). |
| `color_follow_hz` | `12.0` | How often to publish joint corrections. |
| `color_follow_h_tol` / `s_tol` / `v_tol` | `12` / `70` / `70` | Default H/S/V half-ranges (OpenCV units: H 0–179, S,V 0–255). |

---

## Teach & play programs

In **`follower_ui`**, use **Program (teach & play)**:

1. Move the arm with the sliders (and/or keyboard on the teleop node).
2. Click **Add waypoint** for each pose you want in the sequence.
3. **Save program…** writes a JSON file (see format below).
4. **Load program…** restores a file.
5. Set **Step delay (ms)** (time the arm has to reach each pose before the next command).
6. **Play** publishes each waypoint in order; **Stop** cancels the rest of the run.

Playback publishes full `sensor_msgs/JointState` messages on `teleop/joint_targets`, same as the sliders. Ensure **`follower_keyboard`** is running and sliders are **armed** before recording or playing.

**JSON format** (`*.json`):

```json
{
  "format": "os101_teleop_program",
  "version": 1,
  "app_version": "0.2.4",
  "step_delay_ms": 800,
  "keyframes": [
    {
      "shoulder_lift": 0.0,
      "shoulder_pan": 0.0,
      "elbow_flex": 0.0,
      "wrist_flex": 0.0,
      "wrist_roll": 0.0,
      "gripper": 0.0
    }
  ]
}
```

Joint names and units match the teleop node (degrees for arm joints, 0–100 for gripper). Values are clamped to the UI limits on load.

---

## ROS interfaces (summary)

**Published (typical)**

- `camera/image_raw` — `sensor_msgs/Image`, `rgb8`
- `teleop/help`, `teleop/status` — `std_msgs/String`
- `teleop/joint_goals` — `sensor_msgs/JointState`

**Subscribed**

- `teleop/joint_targets` — `sensor_msgs/JointState` (absolute targets; merges with keyboard)

---

## Troubleshooting

| Issue | Suggestion |
|-------|------------|
| `colcon` / `setup.py` option errors | Pin `setuptools` to `>=69,<80` (see Installation). |
| Permission denied on `/dev/ttyACM*` | `dialout` group and re-login. |
| No keys in launch terminal | Run `ros2 run … follower_keyboard` in a real TTY, or use `keyboard_backend:=pynput` and install `pynput`. |
| UI sliders stay disabled | Ensure `follower_keyboard` is running and `publish_joint_goals_hz` &gt; 0. |
| USB **Apply** does nothing | Teleop node must be up; check node name / namespace matches `teleop_node_name`. |
| LeRobot import errors | Install `lerobot[feetech]` for the same Python as ROS. |

---

## Tests

```bash
cd /path/to/os101DT
source /opt/ros/jazzy/setup.bash
source install/setup.bash
cd os101_teleop
colcon test --packages-select os101_teleop
```

Lint tests: copyright, flake8, pep257 (ament).

---

## Acknowledgments

Built around **[LeRobot](https://github.com/huggingface/lerobot)** and the **SO-101** follower stack. ROS 2 messaging follows standard `sensor_msgs` / `std_msgs` patterns.

---

## License

This project is licensed under the **Apache License 2.0**. See [os101_teleop/LICENSE](os101_teleop/LICENSE).
