#!/usr/bin/env python3

"""
Keyboard teleop for LeRobot SO-101 follower and camera publishing.

Requires: pip install 'lerobot[feetech]' (same Python as ROS 2).

Calibrate the arm with lerobot-calibrate first. Find USB port with
lerobot-find-port (often /dev/ttyACM0 on Linux).

ROS topics: /teleop/help (String), /teleop/status (String), /teleop/joint_goals (JointState
feedback for UIs), /teleop/joint_targets (JointState: set absolute targets; merges with keyboard).
Press ? or I in teleop to reprint keys in the log (H is wrist_roll). Parameters: verbose_teleop,
publish_status, status_hz, keyboard_backend, joint_targets_topic, joint_goals_topic,
publish_joint_goals_hz, camera_index (dynamic, reconnects like serial_port).

Dynamic parameters (e.g. from follower_ui): **serial_port** and **camera_index** trigger a
full robot reconnect on the next control tick so OpenCV uses the new USB camera index.
"""

from __future__ import annotations

from pathlib import Path
import queue
import select
import sys
import termios
import threading
import tty
from typing import Any, BinaryIO, TextIO

import numpy as np
import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String

from os101_teleop._version import __version__ as _PKG_VERSION
from os101_teleop.joints import JOINT_KEYS


def _import_lerobot():
    try:
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
        from lerobot.robots.so_follower import SOFollower
        from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
    except ImportError as exc:
        raise SystemExit(
            'LeRobot is not installed in this Python. Install with:\n'
            "  pip install 'lerobot[feetech]'\n"
            'Use the same interpreter ROS 2 uses (often system python3 with --user).'
        ) from exc
    return SOFollower, SOFollowerRobotConfig, OpenCVCameraConfig


def _frame_to_rgb_numpy(frame: Any) -> np.ndarray:
    """Convert LeRobot camera output (numpy or torch) to contiguous uint8 HWC RGB."""
    if hasattr(frame, 'detach'):
        frame = frame.detach().cpu().numpy()
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f'Expected HxWx3 RGB image, got shape {arr.shape}')
    if not arr.flags['C_CONTIGUOUS']:
        arr = np.ascontiguousarray(arr)
    return arr


def _rgb_numpy_to_ros_image(arr: np.ndarray, stamp: Any, frame_id: str) -> Image:
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    h, w = int(arr.shape[0]), int(arr.shape[1])
    msg.height = h
    msg.width = w
    msg.encoding = 'rgb8'
    msg.is_bigendian = 0
    msg.step = w * 3
    msg.data = arr.tobytes()
    return msg


class FollowerKeyboardNode(Node):
    """ROS 2 node: keyboard joint deltas + camera Image publisher."""

    def __init__(self) -> None:
        super().__init__('follower_keyboard')

        self.declare_parameter('serial_port', '/dev/ttyACM0')
        self.declare_parameter('robot_id', 'so101_follower')
        self.declare_parameter('calibration_dir', '')
        self.declare_parameter('calibrate_on_connect', False)
        self.declare_parameter('camera_index', 0)
        self.declare_parameter('camera_fps', 30)
        self.declare_parameter('camera_width', 640)
        self.declare_parameter('camera_height', 480)
        self.declare_parameter('camera_name', 'front')
        self.declare_parameter('camera_fourcc', 'MJPG')
        self.declare_parameter('publish_camera', True)
        self.declare_parameter('control_hz', 30.0)
        self.declare_parameter('step_degrees', 2.0)
        self.declare_parameter('gripper_step', 5.0)
        self.declare_parameter('max_relative_target', 8.0)
        self.declare_parameter('keyboard_backend', 'auto')
        self.declare_parameter('verbose_teleop', False)
        self.declare_parameter('publish_status', True)
        self.declare_parameter('status_hz', 1.0)
        self.declare_parameter('joint_targets_topic', 'teleop/joint_targets')
        self.declare_parameter('joint_goals_topic', 'teleop/joint_goals')
        self.declare_parameter('publish_joint_goals_hz', 5.0)

        SOFollower, SOFollowerRobotConfig, OpenCVCameraConfig = _import_lerobot()

        port = self.get_parameter('serial_port').get_parameter_value().string_value
        robot_id = self.get_parameter('robot_id').get_parameter_value().string_value
        cal_dir_raw = self.get_parameter('calibration_dir').get_parameter_value().string_value
        cal_dir = Path(cal_dir_raw).expanduser() if cal_dir_raw.strip() else None
        calibrate = self.get_parameter('calibrate_on_connect').get_parameter_value().bool_value
        cam_idx = int(self.get_parameter('camera_index').get_parameter_value().integer_value)
        cam_fps = int(self.get_parameter('camera_fps').get_parameter_value().integer_value)
        cam_w = int(self.get_parameter('camera_width').get_parameter_value().integer_value)
        cam_h = int(self.get_parameter('camera_height').get_parameter_value().integer_value)
        cam_name = self.get_parameter('camera_name').get_parameter_value().string_value
        fourcc = self.get_parameter('camera_fourcc').get_parameter_value().string_value
        publish_cam = self.get_parameter('publish_camera').get_parameter_value().bool_value
        hz = float(self.get_parameter('control_hz').get_parameter_value().double_value)
        self._step_deg = float(
            self.get_parameter('step_degrees').get_parameter_value().double_value)
        self._grip_step = float(
            self.get_parameter('gripper_step').get_parameter_value().double_value)
        max_rel = float(
            self.get_parameter('max_relative_target').get_parameter_value().double_value)
        kb_backend = self.get_parameter('keyboard_backend').get_parameter_value().string_value
        self._verbose_teleop = self.get_parameter(
            'verbose_teleop').get_parameter_value().bool_value
        publish_status = self.get_parameter(
            'publish_status').get_parameter_value().bool_value
        status_hz = float(self.get_parameter('status_hz').get_parameter_value().double_value)
        joint_targets_topic = self.get_parameter(
            'joint_targets_topic').get_parameter_value().string_value
        joint_goals_topic = self.get_parameter(
            'joint_goals_topic').get_parameter_value().string_value
        joint_goals_hz = float(
            self.get_parameter('publish_joint_goals_hz').get_parameter_value().double_value)

        cameras: dict[str, Any] = {}
        if publish_cam:
            fc = fourcc if len(fourcc) == 4 else None
            cameras[cam_name] = OpenCVCameraConfig(
                index_or_path=cam_idx,
                fps=cam_fps,
                width=cam_w,
                height=cam_h,
                fourcc=fc,
            )

        cfg = SOFollowerRobotConfig(
            id=robot_id,
            port=port,
            cameras=cameras,
            use_degrees=True,
            max_relative_target=max_rel,
            calibration_dir=cal_dir,
        )
        self._robot = SOFollower(cfg)
        self._cam_name = cam_name
        self._publish_camera = publish_cam

        cfp = self._robot.calibration_fpath
        self.get_logger().info(f'LeRobot calibration file: {cfp}')
        if not cfp.is_file() and not calibrate:
            self.get_logger().fatal(
                'No calibration file. Run lerobot-calibrate with the same robot id and port, '
                f'for example: lerobot-calibrate --robot.type=so101_follower '
                f'--robot.port={port} --robot.id={robot_id} '
                'Or launch once with calibrate_on_connect:=true (interactive).'
            )
            raise SystemExit(1)

        self.get_logger().info(f'Connecting to follower on {port} …')
        self._robot.connect(calibrate=calibrate)
        self._current_port = port
        self._current_camera_index = cam_idx
        self._pending_robot_reconnect = False
        self._reconnecting = False

        obs = self._robot.get_observation()
        self._goal: dict[str, float] = {}
        for key in self._robot.action_features:
            if key in obs:
                self._goal[key] = float(obs[key])

        self._lock = threading.Lock()
        self._img_pub = self.create_publisher(Image, 'camera/image_raw', 10)
        self._help_pub = self.create_publisher(String, 'teleop/help', 1)
        self._status_pub = self.create_publisher(String, 'teleop/status', 10)
        self._joint_goals_pub = self.create_publisher(JointState, joint_goals_topic, 10)
        self.create_subscription(JointState, joint_targets_topic, self._on_joint_targets, 10)
        self._joint_goals_timer = None
        if joint_goals_hz > 0.0:
            jg_period = 1.0 / max(joint_goals_hz, 0.1)
            self._joint_goals_timer = self.create_timer(jg_period, self._publish_joint_goals_tick)

        period = 1.0 / max(hz, 1.0)
        self._timer = self.create_timer(period, self._on_timer)
        self._disconnected = False
        self._status_timer = None
        if publish_status:
            speriod = 1.0 / max(status_hz, 0.1)
            self._status_timer = self.create_timer(speriod, self._publish_status_tick)

        self._using_pynput = False
        self._old_term: list[Any] | None = None
        self._kb_input: TextIO | BinaryIO | None = None
        self._kb_input_owned = False
        self._pynput_listener: Any = None
        self._pynput_queue: queue.Queue[str] | None = None
        self._setup_keyboard(kb_backend)

        self._print_startup_banner(
            port, hz, publish_cam, joint_targets_topic, joint_goals_topic)
        self._print_help_to_log()
        help_msg = String()
        help_msg.data = self._help_full_text()
        self._help_pub.publish(help_msg)

        self.add_on_set_parameters_callback(self._on_set_parameters)

    def _on_set_parameters(self, params: list[Parameter]) -> list[SetParametersResult]:
        results: list[SetParametersResult] = []
        for p in params:
            if p.name == 'serial_port':
                if p.type_ != Parameter.Type.STRING:
                    results.append(
                        SetParametersResult(
                            successful=False, reason='serial_port must be a string'))
                    continue
                raw = p.value.strip()
                if not raw:
                    results.append(
                        SetParametersResult(
                            successful=False, reason='serial_port cannot be empty'))
                    continue
                self._pending_robot_reconnect = True
                results.append(SetParametersResult(successful=True))
            elif p.name == 'camera_index':
                if p.type_ != Parameter.Type.INTEGER:
                    results.append(
                        SetParametersResult(
                            successful=False, reason='camera_index must be an integer'))
                    continue
                if int(p.value) < 0:
                    results.append(
                        SetParametersResult(
                            successful=False, reason='camera_index must be >= 0'))
                    continue
                self._pending_robot_reconnect = True
                results.append(SetParametersResult(successful=True))
            else:
                results.append(SetParametersResult(successful=True))
        return results

    def _do_robot_reconnect(self) -> None:
        port = self.get_parameter('serial_port').get_parameter_value().string_value.strip()
        cam_idx = int(
            self.get_parameter('camera_index').get_parameter_value().integer_value)
        if port == self._current_port and cam_idx == self._current_camera_index:
            self.get_logger().info(
                'Already using this serial port and camera_index; skipping reconnect.')
            return
        self.get_logger().warn(
            f'Reconnecting robot (port={port!r}, camera_index={cam_idx}) …')
        old_bot = self._robot
        new_bot = None
        obs: dict[str, Any] | None = None
        self._reconnecting = True
        try:
            try:
                SOFollower, SOFollowerRobotConfig, OpenCVCameraConfig = _import_lerobot()
                robot_id = self.get_parameter('robot_id').get_parameter_value().string_value
                cal_dir_raw = self.get_parameter('calibration_dir').get_parameter_value().string_value
                cal_dir = Path(cal_dir_raw).expanduser() if cal_dir_raw.strip() else None
                max_rel = float(
                    self.get_parameter('max_relative_target').get_parameter_value().double_value)
                publish_cam = self.get_parameter('publish_camera').get_parameter_value().bool_value
                cam_fps = int(self.get_parameter('camera_fps').get_parameter_value().integer_value)
                cam_w = int(self.get_parameter('camera_width').get_parameter_value().integer_value)
                cam_h = int(self.get_parameter('camera_height').get_parameter_value().integer_value)
                cam_name = self.get_parameter('camera_name').get_parameter_value().string_value
                fourcc = self.get_parameter('camera_fourcc').get_parameter_value().string_value

                cameras: dict[str, Any] = {}
                if publish_cam:
                    fc = fourcc if len(fourcc) == 4 else None
                    cameras[cam_name] = OpenCVCameraConfig(
                        index_or_path=cam_idx,
                        fps=cam_fps,
                        width=cam_w,
                        height=cam_h,
                        fourcc=fc,
                    )

                cfg = SOFollowerRobotConfig(
                    id=robot_id,
                    port=port,
                    cameras=cameras,
                    use_degrees=True,
                    max_relative_target=max_rel,
                    calibration_dir=cal_dir,
                )
                new_bot = SOFollower(cfg)
                cfp = new_bot.calibration_fpath
                if not cfp.is_file():
                    self.get_logger().error(
                        f'No calibration file for reconnect: {cfp}. Keeping previous connection.')
                    try:
                        new_bot.disconnect()
                    except Exception:
                        pass
                    return
                new_bot.connect(calibrate=False)
                obs = new_bot.get_observation()
            except Exception as exc:
                self.get_logger().error(f'Reconnect to {port} failed: {exc}')
                if new_bot is not None:
                    try:
                        new_bot.disconnect()
                    except Exception:
                        pass
                return

            try:
                old_bot.disconnect()
            except Exception as exc:
                self.get_logger().warn(f'Old robot disconnect: {exc}')
            self._disconnected = False
            assert obs is not None and new_bot is not None
            with self._lock:
                self._robot = new_bot
                self._goal.clear()
                for key in new_bot.action_features:
                    if key in obs:
                        self._goal[key] = float(obs[key])
            self._current_port = port
            self._current_camera_index = cam_idx
            self.get_logger().info(
                f'Robot now on serial port {port}, camera_index={cam_idx}.')
        finally:
            self._reconnecting = False

    @staticmethod
    def _help_lines() -> list[str]:
        return [
            'Keys (case-insensitive):',
            '  W / S     shoulder_lift   (reach forward / back)',
            '  A / D     shoulder_pan',
            '  R / F     elbow_flex',
            '  T / G     wrist_flex',
            '  Y / H     wrist_roll',
            '  O / L     gripper',
            '  + / =     larger step    - / _   smaller step',
            '  ? / I     show this help again in the log (H is wrist_roll, not help)',
            '  Q         quit (or Ctrl+C)',
        ]

    def _help_full_text(self) -> str:
        return '\n'.join(self._help_lines())

    def _help_oneline(self) -> str:
        return (
            'W/S lift, A/D pan, R/F elbow, T/G wrist_flex, Y/H wrist_roll, O/L gripper; '
            '+/- step; ?/i help; q quit.  T/G wrist_flex, Y/H wrist_roll.'
        )

    def _print_help_to_log(self) -> None:
        for line in self._help_lines():
            self.get_logger().info(line)

    def _print_startup_banner(
        self,
        port: str,
        control_hz: float,
        publish_cam: bool,
        joint_targets_topic: str,
        joint_goals_topic: str,
    ) -> None:
        w = 58
        cam_on = 'on (/camera/image_raw)' if publish_cam else 'off'
        port_show = port if len(port) <= 46 else port[:43] + '...'

        def row(inner: str) -> str:
            inner = inner[:w].ljust(w)
            return f'| {inner} |'

        self.get_logger().info('+' + '-' * (w + 2) + '+')
        self.get_logger().info(row('SO-101 follower teleop - ready'))
        self.get_logger().info(row(f'os101_teleop v{_PKG_VERSION}'))
        self.get_logger().info('+' + '-' * (w + 2) + '+')
        self.get_logger().info(row(f'Serial: {port_show}'))
        self.get_logger().info(row(
            f'Control: {control_hz:.0f} Hz   Camera: {cam_on}'))
        self.get_logger().info(row(
            'ROS: ros2 topic echo /teleop/help --once'))
        self.get_logger().info(row(
            '     ros2 topic echo /teleop/status'))
        if self._using_pynput:
            self.get_logger().info(row(
                'Keyboard: pynput (keys in ANY focused window on this PC)'))
            self.get_logger().info(row(
                'Security: do not leave unattended on shared machines'))
        else:
            self.get_logger().info(row(
                'Keyboard: keep THIS terminal focused for keys'))
        self.get_logger().info('+' + '-' * (w + 2) + '+')
        self.get_logger().info('Tip: press ? or I to reprint keys (H = wrist_roll).')
        self.get_logger().info(self._help_oneline())
        self.get_logger().info(
            f'UI: publish sensor_msgs/JointState to "{joint_targets_topic}" '
            f'(names without .pos, e.g. shoulder_lift); feedback on "{joint_goals_topic}".'
        )

    def _on_joint_targets(self, msg: JointState) -> None:
        """Absolute joint targets from a UI or another node; merges with keyboard _goal."""
        with self._lock:
            for name, pos in zip(msg.name, msg.position):
                key = name if name.endswith('.pos') else f'{name}.pos'
                if key not in self._goal:
                    continue
                v = float(pos)
                if key == 'gripper.pos':
                    v = max(0.0, min(100.0, v))
                self._goal[key] = v

    def _publish_joint_goals_tick(self) -> None:
        out = JointState()
        out.header.stamp = self.get_clock().now().to_msg()
        with self._lock:
            for _, joint, _ in JOINT_KEYS:
                jkey = f'{joint}.pos'
                if jkey in self._goal:
                    out.name.append(joint)
                    out.position.append(float(self._goal[jkey]))
        if out.name:
            self._joint_goals_pub.publish(out)

    def _setup_keyboard(self, backend: str) -> None:
        """ros2 launch often disconnects stdin; use /dev/tty or pynput when needed."""
        b = backend.strip().lower()
        if b not in ('auto', 'tty', 'pynput'):
            self.get_logger().warn(f'Unknown keyboard_backend {backend!r}, using auto.')
            b = 'auto'

        if b == 'pynput':
            self._try_start_pynput(mandatory=True)
            return

        if b == 'tty':
            if self._try_setup_tty_keyboard():
                return
            self.get_logger().fatal(
                'keyboard_backend=tty but no terminal (stdin and /dev/tty failed). '
                'Install pynput and use -p keyboard_backend:=pynput.'
            )
            raise SystemExit(1)

        # auto
        if self._try_setup_tty_keyboard():
            self.get_logger().info('Keyboard: using terminal (stdin or /dev/tty).')
            return
        self.get_logger().warn(
            'No TTY for stdin; ros2 launch often does this. Trying pynput (global hotkeys) …')
        self._try_start_pynput(mandatory=False)

    def _try_setup_tty_keyboard(self) -> bool:
        inp: TextIO | BinaryIO | None = None
        owned = False
        if sys.stdin.isatty():
            inp = sys.stdin
        else:
            try:
                inp = open('/dev/tty', 'rb', buffering=0)
                owned = True
            except OSError:
                inp = None
        if inp is None:
            return False
        fd = inp.fileno()
        self._old_term = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        self._kb_input = inp
        self._kb_input_owned = owned
        return True

    def _try_start_pynput(self, *, mandatory: bool) -> None:
        try:
            from pynput import keyboard as pynput_keyboard
        except ImportError:
            if mandatory:
                self.get_logger().fatal(
                    'keyboard_backend=pynput but pynput is not installed. '
                    'pip install pynput --user --break-system-packages')
                raise SystemExit(1) from None
            self.get_logger().fatal(
                'Cannot read keyboard: no TTY and pynput is not installed.\n'
                '  Option A: ros2 run os101_teleop follower_keyboard …  (from a real terminal)\n'
                '  Option B: pip install pynput --user --break-system-packages '
                'and use -p keyboard_backend:=pynput')
            raise SystemExit(1) from None

        self._pynput_queue = queue.Queue()

        def on_press(key: Any) -> None:
            try:
                if hasattr(key, 'char') and key.char is not None:
                    self._pynput_queue.put(key.char)
                elif key == pynput_keyboard.Key.esc:
                    self._pynput_queue.put('\x1b')
            except Exception:
                pass

        self._pynput_listener = pynput_keyboard.Listener(on_press=on_press)
        self._pynput_listener.start()
        self._using_pynput = True
        self.get_logger().info(
            'Keyboard: pynput (keys work from any focused window on this machine).')

    def _restore_terminal(self) -> None:
        if self._pynput_listener is not None:
            try:
                self._pynput_listener.stop()
            except Exception:
                pass
            self._pynput_listener = None
            self._pynput_queue = None
        if self._old_term is not None and self._kb_input is not None:
            try:
                termios.tcsetattr(self._kb_input.fileno(), termios.TCSADRAIN, self._old_term)
            except Exception:
                pass
            self._old_term = None
        if self._kb_input_owned and self._kb_input is not None:
            try:
                self._kb_input.close()
            except Exception:
                pass
            self._kb_input_owned = False
        self._kb_input = None

    def _drain_keys(self) -> list[str]:
        keys: list[str] = []
        if self._pynput_queue is not None:
            while True:
                try:
                    keys.append(self._pynput_queue.get_nowait())
                except queue.Empty:
                    break
            return keys
        if self._kb_input is None:
            return keys
        fd = self._kb_input.fileno()
        while select.select([fd], [], [], 0.0)[0]:
            raw = self._kb_input.read(1)
            if isinstance(raw, bytes):
                ch = raw.decode('latin1', errors='replace')
            else:
                ch = raw
            keys.append(ch)
        return keys

    def _publish_status_tick(self) -> None:
        with self._lock:
            step_d = self._step_deg
            step_g = self._grip_step
            n_j = len(self._goal)
        cam = 'on' if self._publish_camera else 'off'
        msg = String()
        msg.data = (
            f'ok | {n_j} joints | step {step_d:.1f} deg | grip {step_g:.1f} | '
            f'camera {cam} | ?/i help | q quit'
        )
        self._status_pub.publish(msg)

    def _apply_key(self, ch: str) -> bool:
        """Return False if shutdown requested."""
        c = ch.lower()
        if c in ('\x03', 'q'):  # Ctrl-C or q
            return False
        if c in ('?', 'i'):
            self._print_help_to_log()
            return True
        if c in ('+', '='):
            self._step_deg = min(self._step_deg + 0.5, 30.0)
            self._grip_step = min(self._grip_step + 1.0, 50.0)
            self.get_logger().info(
                f'step_deg={self._step_deg:.1f} gripper_step={self._grip_step:.1f}')
            return True
        if c in ('-', '_'):
            self._step_deg = max(self._step_deg - 0.5, 0.5)
            self._grip_step = max(self._grip_step - 1.0, 1.0)
            self.get_logger().info(
                f'step_deg={self._step_deg:.1f} gripper_step={self._grip_step:.1f}')
            return True

        mutations: list[tuple[str, float]] = []
        with self._lock:
            for pair, joint, sign in JOINT_KEYS:
                inc_key, dec_key = pair
                jkey = f'{joint}.pos'
                if jkey not in self._goal:
                    continue
                step = self._grip_step if joint == 'gripper' else self._step_deg
                if c == inc_key:
                    self._goal[jkey] = float(self._goal[jkey]) + sign * step
                    mutations.append((joint, float(self._goal[jkey])))
                elif c == dec_key:
                    self._goal[jkey] = float(self._goal[jkey]) - sign * step
                    mutations.append((joint, float(self._goal[jkey])))
            if 'gripper.pos' in self._goal:
                self._goal['gripper.pos'] = max(0.0, min(100.0, self._goal['gripper.pos']))
        if self._verbose_teleop and mutations:
            for jname, val in mutations:
                unit = '%' if jname == 'gripper' else 'deg'
                self.get_logger().info(f'target {jname} = {val:.1f} {unit}')
        return True

    def _on_timer(self) -> None:
        if self._reconnecting:
            return
        if self._pending_robot_reconnect:
            self._pending_robot_reconnect = False
            self._do_robot_reconnect()
            return

        for ch in self._drain_keys():
            if not self._apply_key(ch):
                self._quit_shutdown()
                return

        action = {}
        with self._lock:
            action.update(self._goal)

        try:
            sent = self._robot.send_action(action)
            with self._lock:
                for k, v in sent.items():
                    self._goal[k] = float(v)
        except Exception as exc:  # pragma: no cover
            self.get_logger().error(f'send_action failed: {exc}')

        if not self._publish_camera:
            return

        try:
            obs = self._robot.get_observation()
        except Exception as exc:  # pragma: no cover
            self.get_logger().warn(f'get_observation failed: {exc}')
            return

        if self._cam_name not in obs:
            return

        frame = obs[self._cam_name]
        try:
            arr = _frame_to_rgb_numpy(frame)
        except ValueError as exc:
            self.get_logger().warn(f'camera frame: {exc}')
            return
        stamp = self.get_clock().now().to_msg()
        self._img_pub.publish(
            _rgb_numpy_to_ros_image(arr, stamp, 'camera_optical_frame'))

    def _disconnect_robot(self) -> None:
        if self._disconnected:
            return
        self._disconnected = True
        try:
            self._robot.disconnect()
        except Exception as exc:  # pragma: no cover
            self.get_logger().warn(f'disconnect: {exc}')

    def _quit_shutdown(self) -> None:
        self._timer.cancel()
        if self._status_timer is not None:
            self._status_timer.cancel()
            self._status_timer = None
        if self._joint_goals_timer is not None:
            self._joint_goals_timer.cancel()
            self._joint_goals_timer = None
        self._restore_terminal()
        self._disconnect_robot()
        rclpy.shutdown()

    def destroy_node(self) -> None:
        self._timer.cancel()
        if self._status_timer is not None:
            self._status_timer.cancel()
            self._status_timer = None
        if self._joint_goals_timer is not None:
            self._joint_goals_timer.cancel()
            self._joint_goals_timer = None
        self._restore_terminal()
        self._disconnect_robot()
        super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = FollowerKeyboardNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
