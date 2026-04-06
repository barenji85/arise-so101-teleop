#!/usr/bin/env python3

"""
Tkinter sliders for SO-101 teleop (runs alongside follower_keyboard).

Publishes sensor_msgs/JointState on teleop/joint_targets (absolute positions).
Subscribes to teleop/joint_goals to sync sliders when the arm state changes
(e.g. keyboard nudges or robot limiting), unless you are dragging a slider.

Requires a display (X11/Wayland). Start follower_keyboard first, then:

  ros2 run os101_teleop follower_ui

Or use launch/follower_keyboard_ui.launch.py for both.

Home: button "Home position" sends all joints to values from ROS parameters
home_shoulder_lift, home_shoulder_pan, home_elbow_flex, home_wrist_flex,
home_wrist_roll, home_gripper (degrees / gripper %), each default 0.0.

Camera: subscribes to sensor_msgs/Image (default camera/image_raw from follower_keyboard).
Parameters: show_camera, camera_topic, camera_max_width, camera_refresh_ms.
Requires Pillow and numpy (declared in package setup).

Color follow: optional panel under the camera — choose a **preset** (white, red, yellow,
blue, …) or **Custom** (click the image + H/S/V tolerances). Nudges shoulder_pan /
shoulder_lift / elbow_flex toward centering the blob. Requires OpenCV (cv2). Parameters:
show_color_follow_panel, color_follow_preset, color_follow_*.

USB port: optional selector sets parameter serial_port on follower_keyboard (reconnect).
OpenCV **camera index**: optional row sets **camera_index** on the same node (reconnect).

Parameters: show_port_selector, show_camera_selector, camera_probe_max, teleop_node_name.

Program (teach & play): record waypoints from current sliders, save/load JSON, play back
with a delay between poses. Parameters: show_program_panel, program_step_delay_ms.

Footer: link to ARISE Lab website (default https://ariselab-barenji.web.app/index.html).
Parameters: show_lab_website_link, lab_website_url.
"""

from __future__ import annotations

from typing import Any

import glob
import json
import threading
import time
import webbrowser
import tkinter as tk
from tkinter import filedialog as tkfiledialog
from tkinter import font as tkfont
from tkinter import ttk

import numpy as np
import rclpy
from PIL import Image as PILImage
from PIL import ImageDraw
from PIL import ImageTk
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from sensor_msgs.msg import Image, JointState

from os101_teleop._version import __version__ as _PKG_VERSION
from os101_teleop.color_track import (
    HsvWindow,
    PRESET_DISPLAY_ORDER,
    find_color_blob_centroid,
    normalize_preset_name,
    opencv_available,
    preset_ui_label,
    rgb_pixel_to_hsv,
)
from os101_teleop.joints import JOINT_DISPLAY, TELEOP_JOINTS, joint_limits

# Joints steered by color-follow (others stay on slider / keyboard).
COLOR_FOLLOW_JOINTS: tuple[str, ...] = ('shoulder_pan', 'shoulder_lift', 'elbow_flex')

# UI colors (light theme)
COLOR_BG = '#f7fafc'
COLOR_HEADER = '#1a365d'
COLOR_ACCENT = '#2b6cb0'
COLOR_ACCENT_DIM = '#bee3f8'
COLOR_BAR_BG = '#e2e8f0'
COLOR_TEXT_MUTED = '#718096'

PROGRAM_FILE_FORMAT = 'os101_teleop_program'
PROGRAM_VERSION = 1

# ARISE Lab — Adaptive, Resilient, Intelligent Systems Engineering (NMT)
ARISE_LAB_WEBSITE = 'https://ariselab-barenji.web.app/index.html'


def _format_value(joint: str, val: float) -> str:
    if joint == 'gripper':
        return f'{val:.0f} %'
    return f'{val:.1f}°'


def _scan_usb_devices() -> list[str]:
    return sorted(glob.glob('/dev/ttyACM*') + glob.glob('/dev/ttyUSB*'))


def _probe_opencv_camera_indices(max_index: int) -> list[str]:
    """Return string indices 0..N-1 that open with cv2.VideoCapture (may be slow)."""
    try:
        import cv2  # type: ignore
    except ImportError:
        return [str(i) for i in range(max_index)]
    found: list[str] = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        try:
            if cap.isOpened():
                found.append(str(i))
        finally:
            cap.release()
    return found if found else ['0']


def _pil_from_ros_image(
    width: int,
    height: int,
    step: int,
    encoding: str,
    raw: bytes,
    max_width: int,
) -> PILImage.Image | None:
    need = height * step
    if len(raw) < need or width <= 0 or height <= 0:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8, count=need)
    enc = encoding.lower()
    pil: PILImage.Image | None = None
    if enc in ('mono8', '8uc1') and step == width:
        try:
            gray = arr.reshape((height, width))
        except ValueError:
            return None
        pil = PILImage.fromarray(gray, mode='L').convert('RGB')
    else:
        try:
            arr = arr.reshape((height, width, -1))
        except ValueError:
            return None
        if enc == 'rgb8' and arr.shape[2] >= 3:
            pil = PILImage.fromarray(arr[:, :, :3].copy(), 'RGB')
        elif enc == 'bgr8' and arr.shape[2] >= 3:
            bgr = arr[:, :, :3]
            pil = PILImage.fromarray(bgr[:, :, ::-1].copy(), 'RGB')
        elif enc in ('mono8', '8uc1') and arr.shape[2] == 1:
            pil = PILImage.fromarray(arr[:, :, 0], mode='L').convert('RGB')
        else:
            return None
    if pil is None:
        return None
    if max_width > 0 and pil.width > max_width:
        nh = max(1, int(pil.height * (max_width / pil.width)))
        pil = pil.resize((max_width, nh), PILImage.Resampling.LANCZOS)
    return pil


class FollowerUiNode(Node):
    """Slider GUI: publishes JointState targets, mirrors teleop/joint_goals."""

    def __init__(self) -> None:
        super().__init__('follower_ui')
        self.declare_parameter('joint_targets_topic', 'teleop/joint_targets')
        self.declare_parameter('joint_goals_topic', 'teleop/joint_goals')
        for joint in TELEOP_JOINTS:
            self.declare_parameter(f'home_{joint}', 0.0)
        self.declare_parameter('show_camera', True)
        self.declare_parameter('camera_topic', 'camera/image_raw')
        self.declare_parameter('camera_max_width', 480)
        self.declare_parameter('camera_refresh_ms', 33)
        self.declare_parameter('show_port_selector', True)
        self.declare_parameter('show_camera_selector', True)
        self.declare_parameter('camera_probe_max', 8)
        self.declare_parameter('teleop_node_name', 'follower_keyboard')
        self.declare_parameter('show_program_panel', True)
        self.declare_parameter('program_step_delay_ms', 800)
        self.declare_parameter('show_lab_website_link', True)
        self.declare_parameter('lab_website_url', ARISE_LAB_WEBSITE)
        targets = self.get_parameter('joint_targets_topic').get_parameter_value().string_value
        goals = self.get_parameter('joint_goals_topic').get_parameter_value().string_value
        self._show_camera = self.get_parameter('show_camera').get_parameter_value().bool_value
        cam_topic = self.get_parameter('camera_topic').get_parameter_value().string_value
        self._camera_max_width = int(
            self.get_parameter('camera_max_width').get_parameter_value().integer_value)
        self._camera_refresh_ms = int(
            self.get_parameter('camera_refresh_ms').get_parameter_value().integer_value)
        self._cam_period_s = max(self._camera_refresh_ms, 1) / 1000.0
        self._show_port_selector = self.get_parameter(
            'show_port_selector').get_parameter_value().bool_value
        self._show_camera_selector = (
            self._show_camera and self.get_parameter(
                'show_camera_selector').get_parameter_value().bool_value)
        self._camera_probe_max = max(1, int(
            self.get_parameter('camera_probe_max').get_parameter_value().integer_value))
        self._teleop_node_name = self.get_parameter(
            'teleop_node_name').get_parameter_value().string_value
        self._show_program_panel = self.get_parameter(
            'show_program_panel').get_parameter_value().bool_value
        self._program_step_delay_default = int(
            self.get_parameter('program_step_delay_ms').get_parameter_value().integer_value)
        self._show_lab_link = self.get_parameter(
            'show_lab_website_link').get_parameter_value().bool_value
        self._lab_website_url = self.get_parameter(
            'lab_website_url').get_parameter_value().string_value.strip() or ARISE_LAB_WEBSITE
        self.declare_parameter('show_color_follow_panel', True)
        self.declare_parameter('color_follow_min_area', 400)
        self.declare_parameter('color_follow_k_pan', 3.0)
        self.declare_parameter('color_follow_k_lift', 3.0)
        self.declare_parameter('color_follow_k_elbow', 1.5)
        self.declare_parameter('color_follow_max_step_deg', 4.0)
        self.declare_parameter('color_follow_hz', 12.0)
        self.declare_parameter('color_follow_h_tol', 12)
        self.declare_parameter('color_follow_s_tol', 70)
        self.declare_parameter('color_follow_v_tol', 70)
        self.declare_parameter('color_follow_preset', 'blue')
        pr = self.get_parameter('color_follow_preset').get_parameter_value().string_value
        self._cf_preset_default_key = normalize_preset_name(pr)
        self._show_color_follow = (
            self._show_camera and self.get_parameter(
                'show_color_follow_panel').get_parameter_value().bool_value)
        self._cf_min_area = int(
            self.get_parameter('color_follow_min_area').get_parameter_value().integer_value)
        self._cf_k_pan = float(
            self.get_parameter('color_follow_k_pan').get_parameter_value().double_value)
        self._cf_k_lift = float(
            self.get_parameter('color_follow_k_lift').get_parameter_value().double_value)
        self._cf_k_elbow = float(
            self.get_parameter('color_follow_k_elbow').get_parameter_value().double_value)
        self._cf_max_step = float(
            self.get_parameter('color_follow_max_step_deg').get_parameter_value().double_value)
        self._cf_hz = max(1.0, float(
            self.get_parameter('color_follow_hz').get_parameter_value().double_value))
        self._cf_period_s = 1.0 / self._cf_hz
        self._cf_h_tol_def = int(
            self.get_parameter('color_follow_h_tol').get_parameter_value().integer_value)
        self._cf_s_tol_def = int(
            self.get_parameter('color_follow_s_tol').get_parameter_value().integer_value)
        self._cf_v_tol_def = int(
            self.get_parameter('color_follow_v_tol').get_parameter_value().integer_value)
        self._port_param_client: AsyncParameterClient | None = None

        self._rgb_for_track: np.ndarray | None = None
        self._pick_color_pending = False
        self._color_picked = False
        self._hsv_pick = (0, 0, 0)
        self._last_centroid: tuple[float, float] | None = None
        self._last_track_area = 0
        self._last_color_control = 0.0

        self._program_keyframes: list[dict[str, float]] = []
        self._playback_active = False
        self._playback_after_id: str | int | None = None

        self._pub = self.create_publisher(JointState, targets, 10)
        self.create_subscription(JointState, goals, self._on_joint_goals, 10)

        self._img_lock = threading.Lock()
        self._latest_image: tuple[int, int, int, str, bytes] | None = None
        self._photo_ref: ImageTk.PhotoImage | None = None
        self._last_cam_draw = 0.0
        self._cam_warned_encoding = False
        if self._show_camera:
            self.create_subscription(Image, cam_topic, self._on_camera_image, 10)

        self._dragging = False
        self._armed = False
        self._drag_debounce_ms = 300
        self._drag_clear_after_id: str | int | None = None
        self._vars: dict[str, tk.DoubleVar] = {}
        self._scales: dict[str, tk.Scale] = {}
        self._value_labels: dict[str, tk.Label] = {}
        self._bar_canvas: dict[str, tk.Canvas] = {}
        self._root = tk.Tk()
        self._root.title(f'SO-101 Teleop v{_PKG_VERSION} — Ali Barenji')
        self._root.resizable(True, True)
        self._root.configure(bg=COLOR_BG)

        self._cf_has_cv2 = opencv_available()
        self._cf_enable = tk.BooleanVar(value=False)
        self._cf_inv_pan = tk.BooleanVar(value=False)
        self._cf_inv_lift = tk.BooleanVar(value=False)
        self._cf_dh = tk.IntVar(value=max(1, self._cf_h_tol_def))
        self._cf_ds = tk.IntVar(value=max(1, self._cf_s_tol_def))
        self._cf_dv = tk.IntVar(value=max(1, self._cf_v_tol_def))
        self._cf_status_label: tk.Label | None = None
        self._cf_pick_btn: tk.Button | None = None
        self._cf_preset_var = tk.StringVar(
            value=preset_ui_label(self._cf_preset_default_key))
        self._cf_custom_frame: tk.Frame | None = None

        outer = tk.Frame(self._root, bg=COLOR_BG, padx=14, pady=12)
        outer.grid(row=0, column=0, sticky='nsew')
        self._root.columnconfigure(0, weight=1)

        header_cols = 2 if self._show_camera else 1
        header = tk.Frame(outer, bg=COLOR_HEADER, padx=14, pady=12)
        header.grid(row=0, column=0, columnspan=header_cols, sticky='ew')
        title_font = tkfont.Font(family='TkDefaultFont', size=16, weight='bold')
        tk.Label(
            header,
            text='SO-101 follower',
            font=title_font,
            fg='#ffffff',
            bg=COLOR_HEADER,
        ).pack(anchor='w')
        tk.Label(
            header,
            text='Joint targets (syncs with keyboard teleop)',
            font=tkfont.Font(size=10),
            fg='#cbd5e0',
            bg=COLOR_HEADER,
        ).pack(anchor='w', pady=(4, 0))

        body = tk.Frame(outer, bg=COLOR_BG)
        body.grid(
            row=1,
            column=0,
            sticky='nw',
            pady=(14, 0),
            padx=(0, 12 if self._show_camera else 0),
        )
        body.columnconfigure(1, weight=1)

        row_base = 0
        self._port_combo: ttk.Combobox | None = None
        self._port_status: tk.Label | None = None
        if self._show_port_selector:
            port_frame = tk.Frame(body, bg=COLOR_BG)
            port_frame.grid(row=0, column=0, columnspan=3, sticky='ew', pady=(0, 12))
            tk.Label(
                port_frame,
                text='Robot USB port',
                bg=COLOR_BG,
                fg='#2d3748',
                font=tkfont.Font(size=10, weight='bold'),
            ).pack(side=tk.LEFT)
            self._port_combo = ttk.Combobox(port_frame, width=24, state='normal')
            self._port_combo.pack(side=tk.LEFT, padx=(8, 4))
            ttk.Button(port_frame, text='Refresh list', command=self._refresh_usb_ports).pack(
                side=tk.LEFT, padx=2)
            ttk.Button(port_frame, text='Apply / reconnect', command=self._apply_usb_port).pack(
                side=tk.LEFT, padx=(8, 0))
            self._port_status = tk.Label(
                port_frame,
                text='',
                bg=COLOR_BG,
                fg=COLOR_TEXT_MUTED,
                font=tkfont.Font(size=8),
                wraplength=220,
                justify='left',
            )
            self._port_status.pack(side=tk.LEFT, padx=(12, 0))
            self._refresh_usb_ports()
            row_base = 1

        self._cam_label: tk.Label | None = None
        self._cam_index_combo: ttk.Combobox | None = None
        self._cam_index_status: tk.Label | None = None
        if self._show_camera:
            cam_wrap = tk.Frame(
                outer, bg=COLOR_BG, highlightbackground=COLOR_BAR_BG, highlightthickness=1)
            cam_wrap.grid(row=1, column=1, sticky='nw', pady=(14, 0))
            tk.Label(
                cam_wrap,
                text='Camera',
                bg=COLOR_BG,
                fg='#2d3748',
                font=tkfont.Font(size=10, weight='bold'),
            ).pack(anchor='w', pady=(0, 6))
            if self._show_camera_selector:
                cam_idx_row = tk.Frame(cam_wrap, bg=COLOR_BG)
                cam_idx_row.pack(fill=tk.X, pady=(0, 8))
                tk.Label(
                    cam_idx_row,
                    text='OpenCV index',
                    bg=COLOR_BG,
                    fg='#2d3748',
                    font=tkfont.Font(size=10, weight='bold'),
                ).pack(side=tk.LEFT)
                self._cam_index_combo = ttk.Combobox(
                    cam_idx_row,
                    width=10,
                    state='normal',
                    values=[str(i) for i in range(self._camera_probe_max)],
                )
                self._cam_index_combo.pack(side=tk.LEFT, padx=(8, 4))
                self._cam_index_combo.set('0')
                ttk.Button(
                    cam_idx_row,
                    text='Probe',
                    command=self._refresh_camera_indices,
                ).pack(side=tk.LEFT, padx=2)
                ttk.Button(
                    cam_idx_row,
                    text='Apply / reconnect',
                    command=self._apply_camera_index,
                ).pack(side=tk.LEFT, padx=(8, 0))
                self._cam_index_status = tk.Label(
                    cam_idx_row,
                    text='',
                    bg=COLOR_BG,
                    fg=COLOR_TEXT_MUTED,
                    font=tkfont.Font(size=8),
                    wraplength=200,
                    justify='left',
                )
                self._cam_index_status.pack(side=tk.LEFT, padx=(12, 0))
            self._cam_label = tk.Label(
                cam_wrap,
                text='Waiting for\n' + cam_topic + ' …',
                bg='#1a202c',
                fg='#a0aec0',
                font=tkfont.Font(size=9),
                justify='center',
                padx=8,
                pady=48,
            )
            self._cam_label.pack(anchor='center')
            self._cam_label.bind('<Button-1>', self._on_cam_image_click)

            if self._show_color_follow:
                cf = tk.LabelFrame(
                    cam_wrap,
                    text='Color follow (blob center → arm)',
                    bg=COLOR_BG,
                    fg='#2d3748',
                    font=tkfont.Font(size=10, weight='bold'),
                    padx=8,
                    pady=8,
                )
                cf.pack(fill=tk.X, pady=(10, 0))
                if not self._cf_has_cv2:
                    tk.Label(
                        cf,
                        text='Install OpenCV for this feature:\n'
                        "  pip install opencv-python-headless --user --break-system-packages",
                        bg=COLOR_BG,
                        fg='#c53030',
                        font=tkfont.Font(size=9),
                        justify=tk.LEFT,
                    ).pack(anchor='w')
                else:
                    preset_row = tk.Frame(cf, bg=COLOR_BG)
                    preset_row.pack(fill=tk.X, pady=(0, 6))
                    tk.Label(
                        preset_row,
                        text='Track color',
                        bg=COLOR_BG,
                        fg='#2d3748',
                        font=tkfont.Font(size=9, weight='bold'),
                    ).pack(side=tk.LEFT)
                    combo = ttk.Combobox(
                        preset_row,
                        values=list(PRESET_DISPLAY_ORDER),
                        textvariable=self._cf_preset_var,
                        state='readonly',
                        width=11,
                        font=tkfont.Font(size=9),
                    )
                    combo.pack(side=tk.LEFT, padx=(8, 0))
                    combo.bind('<<ComboboxSelected>>', lambda _e: self._on_color_preset_changed())

                    row0 = tk.Frame(cf, bg=COLOR_BG)
                    row0.pack(fill=tk.X, pady=(0, 4))
                    tk.Checkbutton(
                        row0,
                        text='Enable tracking',
                        variable=self._cf_enable,
                        command=self._on_color_follow_toggle,
                        bg=COLOR_BG,
                        activebackground=COLOR_BG,
                        font=tkfont.Font(size=9),
                    ).pack(side=tk.LEFT)
                    self._cf_pick_btn = tk.Button(
                        row0,
                        text='Pick color from camera…',
                        command=self._start_pick_color,
                        state=tk.DISABLED,
                        padx=8,
                        pady=2,
                    )
                    self._cf_pick_btn.pack(side=tk.LEFT, padx=(12, 0))

                    row_inv = tk.Frame(cf, bg=COLOR_BG)
                    row_inv.pack(fill=tk.X, pady=2)
                    tk.Checkbutton(
                        row_inv,
                        text='Invert pan',
                        variable=self._cf_inv_pan,
                        bg=COLOR_BG,
                        activebackground=COLOR_BG,
                        font=tkfont.Font(size=8),
                    ).pack(side=tk.LEFT)
                    tk.Checkbutton(
                        row_inv,
                        text='Invert lift',
                        variable=self._cf_inv_lift,
                        bg=COLOR_BG,
                        activebackground=COLOR_BG,
                        font=tkfont.Font(size=8),
                    ).pack(side=tk.LEFT, padx=(12, 0))

                    self._cf_custom_frame = tk.Frame(cf, bg=COLOR_BG)
                    tol_fr = tk.Frame(self._cf_custom_frame, bg=COLOR_BG)
                    tol_fr.pack(fill=tk.X, pady=(0, 2))
                    tk.Label(
                        tol_fr,
                        text='Custom H±  S±  V± (OpenCV units)',
                        bg=COLOR_BG,
                        fg=COLOR_TEXT_MUTED,
                        font=tkfont.Font(size=8),
                    ).pack(side=tk.LEFT)
                    tk.Label(tol_fr, text='H±', bg=COLOR_BG, font=tkfont.Font(size=8)).pack(
                        side=tk.LEFT, padx=(10, 0))
                    tk.Spinbox(
                        tol_fr,
                        from_=1,
                        to=90,
                        width=4,
                        textvariable=self._cf_dh,
                        font=tkfont.Font(size=9),
                    ).pack(side=tk.LEFT, padx=(2, 8))
                    tk.Label(tol_fr, text='S±', bg=COLOR_BG, font=tkfont.Font(size=8)).pack(
                        side=tk.LEFT)
                    tk.Spinbox(
                        tol_fr,
                        from_=5,
                        to=120,
                        width=4,
                        textvariable=self._cf_ds,
                        font=tkfont.Font(size=9),
                    ).pack(side=tk.LEFT, padx=(2, 8))
                    tk.Label(tol_fr, text='V±', bg=COLOR_BG, font=tkfont.Font(size=8)).pack(
                        side=tk.LEFT)
                    tk.Spinbox(
                        tol_fr,
                        from_=5,
                        to=120,
                        width=4,
                        textvariable=self._cf_dv,
                        font=tkfont.Font(size=9),
                    ).pack(side=tk.LEFT, padx=(2, 0))

                    self._cf_status_label = tk.Label(
                        cf,
                        text='Select a color preset, then enable tracking.',
                        bg=COLOR_BG,
                        fg=COLOR_TEXT_MUTED,
                        font=tkfont.Font(size=8),
                        wraplength=320,
                        justify=tk.LEFT,
                    )
                    self._cf_status_label.pack(anchor='w', pady=(6, 0))
                    self._on_color_preset_changed()

        for i, joint in enumerate(TELEOP_JOINTS):
            lo, hi = joint_limits(joint)
            name = JOINT_DISPLAY.get(joint, joint)
            tk.Label(
                body,
                text=name,
                width=14,
                anchor='w',
                bg=COLOR_BG,
                fg='#2d3748',
                font=tkfont.Font(size=10, weight='bold'),
            ).grid(row=row_base + i, column=0, sticky='nw', pady=(10, 0), padx=(0, 8))

            col = tk.Frame(body, bg=COLOR_BG)
            col.grid(row=row_base + i, column=1, sticky='ew', pady=(6, 0))
            col.columnconfigure(0, weight=1)

            bar = tk.Canvas(
                col,
                height=10,
                bg=COLOR_BAR_BG,
                highlightthickness=0,
                borderwidth=0,
            )
            bar.grid(row=0, column=0, sticky='ew')
            self._bar_canvas[joint] = bar
            bar.bind('<Configure>', lambda _e, j=joint: self._draw_bar(j))

            var = tk.DoubleVar(value=0.0)
            self._vars[joint] = var
            sc = tk.Scale(
                col,
                from_=lo,
                to=hi,
                orient=tk.HORIZONTAL,
                length=340,
                resolution=0.5 if joint != 'gripper' else 1.0,
                variable=var,
                command=lambda _v, j=joint: self._on_slider_moved(j),
                bg=COLOR_BG,
                troughcolor=COLOR_BAR_BG,
                activebackground=COLOR_ACCENT,
                highlightthickness=0,
            )
            sc.grid(row=1, column=0, sticky='ew', pady=(4, 0))
            sc.configure(state=tk.DISABLED)
            self._scales[joint] = sc

            vl = tk.Label(
                body,
                text=_format_value(joint, 0.0),
                width=8,
                anchor='e',
                bg=COLOR_BG,
                fg=COLOR_ACCENT,
                font=tkfont.Font(family='TkFixedFont', size=10, weight='bold'),
            )
            vl.grid(row=row_base + i, column=2, sticky='ne', pady=(14, 0), padx=(8, 0))
            self._value_labels[joint] = vl

            var.trace_add('write', lambda *_a, j=joint: self._on_var_changed(j))

        hint_row = row_base + len(TELEOP_JOINTS)
        self._hint = tk.Label(
            body,
            text='Waiting for teleop/joint_goals from follower_keyboard…',
            wraplength=480,
            justify='left',
            bg=COLOR_BG,
            fg=COLOR_TEXT_MUTED,
            font=tkfont.Font(size=9),
        )
        self._hint.grid(row=hint_row, column=0, columnspan=3, sticky='w', pady=(16, 4))

        home_row = hint_row + 1
        home_bar = tk.Frame(body, bg=COLOR_BG)
        home_bar.grid(row=home_row, column=0, columnspan=3, sticky='ew', pady=(4, 8))
        self._home_btn: tk.Button = tk.Button(
            home_bar,
            text='Home position',
            command=self._go_home,
            state=tk.DISABLED,
            bg=COLOR_ACCENT,
            fg='#ffffff',
            activebackground='#2c5282',
            activeforeground='#ffffff',
            font=tkfont.Font(size=10, weight='bold'),
            padx=18,
            pady=8,
            cursor='hand2',
            relief=tk.FLAT,
            highlightthickness=0,
        )
        self._home_btn.pack(side=tk.LEFT)
        tk.Label(
            home_bar,
            text='All joints → ROS params home_* (defaults 0).',
            bg=COLOR_BG,
            fg=COLOR_TEXT_MUTED,
            font=tkfont.Font(size=8),
            wraplength=300,
            justify='left',
        ).pack(side=tk.LEFT, padx=(14, 0), anchor='n')

        self._program_btns_need_arm: list[tk.Widget | ttk.Widget] = []
        program_row = home_row + 1
        if self._show_program_panel:
            prog = tk.LabelFrame(
                body,
                text='Program (teach & play)',
                bg=COLOR_BG,
                fg='#2d3748',
                font=tkfont.Font(size=10, weight='bold'),
                padx=8,
                pady=8,
            )
            prog.grid(row=program_row, column=0, columnspan=3, sticky='ew', pady=(8, 8))

            help_prog = tk.Label(
                prog,
                text='Move the arm with sliders, add waypoints, save a JSON file, then Play to replay.',
                bg=COLOR_BG,
                fg=COLOR_TEXT_MUTED,
                font=tkfont.Font(size=8),
                wraplength=520,
                justify='left',
            )
            help_prog.pack(anchor='w', pady=(0, 6))

            list_row = tk.Frame(prog, bg=COLOR_BG)
            list_row.pack(fill=tk.X, pady=(0, 6))
            scroll = ttk.Scrollbar(list_row)
            scroll.pack(side=tk.RIGHT, fill=tk.Y)
            self._prog_listbox = tk.Listbox(
                list_row,
                height=5,
                width=62,
                yscrollcommand=scroll.set,
                font=tkfont.Font(family='TkFixedFont', size=9),
                bg='#ffffff',
                selectmode=tk.SINGLE,
            )
            self._prog_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            scroll.config(command=self._prog_listbox.yview)

            row1 = tk.Frame(prog, bg=COLOR_BG)
            row1.pack(fill=tk.X, pady=2)
            self._prog_btn_add = tk.Button(
                row1,
                text='Add waypoint',
                command=self._program_add_waypoint,
                state=tk.DISABLED,
                bg=COLOR_ACCENT,
                fg='#ffffff',
                activebackground='#2c5282',
                font=tkfont.Font(size=9, weight='bold'),
                padx=10,
                pady=4,
                relief=tk.FLAT,
            )
            self._prog_btn_add.pack(side=tk.LEFT)
            self._program_btns_need_arm.append(self._prog_btn_add)

            self._prog_btn_remove = tk.Button(
                row1,
                text='Remove',
                command=self._program_remove_selected,
                state=tk.DISABLED,
                padx=8,
                pady=4,
            )
            self._prog_btn_remove.pack(side=tk.LEFT, padx=(6, 0))
            self._program_btns_need_arm.append(self._prog_btn_remove)

            self._prog_btn_clear = tk.Button(
                row1,
                text='Clear all',
                command=self._program_clear_all,
                state=tk.DISABLED,
                padx=8,
                pady=4,
            )
            self._prog_btn_clear.pack(side=tk.LEFT, padx=(6, 0))
            self._program_btns_need_arm.append(self._prog_btn_clear)

            tk.Label(row1, text='Step delay (ms)', bg=COLOR_BG, fg='#2d3748').pack(
                side=tk.LEFT, padx=(16, 4))
            self._prog_delay_spin = tk.Spinbox(
                row1,
                from_=200,
                to=10000,
                increment=100,
                width=6,
                font=tkfont.Font(size=9),
            )
            self._prog_delay_spin.pack(side=tk.LEFT)
            self._prog_delay_spin.delete(0, tk.END)
            self._prog_delay_spin.insert(0, str(max(200, self._program_step_delay_default)))

            row2 = tk.Frame(prog, bg=COLOR_BG)
            row2.pack(fill=tk.X, pady=4)
            self._prog_btn_save = tk.Button(
                row2,
                text='Save program…',
                command=self._program_save_file,
                state=tk.DISABLED,
                padx=10,
                pady=4,
            )
            self._prog_btn_save.pack(side=tk.LEFT)
            self._program_btns_need_arm.append(self._prog_btn_save)

            self._prog_btn_load = tk.Button(
                row2,
                text='Load program…',
                command=self._program_load_file,
                state=tk.DISABLED,
                padx=10,
                pady=4,
            )
            self._prog_btn_load.pack(side=tk.LEFT, padx=(6, 0))
            self._program_btns_need_arm.append(self._prog_btn_load)

            self._prog_btn_play = tk.Button(
                row2,
                text='Play',
                command=self._program_play,
                state=tk.DISABLED,
                bg='#276749',
                fg='#ffffff',
                activebackground='#22543d',
                font=tkfont.Font(size=9, weight='bold'),
                padx=14,
                pady=4,
                relief=tk.FLAT,
            )
            self._prog_btn_play.pack(side=tk.LEFT, padx=(16, 0))
            self._program_btns_need_arm.append(self._prog_btn_play)

            self._prog_btn_stop = tk.Button(
                row2,
                text='Stop',
                command=self._program_stop_playback,
                state=tk.DISABLED,
                padx=10,
                pady=4,
            )
            self._prog_btn_stop.pack(side=tk.LEFT, padx=(8, 0))

            self._prog_status = tk.Label(
                prog,
                text='',
                bg=COLOR_BG,
                fg=COLOR_TEXT_MUTED,
                font=tkfont.Font(size=8),
                wraplength=520,
                justify='left',
            )
            self._prog_status.pack(anchor='w', pady=(6, 0))
        else:
            self._prog_listbox = None
            self._prog_delay_spin = None
            self._prog_btn_add = None
            self._prog_btn_remove = None
            self._prog_btn_clear = None
            self._prog_btn_save = None
            self._prog_btn_load = None
            self._prog_btn_play = None
            self._prog_btn_stop = None
            self._prog_status = None

        sep = ttk.Separator(outer, orient='horizontal')
        sep.grid(row=2, column=0, columnspan=header_cols, sticky='ew', pady=(4, 0))

        footer = tk.Frame(outer, bg=COLOR_BG)
        footer.grid(row=3, column=0, columnspan=header_cols, sticky='ew', pady=(10, 0))
        foot_right = tk.Frame(footer, bg=COLOR_BG)
        foot_right.pack(anchor='e')
        tk.Label(
            foot_right,
            text=f'os101_teleop v{_PKG_VERSION} · Developed by Ali Barenji',
            bg=COLOR_BG,
            fg=COLOR_TEXT_MUTED,
            font=tkfont.Font(size=9, slant='italic'),
        ).pack(anchor='e')
        if self._show_lab_link:
            link_font = tkfont.Font(size=9, underline=True)
            lab_link = tk.Label(
                foot_right,
                text='ARISE Lab — New Mexico Tech',
                bg=COLOR_BG,
                fg=COLOR_ACCENT,
                cursor='hand2',
                font=link_font,
            )
            lab_link.pack(anchor='e', pady=(2, 0))

            def _open_lab_site(_event: Any = None) -> None:
                try:
                    webbrowser.open(self._lab_website_url, new=1)
                except OSError as exc:
                    self.get_logger().warn(f'Could not open browser: {exc}')

            lab_link.bind('<Button-1>', _open_lab_site)

        self._root.protocol('WM_DELETE_WINDOW', self._on_close)
        self._ros_spin_ms = 20
        self._root.after(self._ros_spin_ms, self._spin_ros_tick)

        self.get_logger().info(
            f'os101_teleop {_PKG_VERSION}: JointState -> "{targets}", goals "{goals}". '
            'Close window to exit.'
        )
        if self._show_camera:
            self.get_logger().info(
                f'Camera panel: subscribe "{cam_topic}" (max width {self._camera_max_width}px).'
            )
        if self._show_color_follow:
            if self._cf_has_cv2:
                self.get_logger().info(
                    f'Color follow: OpenCV OK; default preset '
                    f'"{preset_ui_label(self._cf_preset_default_key)}"; ~{self._cf_hz:.1f} Hz, '
                    f'k_pan={self._cf_k_pan} k_lift={self._cf_k_lift} k_elbow={self._cf_k_elbow}.'
                )
            else:
                self.get_logger().warn(
                    'Color follow needs OpenCV: pip install opencv-python-headless …'
                )
        if self._show_port_selector:
            self.get_logger().info(
                f'Port selector targets node "{self._teleop_node_name}" parameter serial_port.'
            )
            self._root.after(600, self._fetch_active_serial_port_once)
        if self._show_camera_selector:
            self.get_logger().info(
                f'Camera index selector sets parameter camera_index on "{self._teleop_node_name}".'
            )
            self._root.after(650, self._fetch_active_camera_index_once)

    def _port_client(self) -> AsyncParameterClient:
        if self._port_param_client is None:
            self._port_param_client = AsyncParameterClient(self, self._teleop_node_name)
        return self._port_param_client

    def _spin_until_future(self, future: Any) -> None:
        while rclpy.ok() and self._root.winfo_exists() and not future.done():
            rclpy.spin_once(self, timeout_sec=0.05)

    def _refresh_usb_ports(self) -> None:
        if self._port_combo is None:
            return
        vals = _scan_usb_devices()
        self._port_combo['values'] = vals
        cur = self._port_combo.get().strip()
        if not cur and vals:
            self._port_combo.set(vals[0])

    def _apply_usb_port(self) -> None:
        if self._port_combo is None or self._port_status is None:
            return
        port = self._port_combo.get().strip()
        if not port:
            self._port_status.configure(text='Choose or type a device path.', fg='#c53030')
            return
        cli = self._port_client()
        if not cli.wait_for_services(timeout_sec=3.0):
            self._port_status.configure(
                text=f'Cannot reach "{self._teleop_node_name}". Start follower_keyboard.',
                fg='#c53030',
            )
            return
        fut = cli.set_parameters(
            [Parameter('serial_port', Parameter.Type.STRING, port)])
        self._spin_until_future(fut)
        resp = fut.result() if fut.done() else None
        ok = resp is not None and all(r.successful for r in resp.results)
        if ok:
            self._port_status.configure(
                text=f'Port set to {port}. Reconnect runs on next teleop tick.',
                fg='#276749',
            )
            self.get_logger().info(f'Requested serial_port={port} on {self._teleop_node_name}.')
        else:
            reason = ''
            if resp is not None and resp.results:
                reason = (resp.results[0].reason or '').strip()
            self._port_status.configure(
                text=f'Parameter rejected: {reason or "unknown"}',
                fg='#c53030',
            )

    def _fetch_active_serial_port_once(self) -> None:
        if self._port_combo is None:
            return
        cli = self._port_client()
        if not cli.wait_for_services(timeout_sec=0.5):
            return
        try:
            fut = cli.get_parameters(['serial_port'])
            self._spin_until_future(fut)
            if not fut.done():
                return
            g = fut.result()
            if not g.values:
                return
            v = g.values[0].string_value
            if isinstance(v, str) and v.strip():
                self._port_combo.set(v.strip())
        except (ValueError, TypeError, RuntimeError):
            pass

    def _refresh_camera_indices(self) -> None:
        if self._cam_index_combo is None:
            return
        vals = _probe_opencv_camera_indices(self._camera_probe_max)
        self._cam_index_combo['values'] = vals
        cur = self._cam_index_combo.get().strip()
        if cur not in vals and vals:
            self._cam_index_combo.set(vals[0])
        if self._cam_index_status is not None:
            self._cam_index_status.configure(
                text=f'Probe: {", ".join(vals)} (cv2 open check)',
                fg=COLOR_TEXT_MUTED,
            )

    def _apply_camera_index(self) -> None:
        if self._cam_index_combo is None or self._cam_index_status is None:
            return
        raw = self._cam_index_combo.get().strip()
        try:
            idx = int(raw, 10)
        except ValueError:
            self._cam_index_status.configure(text='Enter a non-negative integer index.', fg='#c53030')
            return
        if idx < 0:
            self._cam_index_status.configure(text='camera_index must be >= 0.', fg='#c53030')
            return
        cli = self._port_client()
        if not cli.wait_for_services(timeout_sec=3.0):
            self._cam_index_status.configure(
                text=f'Cannot reach "{self._teleop_node_name}". Start follower_keyboard.',
                fg='#c53030',
            )
            return
        fut = cli.set_parameters(
            [Parameter('camera_index', Parameter.Type.INTEGER, idx)])
        self._spin_until_future(fut)
        resp = fut.result() if fut.done() else None
        ok = resp is not None and all(r.successful for r in resp.results)
        if ok:
            self._cam_index_status.configure(
                text=f'camera_index={idx}. Reconnect runs on next teleop tick.',
                fg='#276749',
            )
            self.get_logger().info(
                f'Requested camera_index={idx} on {self._teleop_node_name}.')
        else:
            reason = ''
            if resp is not None and resp.results:
                reason = (resp.results[0].reason or '').strip()
            self._cam_index_status.configure(
                text=f'Parameter rejected: {reason or "unknown"}',
                fg='#c53030',
            )

    def _fetch_active_camera_index_once(self) -> None:
        if self._cam_index_combo is None:
            return
        cli = self._port_client()
        if not cli.wait_for_services(timeout_sec=0.5):
            return
        try:
            fut = cli.get_parameters(['camera_index'])
            self._spin_until_future(fut)
            if not fut.done():
                return
            g = fut.result()
            if not g.values:
                return
            v = g.values[0]
            iv = getattr(v, 'integer_value', None)
            if iv is not None:
                self._cam_index_combo.set(str(int(iv)))
        except (ValueError, TypeError, RuntimeError):
            pass

    def _on_camera_image(self, msg: Image) -> None:
        need = msg.height * msg.step
        blob = bytes(msg.data[:need]) if len(msg.data) >= need else b''
        with self._img_lock:
            self._latest_image = (msg.width, msg.height, msg.step, msg.encoding, blob)

    def _update_camera_frame(self) -> None:
        if not self._show_camera or self._cam_label is None:
            return
        with self._img_lock:
            snap = self._latest_image
        if not snap:
            return
        w, h, step, enc, raw = snap
        pil = _pil_from_ros_image(w, h, step, enc, raw, self._camera_max_width)
        if pil is None:
            if not self._cam_warned_encoding:
                self.get_logger().warn(
                    f'Camera: unsupported or bad frame (encoding={enc!r}); expected rgb8/bgr8/mono8.'
                )
                self._cam_warned_encoding = True
            return

        disp = pil.copy()
        rw, rh = disp.size
        rgb_np = np.asarray(pil, dtype=np.uint8)
        if rgb_np.ndim == 3 and rgb_np.shape[2] >= 3:
            self._rgb_for_track = np.ascontiguousarray(rgb_np[:, :, :3])
        else:
            self._rgb_for_track = None

        self._last_centroid = None
        if (
            self._show_color_follow
            and self._cf_has_cv2
            and self._color_follow_ready()
            and self._rgb_for_track is not None
        ):
            pkey = self._get_cf_preset_key()
            try:
                if pkey == 'custom':
                    h0, s0, v0 = self._hsv_pick
                    win = HsvWindow(
                        h0,
                        s0,
                        v0,
                        int(self._cf_dh.get()),
                        int(self._cf_ds.get()),
                        int(self._cf_dv.get()),
                    )
                    cent, area, _mask = find_color_blob_centroid(
                        self._rgb_for_track,
                        'custom',
                        max(50, self._cf_min_area),
                        custom_window=win,
                    )
                else:
                    cent, area, _mask = find_color_blob_centroid(
                        self._rgb_for_track,
                        pkey,
                        max(50, self._cf_min_area),
                    )
                self._last_centroid = cent
                self._last_track_area = area
            except (RuntimeError, ValueError, tk.TclError) as exc:
                self.get_logger().warn(f'Color track: {exc}')

        draw = ImageDraw.Draw(disp)
        cx0, cy0 = rw // 2, rh // 2
        cross = '#00ff88'
        draw.line((cx0 - 14, cy0, cx0 + 14, cy0), fill=cross, width=1)
        draw.line((cx0, cy0 - 14, cx0, cy0 + 14), fill=cross, width=1)
        if self._last_centroid is not None:
            bx, by = int(self._last_centroid[0]), int(self._last_centroid[1])
            r = 7
            draw.ellipse((bx - r, by - r, bx + r, by + r), outline='#ff3366', width=2)

        if self._cf_status_label is not None:
            if not self._color_follow_ready():
                txt = (
                    'Choose "Custom", pick a pixel on the camera, then enable tracking.'
                )
            elif self._last_centroid is None:
                if self._get_cf_preset_key() == 'custom':
                    txt = (
                        f'No blob (≥{self._cf_min_area} px). Widen H/S/V or pick again.'
                    )
                else:
                    lbl = self._cf_preset_var.get()
                    txt = (
                        f'No {lbl} blob (≥{self._cf_min_area} px). Try lighting or Custom.'
                    )
            else:
                bx, by = self._last_centroid
                txt = (
                    f'Blob center ≈ ({bx:.0f},{by:.0f})  area={self._last_track_area}px'
                )
            try:
                self._cf_status_label.configure(text=txt)
            except tk.TclError:
                pass

        self._photo_ref = ImageTk.PhotoImage(disp)
        self._cam_label.configure(image=self._photo_ref, text='', padx=0, pady=0)

    def _on_var_changed(self, joint: str) -> None:
        try:
            val = self._vars[joint].get()
        except tk.TclError:
            return
        self._value_labels[joint].configure(text=_format_value(joint, val))
        self._draw_bar(joint)

    def _draw_bar(self, joint: str) -> None:
        c = self._bar_canvas.get(joint)
        if c is None:
            return
        try:
            val = self._vars[joint].get()
        except tk.TclError:
            return
        lo, hi = joint_limits(joint)
        span = hi - lo if hi != lo else 1.0
        t = (val - lo) / span
        t = max(0.0, min(1.0, t))

        c.delete('bar')
        w = max(c.winfo_width(), 2)
        h = max(c.winfo_height(), 4)
        fill_w = max(2, int(t * w))
        c.create_rectangle(0, 0, fill_w, h, fill=COLOR_ACCENT, outline='', tags='bar')
        # subtle dim track for remaining range
        if fill_w < w:
            c.create_rectangle(
                fill_w, 0, w, h, fill=COLOR_ACCENT_DIM, outline='', tags='bar')

    def _note_slider_user_input(self) -> None:
        """Ignore joint_goals updates while the user moves a slider (Tk Scale is poor at drag events)."""
        self._dragging = True
        if self._drag_clear_after_id is not None:
            try:
                self._root.after_cancel(self._drag_clear_after_id)
            except (tk.TclError, ValueError):
                pass
        self._drag_clear_after_id = self._root.after(
            self._drag_debounce_ms, self._end_slider_user_input)

    def _end_slider_user_input(self) -> None:
        self._dragging = False
        self._drag_clear_after_id = None

    def _cancel_debounce_timer(self) -> None:
        if self._drag_clear_after_id is not None:
            try:
                self._root.after_cancel(self._drag_clear_after_id)
            except (tk.TclError, ValueError):
                pass
            self._drag_clear_after_id = None
        self._dragging = False

    def _read_home_value(self, joint: str) -> float:
        return float(
            self.get_parameter(f'home_{joint}').get_parameter_value().double_value)

    def _go_home(self) -> None:
        if not self._armed:
            return
        self._note_slider_user_input()
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        for joint in TELEOP_JOINTS:
            lo, hi = joint_limits(joint)
            v = max(lo, min(hi, self._read_home_value(joint)))
            self._vars[joint].set(v)
            msg.name.append(joint)
            msg.position.append(v)
        self._pub.publish(msg)
        self.get_logger().info('Published home position for all joints.')

    def _publish_joint(self, joint: str) -> None:
        if not self._armed:
            return
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name.append(joint)
        msg.position.append(float(self._vars[joint].get()))
        self._pub.publish(msg)

    def _on_slider_moved(self, joint: str) -> None:
        self._note_slider_user_input()
        self._publish_joint(joint)

    def _arm_sliders(self) -> None:
        if self._armed:
            return
        self._armed = True
        for sc in self._scales.values():
            sc.configure(state=tk.NORMAL)
        self._home_btn.configure(state=tk.NORMAL)
        if self._show_program_panel:
            for w in self._program_btns_need_arm:
                w.configure(state=tk.NORMAL)
        self._sync_cf_pick_button_state()
        self._refresh_color_follow_scale_lock()
        self._hint.configure(
            text='Sliders armed: each move publishes that joint. Keyboard teleop still works.',
            fg='#2d3748',
        )

    def _on_joint_goals(self, msg: JointState) -> None:
        if not msg.name:
            return
        if not any(n in self._vars for n in msg.name):
            return
        if self._playback_active:
            return
        if self._dragging:
            return
        color_lock = (
            self._show_color_follow and self._cf_has_cv2 and self._cf_enable.get())
        idx = {n: i for i, n in enumerate(msg.name)}
        for joint in TELEOP_JOINTS:
            if color_lock and joint in COLOR_FOLLOW_JOINTS:
                continue
            if joint not in idx:
                continue
            pi = idx[joint]
            if pi >= len(msg.position):
                continue
            pos = float(msg.position[pi])
            lo, hi = joint_limits(joint)
            pos = max(lo, min(hi, pos))
            var = self._vars[joint]
            if abs(var.get() - pos) < 0.05:
                continue
            var.set(pos)
        self._arm_sliders()

    def _get_cf_preset_key(self) -> str:
        return self._cf_preset_var.get().strip().lower()

    def _color_follow_ready(self) -> bool:
        return self._get_cf_preset_key() != 'custom' or self._color_picked

    def _sync_cf_pick_button_state(self) -> None:
        if self._cf_pick_btn is None:
            return
        if not self._armed or not self._cf_has_cv2:
            self._cf_pick_btn.configure(state=tk.DISABLED)
            return
        if self._get_cf_preset_key() == 'custom':
            self._cf_pick_btn.configure(state=tk.NORMAL)
        else:
            self._cf_pick_btn.configure(state=tk.DISABLED)

    def _on_color_preset_changed(self) -> None:
        if self._cf_custom_frame is None:
            return
        if self._get_cf_preset_key() == 'custom':
            self._cf_custom_frame.pack(fill=tk.X, pady=(4, 0))
        else:
            self._cf_custom_frame.pack_forget()
            self._pick_color_pending = False
        self._sync_cf_pick_button_state()
        if self._cf_pick_btn is not None and self._get_cf_preset_key() != 'custom':
            self._cf_pick_btn.configure(text='Pick color from camera…')

    def _refresh_color_follow_scale_lock(self) -> None:
        follow = (
            self._show_color_follow and self._cf_has_cv2 and self._cf_enable.get())
        for joint in COLOR_FOLLOW_JOINTS:
            sc = self._scales.get(joint)
            if sc is None:
                continue
            if follow:
                sc.configure(state=tk.DISABLED)
            else:
                sc.configure(state=tk.NORMAL if self._armed else tk.DISABLED)

    def _on_color_follow_toggle(self) -> None:
        if not self._cf_has_cv2:
            self._cf_enable.set(False)
            return
        if self._cf_enable.get() and not self._color_follow_ready():
            self._cf_enable.set(False)
            if self._cf_status_label is not None:
                self._cf_status_label.configure(
                    text='For Custom mode, pick a pixel on the camera first.',
                    fg='#c53030',
                )
            return
        self._refresh_color_follow_scale_lock()
        if self._cf_enable.get():
            self._last_color_control = 0.0
            self.get_logger().info(
                'Color follow enabled: pan/lift/elbow sliders locked; disable to edit them.'
            )
        else:
            self.get_logger().info('Color follow disabled.')

    def _start_pick_color(self) -> None:
        if (
            not self._armed
            or not self._cf_has_cv2
            or self._cf_pick_btn is None
            or self._get_cf_preset_key() != 'custom'
        ):
            return
        self._pick_color_pending = True
        self._cf_pick_btn.configure(text='Click on camera…')

    def _on_cam_image_click(self, event: tk.Event) -> None:
        if not self._pick_color_pending or self._rgb_for_track is None:
            return
        x, y = int(event.x), int(event.y)
        h, w, _ = self._rgb_for_track.shape
        if not (0 <= x < w and 0 <= y < h):
            return
        r = int(self._rgb_for_track[y, x, 0])
        g = int(self._rgb_for_track[y, x, 1])
        b = int(self._rgb_for_track[y, x, 2])
        try:
            h0, s0, v0 = rgb_pixel_to_hsv(r, g, b)
        except RuntimeError as exc:
            self.get_logger().error(str(exc))
            return
        self._hsv_pick = (h0, s0, v0)
        self._color_picked = True
        self._pick_color_pending = False
        if self._cf_pick_btn is not None:
            self._cf_pick_btn.configure(text='Pick color from camera…')
        self.get_logger().info(f'Picked color OpenCV HSV: H={h0} S={s0} V={v0} (RGB {r},{g},{b})')

    def _color_follow_control_tick(self, now: float) -> None:
        if not self._show_color_follow or not self._cf_has_cv2:
            return
        if not self._cf_enable.get():
            return
        if not self._armed or self._playback_active or self._dragging:
            return
        if not self._color_follow_ready() or self._rgb_for_track is None:
            return
        if now - self._last_color_control < self._cf_period_s:
            return
        self._last_color_control = now
        if self._last_centroid is None:
            return
        hh, ww, _ = self._rgb_for_track.shape
        cx, cy = self._last_centroid
        ex = (cx - ww * 0.5) / max(ww * 0.5, 1.0)
        ey = (cy - hh * 0.5) / max(hh * 0.5, 1.0)
        if self._cf_inv_pan.get():
            ex = -ex
        if self._cf_inv_lift.get():
            ey = -ey

        def nudge(cur: float, gain: float, err: float) -> float:
            d = gain * err
            d = max(-self._cf_max_step, min(self._cf_max_step, d))
            return cur + d

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        pairs = (
            ('shoulder_pan', self._cf_k_pan, ex),
            ('shoulder_lift', self._cf_k_lift, ey),
            ('elbow_flex', self._cf_k_elbow, ey * 0.65),
        )
        for joint, kg, err in pairs:
            lo, hi = joint_limits(joint)
            cur = float(self._vars[joint].get())
            nv = max(lo, min(hi, nudge(cur, kg, err)))
            self._vars[joint].set(nv)
            msg.name.append(joint)
            msg.position.append(nv)
        if msg.name:
            self._pub.publish(msg)

    def _spin_ros_tick(self) -> None:
        rclpy.spin_once(self, timeout_sec=0.0)
        now = time.monotonic()
        if self._show_camera:
            if now - self._last_cam_draw >= self._cam_period_s:
                self._last_cam_draw = now
                try:
                    self._update_camera_frame()
                except (tk.TclError, ValueError, OSError):
                    pass
        try:
            self._color_follow_control_tick(now)
        except (tk.TclError, ValueError, TypeError, RuntimeError):
            pass
        if rclpy.ok() and self._root.winfo_exists():
            self._root.after(self._ros_spin_ms, self._spin_ros_tick)

    def _program_keyframe_dict(self) -> dict[str, float]:
        return {j: float(self._vars[j].get()) for j in TELEOP_JOINTS}

    def _program_list_refresh(self) -> None:
        if self._prog_listbox is None:
            return
        self._prog_listbox.delete(0, tk.END)
        for i, kf in enumerate(self._program_keyframes):
            parts = [f'{j[:6]}={kf[j]:.1f}' for j in TELEOP_JOINTS[:4]]
            tail = ' …' if len(TELEOP_JOINTS) > 4 else ''
            self._prog_listbox.insert(tk.END, f'#{i}  ' + ' '.join(parts) + tail)

    def _program_add_waypoint(self) -> None:
        if not self._armed or self._playback_active:
            return
        self._program_keyframes.append(self._program_keyframe_dict())
        self._program_list_refresh()
        if self._prog_status is not None:
            self._prog_status.configure(
                text=f'Added waypoint #{len(self._program_keyframes) - 1}.', fg='#2d3748')

    def _program_remove_selected(self) -> None:
        if self._prog_listbox is None or self._playback_active:
            return
        sel = self._prog_listbox.curselection()
        if not sel:
            if self._prog_status is not None:
                self._prog_status.configure(text='Select a row to remove.', fg='#c53030')
            return
        i = int(sel[0])
        if 0 <= i < len(self._program_keyframes):
            del self._program_keyframes[i]
            self._program_list_refresh()
            if self._prog_status is not None:
                self._prog_status.configure(text=f'Removed waypoint #{i}.', fg='#2d3748')

    def _program_clear_all(self) -> None:
        if self._playback_active:
            return
        self._program_keyframes.clear()
        self._program_list_refresh()
        if self._prog_status is not None:
            self._prog_status.configure(text='Cleared all waypoints.', fg='#2d3748')

    def _program_read_delay_ms(self) -> int:
        if self._prog_delay_spin is None:
            return max(200, self._program_step_delay_default)
        try:
            v = int(float(self._prog_delay_spin.get()))
            return max(200, min(60000, v))
        except (tk.TclError, ValueError, TypeError):
            return max(200, self._program_step_delay_default)

    def _program_save_file(self) -> None:
        if not self._armed or self._playback_active:
            return
        path = tkfiledialog.asksaveasfilename(
            parent=self._root,
            title='Save program',
            defaultextension='.json',
            filetypes=[('JSON program', '*.json'), ('All files', '*.*')],
        )
        if not path:
            return
        doc = {
            'format': PROGRAM_FILE_FORMAT,
            'version': PROGRAM_VERSION,
            'app_version': _PKG_VERSION,
            'step_delay_ms': self._program_read_delay_ms(),
            'keyframes': self._program_keyframes,
        }
        try:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(doc, f, indent=2)
            if self._prog_status is not None:
                self._prog_status.configure(text=f'Saved {len(self._program_keyframes)} waypoints.', fg='#276749')
            self.get_logger().info(f'Saved program to {path}')
        except OSError as exc:
            if self._prog_status is not None:
                self._prog_status.configure(text=f'Save failed: {exc}', fg='#c53030')

    def _program_load_file(self) -> None:
        if not self._armed or self._playback_active:
            return
        path = tkfiledialog.askopenfilename(
            parent=self._root,
            title='Load program',
            filetypes=[('JSON program', '*.json'), ('All files', '*.*')],
        )
        if not path:
            return
        try:
            with open(path, encoding='utf-8') as f:
                doc = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            if self._prog_status is not None:
                self._prog_status.configure(text=f'Load failed: {exc}', fg='#c53030')
            return
        if doc.get('format') != PROGRAM_FILE_FORMAT:
            if self._prog_status is not None:
                self._prog_status.configure(text='Not a valid os101_teleop program file.', fg='#c53030')
            return
        kfs = doc.get('keyframes')
        if not isinstance(kfs, list) or not kfs:
            if self._prog_status is not None:
                self._prog_status.configure(text='Program has no keyframes.', fg='#c53030')
            return
        loaded: list[dict[str, float]] = []
        for raw in kfs:
            if not isinstance(raw, dict):
                continue
            kf: dict[str, float] = {}
            ok = True
            for j in TELEOP_JOINTS:
                if j not in raw:
                    ok = False
                    break
                try:
                    lo, hi = joint_limits(j)
                    v = float(raw[j])
                    kf[j] = max(lo, min(hi, v))
                except (TypeError, ValueError):
                    ok = False
                    break
            if ok:
                loaded.append(kf)
        if not loaded:
            if self._prog_status is not None:
                self._prog_status.configure(text='Could not parse any valid keyframes.', fg='#c53030')
            return
        self._program_keyframes = loaded
        self._program_list_refresh()
        delay = doc.get('step_delay_ms')
        if self._prog_delay_spin is not None and isinstance(delay, (int, float)):
            self._prog_delay_spin.delete(0, tk.END)
            self._prog_delay_spin.insert(0, str(int(delay)))
        if self._prog_status is not None:
            self._prog_status.configure(
                text=f'Loaded {len(loaded)} waypoints from file.', fg='#276749')
        self.get_logger().info(f'Loaded program from {path} ({len(loaded)} keyframes)')

    def _publish_full_keyframe(self, kf: dict[str, float]) -> None:
        if not self._armed:
            return
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        for joint in TELEOP_JOINTS:
            msg.name.append(joint)
            msg.position.append(float(kf[joint]))
        self._pub.publish(msg)

    def _apply_keyframe_to_sliders(self, kf: dict[str, float]) -> None:
        for joint in TELEOP_JOINTS:
            self._vars[joint].set(float(kf[joint]))

    def _program_set_editing_enabled(self, enabled: bool) -> None:
        st = tk.NORMAL if enabled else tk.DISABLED
        for w in self._program_btns_need_arm:
            w.configure(state=st)
        if self._prog_delay_spin is not None:
            self._prog_delay_spin.configure(state=st if enabled else tk.DISABLED)

    def _program_play(self) -> None:
        if not self._armed or self._playback_active:
            return
        if not self._program_keyframes:
            if self._prog_status is not None:
                self._prog_status.configure(text='Add waypoints or load a program first.', fg='#c53030')
            return
        self._playback_active = True
        self._program_set_editing_enabled(False)
        if self._prog_btn_stop is not None:
            self._prog_btn_stop.configure(state=tk.NORMAL)
        delay = self._program_read_delay_ms()
        if self._prog_status is not None:
            self._prog_status.configure(
                text=f'Playing {len(self._program_keyframes)} waypoints ({delay} ms each)…',
                fg='#2d3748')
        self.get_logger().info(f'Program playback: {len(self._program_keyframes)} steps, {delay} ms delay.')
        self._program_play_index(0, delay)

    def _program_play_index(self, index: int, delay_ms: int) -> None:
        if not self._playback_active or not self._root.winfo_exists():
            return
        if index >= len(self._program_keyframes):
            self._program_finish_playback()
            return
        kf = self._program_keyframes[index]
        self._apply_keyframe_to_sliders(kf)
        self._publish_full_keyframe(kf)
        self._playback_after_id = self._root.after(
            delay_ms, lambda: self._program_play_index(index + 1, delay_ms))

    def _program_finish_playback(self) -> None:
        self._playback_active = False
        self._playback_after_id = None
        self._program_set_editing_enabled(True)
        if self._prog_btn_stop is not None:
            self._prog_btn_stop.configure(state=tk.DISABLED)
        if self._prog_status is not None:
            self._prog_status.configure(text='Playback finished.', fg='#276749')

    def _program_stop_playback(self) -> None:
        if self._playback_after_id is not None:
            try:
                self._root.after_cancel(self._playback_after_id)
            except (tk.TclError, ValueError):
                pass
            self._playback_after_id = None
        if self._playback_active:
            self._playback_active = False
            self._program_set_editing_enabled(True)
            if self._prog_btn_stop is not None:
                self._prog_btn_stop.configure(state=tk.DISABLED)
            if self._prog_status is not None:
                self._prog_status.configure(text='Playback stopped.', fg='#c53030')
            self.get_logger().info('Program playback stopped by user.')

    def _on_close(self) -> None:
        self._program_stop_playback()
        self._cancel_debounce_timer()
        self.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        self._root.destroy()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    ui = FollowerUiNode()
    try:
        ui._root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if ui._root.winfo_exists():
                ui._root.destroy()
        except tk.TclError:
            pass
        if rclpy.ok():
            ui.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
