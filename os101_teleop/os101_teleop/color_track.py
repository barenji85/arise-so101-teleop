#!/usr/bin/env python3

"""
HSV / brightness blob detection for camera-guided joint steering (OpenCV when available).

Returns centroid of the largest matching region in image coordinates (pixel space).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import cv2  # type: ignore

    _HAS_CV2 = True
except ImportError:
    cv2 = None  # type: ignore
    _HAS_CV2 = False


def opencv_available() -> bool:
    return _HAS_CV2


@dataclass(frozen=True)
class HsvWindow:
    """OpenCV HSV: H 0–179, S and V 0–255."""

    h0: int
    s0: int
    v0: int
    dh: int
    ds: int
    dv: int


# Named presets (tuned for typical webcam lighting; user can use Custom + pick for fine tuning).
COLOR_PRESETS: dict[str, HsvWindow | tuple[str, int, int]] = {
    # (white uses achromatic mask: key 'white' -> tuple marker)
    'white': ('bright', 60, 175),  # s_max, v_min — low saturation, high brightness
    'red': HsvWindow(0, 150, 150, 14, 105, 105),
    'yellow': HsvWindow(30, 160, 200, 18, 100, 80),
    'blue': HsvWindow(105, 150, 150, 22, 105, 105),
    'green': HsvWindow(60, 130, 130, 32, 110, 110),
    'orange': HsvWindow(12, 175, 200, 14, 95, 90),
    'purple': HsvWindow(135, 120, 120, 18, 100, 100),
}

PRESET_DISPLAY_ORDER: tuple[str, ...] = (
    'White',
    'Red',
    'Yellow',
    'Blue',
    'Green',
    'Orange',
    'Purple',
    'Custom',
)


def normalize_preset_name(name: str) -> str:
    k = name.strip().lower()
    if k == 'custom':
        return 'custom'
    if k in COLOR_PRESETS:
        return k
    return 'blue'


def preset_ui_label(key: str) -> str:
    """Label string matching the follower_ui combobox (title case)."""
    k = normalize_preset_name(key)
    return 'Custom' if k == 'custom' else k.title()


def rgb_pixel_to_hsv(r: int, g: int, b: int) -> tuple[int, int, int]:
    """OpenCV HSV: H 0–179, S,V 0–255."""
    if not _HAS_CV2:
        raise RuntimeError(
            'OpenCV (cv2) is required for color tracking. '
            "pip install opencv-python-headless --user --break-system-packages"
        )
    px = np.uint8([[[r, g, b]]])
    hsv = cv2.cvtColor(px, cv2.COLOR_RGB2HSV)
    h, s, v = int(hsv[0, 0, 0]), int(hsv[0, 0, 1]), int(hsv[0, 0, 2])
    return h, s, v


def _centroid_from_mask(
    mask: np.ndarray,
    min_area: int,
) -> tuple[tuple[float, float] | None, int]:
    if not _HAS_CV2:
        raise RuntimeError('OpenCV (cv2) is required for color tracking.')
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0
    best = max(contours, key=cv2.contourArea)
    area = int(cv2.contourArea(best))
    if area < min_area:
        return None, area
    m = cv2.moments(best)
    if m['m00'] <= 1e-6:
        return None, area
    cx = float(m['m10'] / m['m00'])
    cy = float(m['m01'] / m['m00'])
    return (cx, cy), area


def _mask_hsv_window(rgb: np.ndarray, w: HsvWindow) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h_ch = hsv[..., 0].astype(np.int16)
    s_ch = hsv[..., 1].astype(np.int16)
    v_ch = hsv[..., 2].astype(np.int16)
    dh_i = int(w.dh)
    d_h = np.abs(h_ch - int(w.h0))
    d_h = np.minimum(d_h, 180 - d_h)
    hue_ok = d_h <= dh_i
    s_ok = (s_ch >= int(w.s0) - int(w.ds)) & (s_ch <= int(w.s0) + int(w.ds))
    v_ok = (v_ch >= int(w.v0) - int(w.dv)) & (v_ch <= int(w.v0) + int(w.dv))
    return ((hue_ok & s_ok & v_ok).astype(np.uint8) * 255)


def _mask_white(rgb: np.ndarray, s_max: int, v_min: int) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s_ch = hsv[..., 1].astype(np.int16)
    v_ch = hsv[..., 2].astype(np.int16)
    return ((s_ch <= int(s_max)) & (v_ch >= int(v_min))).astype(np.uint8) * 255


def find_largest_color_centroid(
    rgb: np.ndarray,
    h0: int,
    s0: int,
    v0: int,
    dh: int,
    ds: int,
    dv: int,
    min_area: int,
) -> tuple[tuple[float, float] | None, int, np.ndarray | None]:
    """Custom HSV window (same as single HsvWindow)."""
    return find_color_blob_centroid(
        rgb, 'custom', min_area, custom_window=HsvWindow(h0, s0, v0, dh, ds, dv))


def find_color_blob_centroid(
    rgb: np.ndarray,
    preset_key: str,
    min_area: int,
    *,
    custom_window: HsvWindow | None = None,
) -> tuple[tuple[float, float] | None, int, np.ndarray | None]:
    """
    preset_key: 'white'|'red'|…|'custom' (lowercase).
    For 'custom', pass custom_window from picked pixel + UI tolerances.
    """
    if not _HAS_CV2:
        raise RuntimeError('OpenCV (cv2) is required for color tracking.')
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('rgb must be HxWx3')
    if not rgb.flags['C_CONTIGUOUS']:
        rgb = np.ascontiguousarray(rgb)

    key = normalize_preset_name(preset_key)
    if key == 'custom':
        if custom_window is None:
            raise ValueError('custom_window required for custom preset')
        mask = _mask_hsv_window(rgb, custom_window)
    else:
        spec = COLOR_PRESETS[key]
        if isinstance(spec, tuple) and spec[0] == 'bright':
            _, s_max, v_min = spec
            mask = _mask_white(rgb, s_max, v_min)
        else:
            mask = _mask_hsv_window(rgb, spec)  # type: ignore[arg-type]

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cent, area = _centroid_from_mask(mask, max(50, min_area))
    return cent, area, mask
