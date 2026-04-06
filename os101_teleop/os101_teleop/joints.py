#!/usr/bin/env python3

"""
Shared SO-101 teleop joint metadata for keyboard, UI, and saved programs.

Single source for key bindings, joint order, display labels, and slider limits.
"""

from __future__ import annotations

# (keys, joint_name, sign) — +1 means first key increases value
JOINT_KEYS: tuple[tuple[tuple[str, str], str, float], ...] = (
    (('w', 's'), 'shoulder_lift', 1.0),
    (('a', 'd'), 'shoulder_pan', 1.0),
    (('r', 'f'), 'elbow_flex', 1.0),
    (('t', 'g'), 'wrist_flex', 1.0),
    (('y', 'h'), 'wrist_roll', 1.0),
    (('o', 'l'), 'gripper', 1.0),
)

TELEOP_JOINTS: list[str] = [j for _, j, _ in JOINT_KEYS]

JOINT_DISPLAY: dict[str, str] = {
    'shoulder_lift': 'Shoulder lift',
    'shoulder_pan': 'Shoulder pan',
    'elbow_flex': 'Elbow',
    'wrist_flex': 'Wrist flex',
    'wrist_roll': 'Wrist roll',
    'gripper': 'Gripper',
}


def joint_limits(joint: str) -> tuple[float, float]:
    """Slider / command limits: degrees for arm joints, 0–100 for gripper."""
    if joint == 'gripper':
        return 0.0, 100.0
    return -180.0, 180.0
