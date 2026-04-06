#!/usr/bin/env python3

"""
Subscribe to sensor_msgs/Image (default rgb8 from follower_keyboard) and show with OpenCV.

Requires OpenCV for Python: pip install opencv-python
  or: sudo apt install python3-opencv

Press Q in the image window or Ctrl+C in the terminal to exit.
"""

from __future__ import annotations

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

from os101_teleop._version import __version__ as _PKG_VERSION

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        'OpenCV is required. Install with: pip install opencv-python '
        'or sudo apt install python3-opencv'
    ) from exc


class CameraCvViewNode(Node):
    """Display /camera/image_raw (or custom topic) in an OpenCV window."""

    def __init__(self) -> None:
        super().__init__('camera_cv_view')
        self.declare_parameter('topic', 'camera/image_raw')
        topic = self.get_parameter('topic').get_parameter_value().string_value
        self._latest: Image | None = None
        self._warned_encoding = False
        self.create_subscription(Image, topic, self._image_cb, 10)
        self.create_timer(1.0 / 30.0, self._tick)
        self.get_logger().info(
            f'os101_teleop {_PKG_VERSION} — camera_cv_view: topic "{topic}" '
            '(press Q in window to quit).'
        )

    def _image_cb(self, msg: Image) -> None:
        self._latest = msg

    def _tick(self) -> None:
        msg = self._latest
        if msg is None:
            return
        enc = msg.encoding
        if enc != 'rgb8' and not self._warned_encoding:
            self.get_logger().warn(
                f'Expected rgb8, got {enc!r}; colors may look wrong.')
            self._warned_encoding = True

        need = msg.height * msg.step
        if len(msg.data) < need:
            return

        arr = np.frombuffer(bytes(msg.data), dtype=np.uint8, count=need)
        try:
            arr = arr.reshape((msg.height, msg.width, 3))
        except ValueError:
            return

        if enc == 'rgb8':
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        elif enc == 'bgr8':
            bgr = arr
        else:
            bgr = arr

        cv2.imshow('ROS camera (q to quit)', bgr)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q')):
            rclpy.shutdown()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = CameraCvViewNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
