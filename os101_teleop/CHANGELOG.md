# Changelog

All notable changes to **os101_teleop** are documented here.  
The package version is defined in `os101_teleop/_version.py` and mirrored in `package.xml` for ROS metadata.

## [0.2.4] — 2026-04-07

### Changed

- Release **0.2.4**: version and documentation sync (includes `color_track.py`, color-follow presets, dynamic `camera_index`, and UI camera selector when building from this tag).

## [0.2.3] — 2026-04-06

### Added

- **`follower_ui`**: OpenCV **camera index** row (optional **Probe** + **Apply / reconnect**) targeting `follower_keyboard` parameter `camera_index`.
- **`follower_keyboard`**: `camera_index` is **dynamic** (same reconnect path as `serial_port`).

## [0.2.2] — 2026-04-06

### Changed

- Package / UI version bump to `0.2.2` (sync `_version.py`, `package.xml`, docs).

## [0.2.1] — 2026-04-05

### Changed

- **Color follow**: dropdown presets (**White**, **Red**, **Yellow**, **Blue**, **Green**, **Orange**, **Purple**) plus **Custom** (click image + H/S/V spinboxes). ROS param `color_follow_preset` sets the initial choice.

## [0.2.0] — 2026-04-05

### Added

- **Color follow** in `follower_ui`: pick an HSV target on the camera image, adjust H/S/V tolerances, then enable tracking so **shoulder_pan**, **shoulder_lift**, and **elbow_flex** nudge toward centering the largest matching blob (OpenCV required: `opencv-python-headless`). New module `color_track.py` and ROS parameters `show_color_follow_panel`, `color_follow_*`.

## [0.1.0] — 2026-04-05

### Added

- Semantic versioning (`0.1.0`); version shown in UI title/footer, `follower_keyboard` banner, `camera_cv_view` log, and saved program JSON (`app_version` field).

### Notes

- Prior unpublished work: keyboard teleop, Tk UI (sliders, camera, home, USB port, teach & play), `joints` module, dynamic serial reconnect, ARISE Lab footer link.
