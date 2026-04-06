from glob import glob
import os
from pathlib import Path

from setuptools import find_packages, setup

package_name = 'os101_teleop'

_pkg_dir = Path(__file__).resolve().parent / 'os101_teleop'
_ver_ns: dict[str, str] = {}
exec((_pkg_dir / '_version.py').read_text(encoding='utf-8'), _ver_ns)
__version__ = str(_ver_ns['__version__'])

setup(
    name=package_name,
    version=__version__,
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        (os.path.join('share', package_name), ['package.xml', 'CHANGELOG.md']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools', 'numpy', 'Pillow'],
    zip_safe=True,
    maintainer='Ali Barenji',
    maintainer_email='ali@todo.todo',
    description='Keyboard teleop and camera for LeRobot SO-101 follower (ROS 2).',
    license='Apache-2.0',
    extras_require={
        'color': [
            'opencv-python-headless',
        ],
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'follower_keyboard = os101_teleop.follower_keyboard:main',
            'follower_ui = os101_teleop.follower_ui:main',
            'camera_cv_view = os101_teleop.camera_cv_view:main',
        ],
    },
)
