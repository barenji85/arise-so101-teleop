from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                'serial_port',
                default_value='/dev/ttyACM0',
                description='USB serial device for the Feetech motor bus.',
            ),
            DeclareLaunchArgument(
                'camera_index',
                default_value='0',
                description='OpenCV camera index.',
            ),
            DeclareLaunchArgument(
                'verbose_teleop',
                default_value='false',
                description='Log each joint target change from keyboard.',
            ),
            DeclareLaunchArgument(
                'keyboard_backend',
                default_value='auto',
                description='auto, tty, or pynput.',
            ),
            Node(
                package='os101_teleop',
                executable='follower_keyboard',
                name='follower_keyboard',
                output='screen',
                parameters=[
                    {
                        'serial_port': LaunchConfiguration('serial_port'),
                        'camera_index': ParameterValue(
                            LaunchConfiguration('camera_index'), value_type=int
                        ),
                        'verbose_teleop': ParameterValue(
                            LaunchConfiguration('verbose_teleop'), value_type=bool
                        ),
                        'keyboard_backend': LaunchConfiguration('keyboard_backend'),
                    }
                ],
            ),
            Node(
                package='os101_teleop',
                executable='follower_ui',
                name='follower_ui',
                output='screen',
            ),
        ]
    )
