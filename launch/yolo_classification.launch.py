"""Finds objects in camera images with the YOLOv3 neural network."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from ece6460_support.launch_utils import image_proc, large_images, share


def generate_launch_description():
    camera_name = LaunchConfiguration('camera_name')
    image_topic = [('image_rect', LaunchConfiguration('image_topic'))]
    return LaunchDescription([
        DeclareLaunchArgument('run_darknet', default_value='true', description='Run the neural network'),
        DeclareLaunchArgument('camera_name', default_value='camera', description='Namespace of the camera images'),
        DeclareLaunchArgument('run_image_proc', default_value='true', description='Rectify the images'),
        DeclareLaunchArgument('image_topic', default_value='image_rect', description='Image topic to use'),
        DeclareLaunchArgument('parallel', default_value='true', description='Use the parallel implementation'),

        Node(package='yolo_classification', executable='yolo_classification', name='yolo_classification',
             namespace=camera_name, output='screen', remappings=image_topic,
             parameters=[{'darknet_cfg_file': share('darknet_ros', 'cfg', 'yolov3.cfg'),
                          'darknet_weights_file': share('darknet_ros', 'yolov3.weights'),
                          'parallel': LaunchConfiguration('parallel')}],
             condition=IfCondition(LaunchConfiguration('run_darknet'))),

        image_proc(camera_name, IfCondition(LaunchConfiguration('run_image_proc'))),

        # The neural network is slow without a graphics card, so this has to remember many images
        Node(package='yolo_classification', executable='synced_yolo_data', name='synced_yolo_data',
             namespace=camera_name, output='screen', remappings=image_topic,
             parameters=[{'queue_size': 100, 'parallel': LaunchConfiguration('parallel')}],
             additional_env=large_images()),
    ])
