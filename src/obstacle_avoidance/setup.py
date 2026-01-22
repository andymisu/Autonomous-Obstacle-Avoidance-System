from setuptools import setup
import os
from glob import glob

package_name = 'obstacle_avoidance'

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Your Name',
    maintainer_email='your@email.com',
    description='Obstacle detection and avoidance system',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'start_node = obstacle_avoidance.start_node:main',
            'camera_node = obstacle_avoidance.camera_node:main',
            'yolo_node = obstacle_avoidance.yolo_node:main',
            'midas_node = obstacle_avoidance.midas_node:main',
            'avoidance_node = obstacle_avoidance.avoidance_node:main',
            'servo_node = obstacle_avoidance.servo_node:main',
            'save_images = obstacle_avoidance.save_images:main',
        ],
    },
)