from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'auv_perception_baseline'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'models'), glob('models/*.onnx') + glob('models/*.json')),
    ],
    install_requires=['setuptools'],
    extras_require={
        'test': ['pytest'],
    },
    zip_safe=True,
    maintainer='Anggota 4',
    maintainer_email='anggota4@example.com',
    description='Optical/acoustic defect detector and baseline 6-DOF PID+APF controller (PIC: Anggota 4).',
    license='MIT',
    entry_points={
        'console_scripts': [
            'defect_detector_node = auv_perception_baseline.defect_detector_node:main',
            'baseline_pid_node = auv_perception_baseline.baseline_pid_node:main',
        ],
    },
)

