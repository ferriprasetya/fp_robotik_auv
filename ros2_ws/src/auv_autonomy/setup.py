from setuptools import find_packages, setup

package_name = 'auv_autonomy'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/models', [
            'models/inspect_policy.onnx',
            'models/inspect_policy_nodr.onnx',
            'models/inspect_policy_s202.onnx',
            'models/inspect_policy_s202_fallback.onnx',
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Anggota 7',
    maintainer_email='anggota7@example.com',
    description='Mission planner FSM, sensor processor, and ONNX RL policy node (PIC: Anggota 7).',
    license='MIT',
    entry_points={
        'console_scripts': [
            'mission_planner_node = auv_autonomy.mission_planner_node:main',
            'sensor_processor_node = auv_autonomy.sensor_processor_node:main',
            'rl_policy_node = auv_autonomy.rl_policy_node:main',
        ],
    },
)

