from glob import glob
from setuptools import find_packages, setup
from setuptools.command.test import test as TestCommand

package_name = 'auv_control_lowlevel'


class PyTest(TestCommand):
    def run_tests(self):
        import pytest

        raise SystemExit(pytest.main(['test']))


setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    tests_require=['pytest'],
    cmdclass={'test': PyTest},
    zip_safe=True,
    maintainer='Anggota 3',
    maintainer_email='anggota3@example.com',
    description='EKF sensor fusion and 8-thruster allocation (PIC: Anggota 3).',
    license='MIT',
    entry_points={
        'console_scripts': [
            'ekf_fusion_node = auv_control_lowlevel.ekf_fusion_node:main',
            'thruster_allocator_node = auv_control_lowlevel.thruster_allocator_node:main',
        ],
    },
)
