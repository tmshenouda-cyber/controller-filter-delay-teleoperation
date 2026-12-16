import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'so101_ur5e_teleop'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        (os.path.join('share', package_name), ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'config'), glob('config/*.rviz')),
        # URDF and meshes for the SO-101 leader. The glob is permissive so that
        # dropping the Drive copy into urdf/ needs no setup.py edit.
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*.urdf')),
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*.xacro')),
        (os.path.join('share', package_name, 'urdf', 'meshes'), glob('urdf/meshes/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='safwat',
    maintainer_email='tmshenouda-cyber@users.noreply.github.com',
    description='SO-101 leader to UR5e follower Cartesian teleoperation.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'so101_leader_publisher = so101_ur5e_teleop.so101_leader_publisher:main',
            'teleop_bridge = so101_ur5e_teleop.teleop_bridge:main',
            'robotiq_gripper_bridge = so101_ur5e_teleop.robotiq_gripper_bridge:main',
            'fk_check = so101_ur5e_teleop.tools.fk_check:main',
            'fake_leader = so101_ur5e_teleop.tools.fake_leader:main',
            'goto_start = so101_ur5e_teleop.tools.goto_start:main',
            'singularity_check = so101_ur5e_teleop.tools.singularity_check:main',
            'leader_calibrate = so101_ur5e_teleop.tools.leader_calibrate:main',
            'teleop_doctor = so101_ur5e_teleop.tools.teleop_doctor:main',
        ],
    },
)
