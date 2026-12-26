from glob import glob
import os

from setuptools import setup

package_name = 'swarm_formation'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        (
            'share/ament_index/resource_index/packages',
            ['resource/' + package_name],
        ),
        ('share/' + package_name, ['package.xml']),
        (
            os.path.join('share', package_name, 'config'),
            glob('config/*.yaml'),
        ),
        (
            os.path.join('share', package_name, 'launch'),
            glob('launch/*.py'),
        ),
        (
            os.path.join('share', package_name, 'rviz'),
            glob('rviz/*.rviz'),
        ),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Swarm Formation Maintainers',
    maintainer_email='maintainers@example.com',
    description='Multi-UAV swarm formation simulation and control package.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'sim_node = swarm_formation.sim_node:main',
            'leader_node = swarm_formation.leader_node:main',
            'follower_node = swarm_formation.follower_node:main',
            'obstacle_node = swarm_formation.obstacle_node:main',
            'formation_manager_node = swarm_formation.formation_manager_node:main',
            'monitor_node = swarm_formation.monitor_node:main',
        ],
    },
)
