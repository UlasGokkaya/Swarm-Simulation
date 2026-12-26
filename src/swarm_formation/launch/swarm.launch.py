import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    package_share = get_package_share_directory('swarm_formation')
    default_params_file = os.path.join(package_share, 'config', 'swarm_params.yaml')
    rviz_config = os.path.join(package_share, 'rviz', 'swarm.rviz')

    launch_args = [
        DeclareLaunchArgument('num_followers', default_value='4'),
        DeclareLaunchArgument('obstacles', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('follower_impl', default_value='python'),
        DeclareLaunchArgument('formation_type', default_value='v'),
        DeclareLaunchArgument('scenario', default_value='default'),
        DeclareLaunchArgument('csv_path', default_value=''),
        DeclareLaunchArgument('params_file', default_value=default_params_file),
        DeclareLaunchArgument('domain_id', default_value=''),
    ]

    def launch_setup(context, *args, **kwargs):
        num_followers = int(LaunchConfiguration('num_followers').perform(context))
        obstacles = LaunchConfiguration('obstacles').perform(context)
        rviz = LaunchConfiguration('rviz').perform(context)
        follower_impl = LaunchConfiguration('follower_impl').perform(context)
        formation_type = LaunchConfiguration('formation_type').perform(context)
        scenario = LaunchConfiguration('scenario').perform(context)
        csv_path = LaunchConfiguration('csv_path').perform(context)
        params_file = LaunchConfiguration('params_file').perform(context)
        domain_id = LaunchConfiguration('domain_id').perform(context)

        actions = [
            SetEnvironmentVariable('OMP_NUM_THREADS', '1'),
            SetEnvironmentVariable('OPENBLAS_NUM_THREADS', '1'),
        ]
        if domain_id:
            actions.append(SetEnvironmentVariable('ROS_DOMAIN_ID', domain_id))

        route_overrides = {}
        if scenario == 'straight':
            route_overrides = {
                'waypoints_flat': [0.0, 0.0, 100.0, 0.0],
                'loop': False,
            }
        elif scenario == 'collision':
            route_overrides = {
                'waypoints_flat': [0.0, 0.0, 60.0, 0.0],
                'loop': False,
            }

        common_overrides = {
            'num_followers': num_followers,
            'formation_type': formation_type,
        }

        actions.append(Node(
            package='swarm_formation',
            executable='sim_node',
            name='sim_node',
            output='screen',
            parameters=[params_file, common_overrides],
        ))

        leader_overrides = dict(common_overrides)
        leader_overrides.update(route_overrides)
        actions.append(Node(
            package='swarm_formation',
            executable='leader_node',
            name='leader_node',
            output='screen',
            parameters=[params_file, leader_overrides],
        ))

        actions.append(Node(
            package='swarm_formation',
            executable='formation_manager_node',
            name='formation_manager_node',
            output='screen',
            parameters=[params_file, common_overrides],
        ))

        monitor_overrides = dict(common_overrides)
        monitor_overrides['csv_path'] = csv_path
        actions.append(Node(
            package='swarm_formation',
            executable='monitor_node',
            name='monitor_node',
            output='screen',
            parameters=[params_file, monitor_overrides],
        ))

        if obstacles == 'true':
            actions.append(Node(
                package='swarm_formation',
                executable='obstacle_node',
                name='obstacle_node',
                output='screen',
                parameters=[params_file, {
                    'scenario': 'collision' if scenario == 'collision' else 'default',
                }],
            ))

        follower_package = 'swarm_formation_cpp' if follower_impl == 'cpp' else 'swarm_formation'
        for i in range(1, num_followers + 1):
            follower_overrides = {
                'uav_id': i,
                'formation_index': i - 1,
                'num_followers': num_followers,
                'formation_type': formation_type,
            }
            follower_overrides.update(route_overrides)
            actions.append(Node(
                package=follower_package,
                executable='follower_node',
                name=f'follower_{i}',
                namespace=f'uav{i}',
                output='screen',
                parameters=[params_file, follower_overrides],
            ))

        if rviz == 'true':
            actions.append(Node(
                package='rviz2',
                executable='rviz2',
                name='rviz2',
                arguments=['-d', rviz_config],
                output='screen',
            ))

        return actions

    return LaunchDescription(launch_args + [OpaqueFunction(function=launch_setup)])
