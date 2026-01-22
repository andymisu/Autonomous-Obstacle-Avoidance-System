from launch import LaunchDescription
from launch_ros.actions import Node
from launch.event_handlers import OnProcessStart
from launch.actions import RegisterEventHandler, TimerAction

def generate_launch_description():

    avoidance = Node(
        package='obstacle_avoidance',
        executable='avoidance_node',
        name='avoidance_node',
        output='screen',
        parameters=[{
            'danger_distance': 2.0,
            'warning_distance': 4.0,
            'camera_fov_horizontal': 83.0,
            'min_servo_angle': -90,
            'max_servo_angle': 90
        }]
    )

    midas = Node(
        package='obstacle_avoidance',
        executable='midas_node',
        name='midas_node',
        output='screen',
        parameters=[{
            'model_type': 'MiDaS_small',
            'use_half_precision': True,
            'optimize_for_jetson': True
        }]
    )

    yolo = Node(
        package='obstacle_avoidance',
        executable='yolo_node',
        name='yolo_node',
        output='screen'
    )

    camera = Node(
        package='obstacle_avoidance',
        executable='camera_node',
        name='camera_node',
        output='screen'
    )

    start_node = Node(
        package='obstacle_avoidance',
        executable='start_node',
        name='start_node',
        output='screen'
    )

    return LaunchDescription([

        # Start with avoidance
        avoidance,

        # After avoidance (5 sec) → midas
        RegisterEventHandler(
            OnProcessStart(
                target_action=avoidance,
                on_start=[TimerAction(period=5.0, actions=[midas])]
            )
        ),

        # After midas (5 sec) → yolo
        RegisterEventHandler(
            OnProcessStart(
                target_action=midas,
                on_start=[TimerAction(period=5.0, actions=[yolo])]
            )
        ),

        # After yolo (5 sec) → camera
        RegisterEventHandler(
            OnProcessStart(
                target_action=yolo,
                on_start=[TimerAction(period=5.0, actions=[camera])]
            )
        ),

        # After camera (5 sec) → start_node
        RegisterEventHandler(
            OnProcessStart(
                target_action=camera,
                on_start=[TimerAction(period=5.0, actions=[start_node])]
            )
        ),
    ])
