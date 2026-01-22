from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import TimerAction

def generate_launch_description():
    # Pornesc toate nodurile imediat in paralel
    camera_node = Node(
        package='obstacle_avoidance',
        executable='camera_node',
        name='camera_node'
    )
    
    yolo_node = Node(
        package='obstacle_avoidance',
        executable='yolo_node',
        name='yolo_node'
    )
    
    midas_node = Node(
        package='obstacle_avoidance',
        executable='midas_node',
        name='midas_node'
    )
    
    servo_node = Node(
        package='obstacle_avoidance',
        executable='servo_node',
        name='servo_node'
    )
    
    save_images_node = Node(
        package='obstacle_avoidance',
        executable='save_images',
        name='save_images'
    )
    
    avoidance_node = Node(
        package='obstacle_avoidance',
        executable='avoidance_node',
        name='avoidance_node'
    )
    
    # start_node porneste dupa 10 secunde
    start_node_delayed = TimerAction(
        period=13.0,
        actions=[
            Node(
                package='obstacle_avoidance',
                executable='start_node',
                name='start_node'
            )
        ]
    )
    
    return LaunchDescription([
        camera_node,
        yolo_node,
        midas_node,
        servo_node,
        save_images_node,
        avoidance_node,
        start_node_delayed
    ])

