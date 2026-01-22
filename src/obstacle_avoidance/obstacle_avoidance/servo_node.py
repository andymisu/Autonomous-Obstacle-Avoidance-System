#!/home/mihai/venvs/obstacle_avoidance/bin/python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int16, Bool, Float32, Int32MultiArray
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import math
import os

class ServoNode(Node):

    def __init__(self):
        super().__init__('servo_node')

        self.bridge = CvBridge()

        #subscriber for value from avoidance_node
        self.servo_subscriber = self.create_subscription(
            Int16,
            '/servo/command',
            self.servo_callback,
            10
        )

        #publisher for cycle restart
        self.restart_publisher = self.create_publisher(
            Bool,
            '/start_capture',
            10
        )

        #publisher for safe corridor
        self.safe_corridor_publisher = self.create_publisher(
            Image,
            '/servo/safe_corridor_image',
            10
        )

        #subscriber for original image
        self.image_subscriber = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )

        #subscriber for resolution
        self.resolution_subscriber = self.create_subscription(
            Int32MultiArray,
            '/camera/resolution',
            self.resolution_callback,
            10
        )

        self.image = None
        self.image_width = None
        self.image_height = None
        self.focal_length = None
        self.camera_fov = 83.0  #same as avoidance node

        self.target_angle = 0
        self.get_logger().info('Servo node initialized')
    
    def image_callback(self, msg):
        self.image = msg
    
    def resolution_callback(self, msg):
        if len(msg.data) >= 2:
            self.image_width = int(msg.data[0])
            self.image_height = int(msg.data[1])
            self.focal_length = (self.image_width / 2.0) / math.tan(math.radians(self.camera_fov / 2.0))
            self.get_logger().info(f'Resolution received')
    
    def servo_callback(self, msg):
        self.target_angle = msg.data

        self.get_logger().info(f'Received servo command: {self.target_angle}')

        restart_msg = Bool()
        restart_msg.data = True
        self.restart_publisher.publish(restart_msg)

        self.create_and_publish_corridor_image(self.target_angle)

        import os
        script_dir = os.path.dirname(os.path.realpath(__file__))
        file_path = os.path.join(script_dir, 'angle_file.txt')
        with open(file_path, 'a') as f:
            f.write(f'Servo moves at angle: {self.target_angle}\n')

        self.get_logger().info('Restart message Sent')
    
    def create_and_publish_corridor_image(self, angle_deg):
        try:
            #convert ROS image to openCV
            cv_image = self.bridge.imgmsg_to_cv2(self.image, desired_encoding='bgr8')

            h, w = cv_image.shape[:2]
            center_x = w / 2.0

            # Mapare liniară: -90° → 0px, 0° → center, +90° → width
            # Mult mai controlabilă decât tangenta
            corridor_x = int(center_x + (angle_deg / 90.0) * center_x)
            corridor_x = max(0, min(w - 1, corridor_x))

            #limit to the image
            corridor_x = max(0, min(w - 1, corridor_x))

            #draw the line
            cv2.line(cv_image, (corridor_x, 0), (corridor_x, h), (0, 255, 0), 3)

            #add text with angle
            text = f'Safe corridor: {angle_deg} deg'
            cv2.putText(cv_image, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 6.0, (0, 255, 0), 2)

            #convert back to ROS
            corridor_msg = self.bridge.cv2_to_imgmsg(cv_image, encoding='bgr8')
            corridor_msg.header = self.image.header
            self.safe_corridor_publisher.publish(corridor_msg)

            self.get_logger().info(f'Corridor image published with line at x={corridor_x}')
        
        except Exception as e:
            self.get_logger().error(f'Error creating corridor image: {e}')
    
def main(args=None):
    rclpy.init(args=args)
    node = ServoNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()

if __name__ == 'main':
    main()

