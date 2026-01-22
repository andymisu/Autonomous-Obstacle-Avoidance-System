#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import os
from datetime import datetime

class SaveImages(Node):
    def __init__(self):
        super().__init__('save_images')
        self.bridge = CvBridge()

        self.save_dir = os.path.expanduser('~/obstacle_avoidance_images')
        os.makedirs(self.save_dir, exist_ok=True)

        self.yolo_sub = self.create_subscription(
            Image,
            '/yolo/image_annotated',
            self.yolo_callback,
            10
        )
        
        self.midas_sub = self.create_subscription(
            Image,
            '/midas/depth_image',
            self.midas_callback,
            10
        )

        self.midas_yolo_sub = self.create_subscription(
            Image,
            '/midas/depth_yolo_image',
            self.midas_yolo_callback,
            10
        )
        
        self.safe_corridor = self.create_subscription(
            Image,
            '/servo/safe_corridor_image',
            self.safe_corridor_callback,
            10
        )

    def safe_corridor_callback(self, msg):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'safe_corridor_{timestamp}.jpg'
        self.image_saver(filename, msg)
    
    def midas_yolo_callback(self, msg):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'midas_yolo_{timestamp}.jpg'
        self.image_saver(filename, msg)
    
    def yolo_callback(self, msg):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'yolo_{timestamp}.jpg'
        self.image_saver(filename, msg)

    def midas_callback(self, msg):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'midas_{timestamp}.jpg'
        self.image_saver(filename, msg)

    def image_saver(self, name, img):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(img, desired_encoding='bgr8')

            filepath = os.path.join(self.save_dir, name)
            cv2.imwrite(filepath, cv_image)
            self.get_logger().info('Image saved')
        except Exception as e:
            self.get_logger().error(f'Error saving image: {e}')


def main(args=None):
    rclpy.init(args=args)
    saver = SaveImages()

    try:
        rclpy.spin(saver)
    except KeyboardInterrupt:
        pass
    finally:
        saver.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
