#!/home/mihai/venvs/obstacle_avoidance/bin/python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from cv_bridge import CvBridge
from std_msgs.msg import Int32MultiArray
import cv2
import os

class CameraNode(Node):
    def __init__(self):
        super().__init__('camera_node')

        #publisher for image
        self.image_publisher = self.create_publisher(
            Image, '/camera/image_raw', 10
        )

        #publisher for resolution(used in avoidance node)
        self.resolution_publisher = self.create_publisher(
            Int32MultiArray,
            '/camera/resolution',
            10
        )
        
        #subscriber for control
        self.control_subscriber = self.create_subscription(
            Bool, '/start_capture', self.start_callback, 10
        )

        self.bridge = CvBridge()
        self.cap = cv2.VideoCapture(0)
        self.image_count = 0
        self.images = ['Cluj1.jpg', 'Cluj2.jpg', 'Cluj3.jpg', 'Cluj4.jpg', 'Bucuresti.jpeg']
        
        if not self.cap.isOpened():
            self.get_logger().error('Cannot open camera!')
            self.use_test_image = True
        else:
            self.use_test_image = False
            self.get_logger().info('Camera opened succesfully')
        
        self.capturing = False
    
    def start_callback(self, msg):
        #restart cycle
        if msg.data:
            self.get_logger().info("Capturing new frame...")
            self.capture_and_publish()
    
    def capture_and_publish(self):
        if self.use_test_image:
            #creat a new test image with sim object
            frame = self.create_test_image()
        else:
            ret, frame = self.cap.read()
            if not ret:
                self.get_logger().error('Failed to capture frame')
                return
        
        if frame is None:
            return
        #obtain precise resolution
        height, width = frame.shape[:2]

        #publish resolution
        self.publish_resolution(width, height)

        
        #convert the frame to ROS image message
        image_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        image_msg.header.stamp = self.get_clock().now().to_msg()
        image_msg.header.frame_id = 'camera_frame'

        self.image_publisher.publish(image_msg)
        self.get_logger().info('Image published to /camera/image_raw')

    def publish_resolution(self, width, height):
        #publish resolution
        res_msg = Int32MultiArray()
        res_msg.data = [width, height]
        self.resolution_publisher.publish(res_msg)
        self.get_logger().info(f'Published resolution: {width}x{height}')

    def create_test_image(self):
        # Caută imaginile în src/obstacle_avoidance/obstacle_avoidance
        pkg_path = os.path.expanduser('~/ros2_ws/src/obstacle_avoidance/obstacle_avoidance')
        
        if self.image_count < 5:
            img_path = os.path.join(pkg_path, self.images[self.image_count])
            self.get_logger().info(f'Image path: {img_path}')
            self.image_count += 1
            
            img = cv2.imread(img_path)
            
            if img is None:
                self.get_logger().error(f"Failed to load image: {img_path}")
                return None
            
            self.get_logger().info("Test image created")
            return img
        else:
            return None

    
    def destroy_node(self):
        if not self.use_test_image:
            self.cap.release()
        return super().destroy_node()
        
def main(args=None):
    rclpy.init(args=args)
    node = CameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()



