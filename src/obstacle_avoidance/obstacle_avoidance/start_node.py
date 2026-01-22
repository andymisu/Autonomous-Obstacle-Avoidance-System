#!/home/mihai/venvs/obstacle_avoidance/bin/python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from cv_bridge import CvBridge
import cv2

class StartNode(Node):

    def __init__(self):
        super().__init__('start_node')

        #publisher for control
        self.control_publisher = self.create_publisher(Bool, '/start_capture', 10)

        #subscriber for feedback from servo
        self.control_subscriber = self.create_subscription(
            Bool, '/servo_complete', self.servo_callback, 10
        )

        self.bridge = CvBridge()
        self.get_logger().info('Start Node initialized')

        #send first start signal
        self.send_start_signal()

        #initalize file for output from servo
        import os
        script_dir = os.path.dirname(os.path.realpath(__file__))
        file_path = os.path.join(script_dir, 'angle_file.txt')

        with open(file_path, 'w') as f:
            f.write('Output angles:\n')

    def send_start_signal(self):
        msg = Bool()
        msg.data = True
        self.control_publisher.publish(msg)
        self.get_logger().info('Start signal sent to Camera Node')
    
    def servo_callback(self, msg):
        if msg.data:
            self.get_logger().info("Cycle complete, restarting...")
            #waits a little and then restarts the cycle
            self.create_timer(0.5, self.send_start_signal_once)
        
    def send_start_signal_once(self):
        self.send_start_signal()
    
def main(args=None):
    rclpy.init(args=args)
    node = StartNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        
if __name__ == '__main__':
    main()
