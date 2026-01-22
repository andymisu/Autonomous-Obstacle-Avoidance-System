#!/home/mihai/venvs/obstacle_avoidance/bin/python3

import rclpy
from rclpy.node import Node 
from std_msgs.msg import Float32MultiArray, String, Int16, Int32MultiArray
import numpy as np
import math

class AvoidanceNode(Node):

    def __init__(self):
        super().__init__('avoidance_node')

        #subscriber for depth detections
        self.depth_subscriber = self.create_subscription(
            Float32MultiArray,
            '/midas/depth_detections',
            self.depth_callback,
            10
        )

        #subscrier for resolution
        self.resolution_subscriber = self.create_subscription(
            Int32MultiArray,
            '/camera/resolution',
            self.resolution_callback,
            10
        )

        #publisher for servo command
        self.servo_publisher = self.create_publisher(
            Int16,
            '/servo/command',
            10
        )

        #publisher for status
        self.status_publisher = self.create_publisher(
            String,
            '/avoidance/status',
            10
        )

        #parametes for camera and calibration(or image)
        self.declare_parameter('danger_distance', 2.0) #meters
        self.declare_parameter('warning_distance', 4.0) #meters
        self.declare_parameter('camera_fov_horizontal', 83.0) #FOV phone
        self.declare_parameter('min_servo_angle', -90)
        self.declare_parameter('max_servo_angle', 90)

        #resolution will be received from camera node
        self.image_width = None
        self.image_height = None
        self.focal_length = None

        self.danger_distance = self.get_parameter('danger_distance').value
        self.warning_distance = self.get_parameter('warning_distance').value
        self.camera_fov = self.get_parameter('camera_fov_horizontal').value
        self.min_angle = self.get_parameter('min_servo_angle').value
        self.max_angle = self.get_parameter('max_servo_angle').value

        self.get_logger().info('Avoidance Node initialized')
        self.get_logger().info(f'Camera FOV: {self.camera_fov}')
        self.get_logger().info(f'Danger: {self.danger_distance}')
        self.get_logger().info(f'Warning distance: {self.warning_distance}')
        self.get_logger().info(f'Servo range: [{self.min_angle}, {self.max_angle}]')
        self.get_logger().info('Waiting for camera resolution...')

    
    def depth_callback(self, msg):
        #processes depth data and computes the optimal angel
        #from MiDaS [center_x, center_y, width, height, depth, class_id] for each object

        if len(msg.data) == 0:
            self.get_logger().info('No objects detected, centering servo')
            self.send_servo_command(0, 'clear - no obstacles')
            return
        
        #parsing data: 10 values per object
        num_objects = len(msg.data) // 10
        objects = []

        for i in range(num_objects):
            idx = i * 10
            obj = {
                'center_x': msg.data[idx],
                'center_y': msg.data[idx + 1],
                'width': msg.data[idx + 2],
                'height': msg.data[idx + 3],
                'norm_left': msg.data[idx + 4],
                'norm_center': msg.data[idx + 5],
                'norm_right': msg.data[idx + 6],
                'left_edge_x': msg.data[idx + 7],
                'right_edge_x':msg.data[idx + 8],
                'class_id': int(msg.data[idx + 9])
            } 
            objects.append(obj)
        
        #computed optimal angle for avoidance
        steering_angle, reason = self.compute_avoidance_angle(objects)

        #send command to servo
        self.send_servo_command(steering_angle, reason)
    
    def compute_avoidance_angle(self, objects):
        #computes steering angle based on 3D geometry

        #verify: if we dont have the resoltuion we cannot compute
        if self.focal_length is None or self.image_width is None:
            self.get_logger().error('Resolution not initialized, cannot compute angles!')
            return 0, 'Waiting for resolution detection'

        #image center(str8 ahead)
        center_x = self.image_width / 2.0

        #list with dangerous obstacles and their angles
        dangerous_obstacles = []
        warning_obstacles = []

        for i, obj in enumerate(objects):
            #extract the 3 distances
            depth_left = obj['norm_left']
            depth_center = obj['norm_center']
            depth_right = obj['norm_right']

            left_edge_x = obj['left_edge_x']
            right_edge_x = obj['right_edge_x']
            center_x_obj = obj['center_x']

            #compute the angles for all 3 points
            angle_to_left_edge = self.pixel_to_angle(left_edge_x)
            angle_to_center = self.pixel_to_angle(center_x_obj)
            angle_to_right_edge = self.pixel_to_angle(right_edge_x)

            #angle occupied by the object
            angular_size = abs(angle_to_right_edge - angle_to_left_edge)

            #finds smallest distance
            min_depth = min(depth_left, depth_center, depth_right)
            max_depth = max(depth_center, depth_left, depth_right)

            #verify if the object is oblique
            depth_variation = max_depth - min_depth
            is_oblique = depth_variation > 0.5

            self.get_logger().info(
                f'Object {i+1}: angles=[{angle_to_left_edge:.1f}], {angle_to_center:.1f}, {angle_to_right_edge:.1f}]'
            )
            self.get_logger().info(
                f'Depths=[L: {depth_left}m, C: {depth_center}m, R: {depth_right}m], oblique={is_oblique}'
            )

            #classify based on min distance
            if min_depth < self.danger_distance:
                #imidiate danger
                #determins which side is closer
                closest_side = 'left' if depth_left < depth_right else 'right'
                obstacle_info = {
                    'center_angle': angle_to_center,
                    'left_angle': angle_to_left_edge,
                    'right_angle': angle_to_right_edge,
                    'angular_size': angular_size,
                    'depth_left': depth_left,
                    'depth_right': depth_right,
                    'min_depth': min_depth,
                    'is_oblique': is_oblique,
                    'closest_side': closest_side,
                    'priority': 1.0 / max(min_depth, 0.01) #closer means bigger priority
                }

                dangerous_obstacles.append(obstacle_info)

                self.get_logger().warn(
                    f'Danger: Object at min {min_depth:.2f}, angles [{angle_to_left_edge:.1f} to {angle_to_right_edge:.1f}], closest side: {closest_side}'
                )

            elif min_depth < self.warning_distance:
                #warning
                closest_side = 'left' if depth_left < depth_right else 'right'
                obstacle_info = {
                    'center_angle': angle_to_center,
                    'left_angle': angle_to_left_edge,
                    'right_angle': angle_to_right_edge,
                    'angular_size': angular_size,
                    'depth_left': depth_left,
                    'depth_right': depth_right,
                    'min_depth': min_depth,
                    'is_oblique': is_oblique,
                    'closest_side': closest_side,
                    'priority': 0.5 / min_depth #closer means bigger priority
                }

                warning_obstacles.append(obstacle_info)

                self.get_logger().info(
                    f'Warning: object at min {min_depth:.2f}m, angles [{angle_to_left_edge} to {angle_to_right_edge}]'
                )

        #decides steering direction
        if dangerous_obstacles:
            angle, reason = self.find_safest_angle(dangerous_obstacles, warning_obstacles)
        elif warning_obstacles:
            angle, reason = self.find_safest_angle(warning_obstacles, [])
        else:
            angle = 0
            reason = 'All clear - str8 ahead'
        
        return angle, reason
    

    def find_safest_angle(self, dangerous_obstacles, warning_obstacles):
        #finds the best steering direction using 3D informations

        all_obstacles = dangerous_obstacles + warning_obstacles

        if not all_obstacles:
            return 0, 'No obstacles'
        
        #sorting by center angle
        all_obstacles.sort(key=lambda x: x['center_angle'])

        #build obstacles intervals with adaptive margins
        occupied_intervals = []
        for obs in all_obstacles:
            #safety based on 
            #1. priority
            #2. if object is oblique, enlarge to the closer part
            base_margin = 5.0 * obs['priority']

            #for oblique add extra on the closer side
            if obs['is_oblique']:
                if obs['closest_side'] == 'left':
                    #left is closer, bigger margin on left side
                    left_margin = base_margin * 1.5
                    right_margin = base_margin * 0.8
                else:
                    #right is closer
                    left_margin = base_margin * 0.8
                    right_margin = base_margin * 1.5
            else:
                #symetric object --> equal margins
                left_margin = right_margin = base_margin
            
            occupied_intervals.append({
                'start': obs['left_angle'] - left_margin,
                'end': obs['right_angle'] + right_margin,
                'priority': obs['priority'],
                'min_depth': obs['min_depth'],
                'closest_side': obs['closest_side']
            })

            self.get_logger().debug(
                f'Occupied zone: [{obs["left_angle"] - left_margin:.1f} to {obs["right_angle"] + right_margin:.1f}], depth={obs["min_depth"]:.2f}m'
            )
        #finds free zones
        free_zones = []
        current_angle = self.min_angle

        for interval in occupied_intervals:
            if current_angle < interval['start']:
                free_zones.append({
                    'start': current_angle,
                    'end':interval['start'],
                    'width': interval['start'] - current_angle,
                    'center': (current_angle + interval['start']) / 2.0
                })
            current_angle = max(current_angle, interval['end'])
        
        if current_angle < self.max_angle:
            free_zones.append({
                'start': current_angle,
                'end': self.max_angle,
                'width': self.max_angle - current_angle,
                'center': (current_angle + self.max_angle) / 2.0
            })
        
        if not free_zones:
            #critical situation, no free zones
            self.get_logger().error('NO SAFE PATH - All angles blocked!')

            #emergency strategy, steer the other direction from most dangerous object
            if dangerous_obstacles:
                closest = min(dangerous_obstacles, key=lambda x: x['min_depth'])

                #if object is oblique steer the other direction from closest part
                if closest['is_oblique']:
                    if closest['closest_side'] == 'left':
                        #left part is closer, steer right
                        return self.max_angle, 'Emergency: obstacle close on left, steering RIGHT'
                    else:
                        return self.min_angle, 'Emergency: obstacle close on right, steering LEFT'
                else:
                    #symetric object
                    if closest['center_angle'] > 0:
                        return self.min_angle, 'Emergency: steering hard left'
                    else:
                        return self.max_angle, 'Emergency: steering hard right'
            
            return 0, 'No safe path'

        #pick best free zone
        best_zone = None
        best_score = -float('inf')

        for zone in free_zones:
            #1. the width of the zone
            width_score = zone['width'] * 2.0

            #2. proximity to the center(0)
            center_distance = abs(zone['center'])
            center_score = -center_distance / 5.0

            #3. bonus for including 0(str8 ahead) or being very close
            if zone['start'] <= 0 <= zone['end']:
                str8_ahead_bonus = 10.0
            elif abs(zone['center']) < 15:
                str8_ahead_bonus = 5.0
            else:
                str8_ahead_bonus = 0.0
            
            total_score = width_score + center_score + str8_ahead_bonus

            self.get_logger().debug(
                f'Free zone: [{zone["start"]:.1f}, {zone["end"]:.1f}], width={zone["width"]:.1f}, center={zone["center"]:.2f}, score={total_score:.2f}'
            )

            if total_score > best_score:
                best_score = total_score
                best_zone = zone
        
        #target is the center of the safest zone
        target_angle = best_zone['center']

        #limit the angle
        target_agnle = max(self.min_angle, min(self.max_angle, target_angle))

        reason = (f'Steering to safe zone: [{best_zone["start"]:.1f}°, {best_zone["end"]:.1f}°], '
                 f'target={target_angle:.1f}°, width={best_zone["width"]:.1f}°')
        
        self.get_logger().info(f'{reason}')
        return target_agnle, reason


    def pixel_to_angle(self, pixel_x):
        #convert position x
        if self.focal_length is None or self.image_width is None:
            self.get_logger().warn('Resolution not detected yet')
            return 0.0
        
        center_x = self.image_width / 2.0
        pixel_offset = pixel_x - center_x

        #compute the angle
        angle_rad = math.atan(pixel_offset / self.focal_length)
        angle_deg = math.degrees(angle_rad)

        return angle_deg


    def send_servo_command(self, angle, reason):
        #semds command to servo with the computed angle
        #round to integer
        angle_int = int(round(angle))

        #inside limits
        angle_int = max(self.min_angle, min(self.max_angle, angle_int))

        msg = Int16()
        msg.data = angle_int
        self.servo_publisher.publish(msg)

        #publish status
        status_msg = String()
        status_msg.data = f'Servo: {angle_int} | {reason}'
        self.status_publisher.publish(status_msg)

        self.get_logger().info(f'Servo command: {angle_int} | {reason}')

    def resolution_callback(self, msg):
        #receives precise resolution from camera node
        if len(msg.data) >= 2:
            width = int(msg.data[0])
            height = int(msg.data[1])

            #set resolution
            self.image_height = height
            self.image_width = width
            
            #computes focal length
            self.focal_length = (self.image_width / 2.0) / math.tan(math.radians(self.camera_fov / 2.0))

            self.get_logger().info(f'Received resolution from camera: {width}x{height}')
            self.get_logger().info(f'Computed Focal Length: {self.focal_length:.2f}px (FOV={self.camera_fov})')
            self.get_logger().info('Avoidance logic ready!, Waiting depth estimations...')

def main(args=None):
    rclpy.init(args=args)
    node = AvoidanceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ ==  '__main__':
    main()
