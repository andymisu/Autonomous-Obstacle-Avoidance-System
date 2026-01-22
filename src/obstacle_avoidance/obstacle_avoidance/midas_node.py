#!/home/mihai/venvs/obstacle_avoidance/bin/python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge
import cv2
import numpy as np
import torch
import os

class MiDaSNode(Node):
    def __init__(self):
        super().__init__('midas_node')
        
        #subscriber for original image
        self.image_subscriber = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )
        
        #subscriber for yolo detections
        self.detection_subscriber = self.create_subscription(
            Detection2DArray,
            '/yolo/detections',
            self.detection_callback,
            10
        )
        
        #publisher for distances for bbox
        self.depth_publisher = self.create_publisher(
            Float32MultiArray,
            '/midas/depth_detections',
            10
        )
        
        #publisher for visualised depth map
        self.depth_image_publisher = self.create_publisher(
            Image,
            '/midas/depth_image',
            10
        )

        #publisher for visualised depth map with bbox
        self.depth_yolo_image_publisher = self.create_publisher(
            Image,
            '/midas/depth_yolo_image',
            10
        )
        
        self.bridge = CvBridge()
        self.current_image = None
        self.current_detections = None
        
        #load MiDaS model with platform detection
        self.load_midas_model()
        
        self.get_logger().info('MiDaS Node initialized')
        
    def detect_platform(self):
        #detects platform: Jetson, Laptop CPU
        if os.path.exists('/etc/nv_tegra_release'):
            return 'jetson'
        elif torch.cuda.is_available():
            return 'laptop_gpu'
        return 'cpu'
        
    def load_midas_model(self):
        #load MiDaS model optimized(CPU fallback)
        try:
            # detects platform
            platform_type = self.detect_platform()
            self.get_logger().info(f'Platform detected: {platform_type}')
            
            #cuda setup
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                gpu_name = torch.cuda.get_device_name(0)
                self.get_logger().info(f'CUDA available!')
                self.get_logger().info(f'GPU: {gpu_name}')
                self.get_logger().info(f'CUDA: {torch.version.cuda}')
                
                #Jetson Orin Nano optimizations
                if platform_type == 'jetson':
                    self.get_logger().info('Jetson Orin Nano - applying optimizations')
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True
                    torch.backends.cudnn.benchmark = True
                    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
            else:
                self.device = torch.device("cpu")
                self.get_logger().warn('!!!!CUDA not available - using CPU (slower)')
                self.get_logger().info('This is normal for laptop testing')
            
            #parameters
            self.declare_parameter('model_type', 'MiDaS_small')
            self.declare_parameter('use_half_precision', False)
            self.declare_parameter('optimize_for_jetson', True)
            
            model_type = self.get_parameter('model_type').value
            use_fp16 = self.get_parameter('use_half_precision').value
            
            # Force MiDaS_small on Jetson for efficiency
            if platform_type == 'jetson' and model_type != 'MiDaS_small':
                self.get_logger().warn(f'{model_type} prea mare pentru Jetson, switch la MiDaS_small')
                model_type = 'MiDaS_small'
            
            self.get_logger().info(f'Loading MiDaS model: {model_type}')
            
            #load model
            self.midas = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True, skip_validation=True)
            self.midas.to(self.device)
            self.midas.eval()
            
            #jetson optimization
            if platform_type == 'jetson' and self.device.type == 'cuda':
                if use_fp16:
                    self.get_logger().info('Using FP16 (half precision)')
                    self.midas = self.midas.half()
                    self.use_fp16 = True
                else:
                    self.use_fp16 = False
                
                # torch.compile for PyTorch 2.0+
                if hasattr(torch, 'compile'):
                    try:
                        self.get_logger().info('Using torch.compile()')
                        self.midas = torch.compile(self.midas, mode='reduce-overhead')
                    except:
                        pass
            else:
                self.use_fp16 = False
            
            #transformations
            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
            if model_type in ["DPT_Large", "DPT_Hybrid"]:
                self.transform = midas_transforms.dpt_transform
            else:
                self.transform = midas_transforms.small_transform
            
            # Warm-up GPU
            if self.device.type == 'cuda':
                self.get_logger().info('Warming up GPU...')
                dummy = torch.randn(1, 3, 256, 256).to(self.device)
                if self.use_fp16:
                    dummy = dummy.half()
                with torch.no_grad():
                    _ = self.midas(dummy)
                self.get_logger().info('Warm-up complete')
            
            self.get_logger().info(f'MiDaS loaded on {self.device}')
            self.model_loaded = True
            self.inference_times = []
            
        except Exception as e:
            self.get_logger().error(f'MiDaS load failed: {e}')
            self.get_logger().warn('Using DUMMY depth mode')
            self.model_loaded = False
            self.device = torch.device("cpu")
            
    def image_callback(self, msg):
        #save current image
        try:
            self.current_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.get_logger().info('Received Image')
        except Exception as e:
            self.get_logger().error(f'Image conversion error: {e}')
            
    def detection_callback(self, msg):
        #processes detections and estimates depth
        if self.current_image is None:
            return
            
        self.current_detections = msg.detections
        if len(self.current_detections) == 0:
            return
        
        self.get_logger().info('Received Detections')
        
        try:
            import time
            start = time.time()
            
            # depth estimation
            if self.model_loaded:
                depth_map = self.estimate_depth(self.current_image)
            else:
                depth_map = self.dummy_depth_estimation(self.current_image)
            
            inference_time = (time.time() - start) * 1000
            self.inference_times.append(inference_time)
            
            #log performance
            if len(self.inference_times) >= 30:
                avg = np.mean(self.inference_times)
                fps = 1000.0 / avg
                self.get_logger().info(f'MiDaS: {avg:.1f}ms/frame ({fps:.1f} FPS) on {self.device}')
                self.inference_times = []
            
            #computes distances (3 points per obiect: left, center, right)
            depth_data = []
            
            for detection in self.current_detections:
                center_x = int(detection.bbox.center.position.x)
                center_y = int(detection.bbox.center.position.y)
                width = int(detection.bbox.size_x)
                height = int(detection.bbox.size_y)
                
                #extract region
                x1 = max(0, center_x - width // 2)
                y1 = max(0, center_y - height // 2)
                x2 = min(depth_map.shape[1], center_x + width // 2)
                y2 = min(depth_map.shape[0], center_y + height // 2)
                
                depth_region = depth_map[y1:y2, x1:x2]
                if depth_region.size == 0:
                    continue
                
                #3 distances: left, right, centre
                w = x2 - x1
                left_strip = max(1, w // 6)
                center_start = w // 3
                center_end = 2 * w // 3
                
                depth_left = np.mean(depth_region[:, :left_strip]) if left_strip > 0 else np.mean(depth_region)
                depth_center = np.mean(depth_region[:, center_start:center_end]) if center_end > center_start else np.mean(depth_region)
                depth_right = np.mean(depth_region[:, -left_strip:]) if left_strip > 0 else np.mean(depth_region)

                self.get_logger().info(f'Before normalize: left = {depth_left}, right = {depth_right}, center = {depth_center}')
                
                # normalize
                norm_left = self.normalize_depth(depth_left)
                norm_center = self.normalize_depth(depth_center)
                norm_right = self.normalize_depth(depth_right)

                self.get_logger().info(f'After normalize: left = {norm_left}, right = {norm_right}, center = {norm_center}')

                
                #margins in pixels
                left_edge_x = float(x1)
                right_edge_x = float(x2)

                self.get_logger().info(f'Margins in pixels: left = {left_edge_x}, right = {right_edge_x}')
                
                class_id = detection.results[0].hypothesis.class_id if detection.results else 'unknown'
                
                #10 values per object
                depth_data.extend([
                    float(center_x), float(center_y), float(width), float(height),
                    norm_left, norm_center, norm_right,
                    left_edge_x, right_edge_x,
                    float(hash(class_id) % 100)
                ])
            
            #publish values
            depth_msg = Float32MultiArray()
            depth_msg.data = depth_data
            self.depth_publisher.publish(depth_msg)
            
            #publish visuals
            depth_colored = self.colorize_depth_map(depth_map)
            img_msg = self.bridge.cv2_to_imgmsg(depth_colored, encoding='bgr8')
            img_msg.header.stamp = self.get_clock().now().to_msg()  
            self.depth_image_publisher.publish(img_msg)

            i = 0

            pkg_path = os.path.expanduser('~/ros2_ws/src/obstacle_avoidance/obstacle_avoidance')
            classes_path = os.path.join(pkg_path, 'coco.names')
            classes = []
            with open(classes_path, 'r') as f:
                classes = [line.strip() for line in f.readlines()]
            for detection in self.current_detections:

                x = int(detection.bbox.center.position.x - detection.bbox.size_x / 2)
                y = int(detection.bbox.center.position.y - detection.bbox.size_y / 2)
                w = int(detection.bbox.size_x)
                h = int(detection.bbox.size_y)

                class_id = int(detection.results[0].hypothesis.class_id)
                confidence = detection.results[0].hypothesis.score

                cv2.rectangle(depth_colored, (x, y), (x + w, y + h), (0,255,0), 2)
                label = f'{classes[class_id]}: {confidence:.2f}'
                cv2.putText(depth_colored, label, (x, y - 10),cv2.FONT_HERSHEY_SIMPLEX, 6.0, (0,255,0), 2)
            
            img_msg = self.bridge.cv2_to_imgmsg(depth_colored, encoding='bgr8')
            img_msg.header.stamp = self.get_clock().now().to_msg()
            self.depth_yolo_image_publisher.publish(img_msg)


            
        except Exception as e:
            self.get_logger().error(f'Detection processing error: {e}')
            
    def estimate_depth(self, image):
        #estimates depth with MiDaS
        try:
            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            input_batch = self.transform(img_rgb).to(self.device)
            
            if self.use_fp16:
                input_batch = input_batch.half()
            
            with torch.no_grad():
                if self.device.type == 'cuda':
                    with torch.cuda.amp.autocast(enabled=self.use_fp16):
                        prediction = self.midas(input_batch)
                else:
                    prediction = self.midas(input_batch)
                
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=img_rgb.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
            
            depth_map = prediction.cpu().numpy()
            
            #cleanup for Jetson
            if self.device.type == 'cuda':
                del input_batch, prediction
                torch.cuda.empty_cache()
            
            return depth_map
        except Exception as e:
            self.get_logger().error(f'Depth estimation failed: {e}')
            return self.dummy_depth_estimation(image)
        
    def dummy_depth_estimation(self, image):
        #dummy depth estimation for fallback
        h, w = image.shape[:2]
        depth_map = np.zeros((h, w), dtype=np.float32)
        for y in range(h):
            depth_map[y, :] = (h - y) / h * 255
        depth_map += np.random.normal(0, 10, (h, w))
        return depth_map
        
    def normalize_depth(self, depth_value):
        #normalize depth to metres
        normalized = (1.0 / (depth_value + 1e-6)) * 1000
        return np.clip(normalized, 0.5, 10.0)
        
    def colorize_depth_map(self, depth_map):
        #paint depth for visual
        depth_norm = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)

def main(args=None):
    rclpy.init(args=args)
    node = MiDaSNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()