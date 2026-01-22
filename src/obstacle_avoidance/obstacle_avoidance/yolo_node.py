#!/home/mihai/venvs/obstacle_avoidance/bin/python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from cv_bridge import CvBridge
import cv2
import numpy as np
import os

class YOLONode(Node):

    def __init__(self):
        super().__init__('yolo_node')

        #subscriber for images from camera
        self.image_subscriber = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10
        )

        #publisher for detections
        self.detection_publisher = self.create_publisher(
            Detection2DArray, '/yolo/detections', 10
        )

        #publisher for processed image(with bounding boxes)
        self.image_publisher = self.create_publisher(
            Image,
            '/yolo/image_annotated',
            10
        )

        self.bridge = CvBridge()

        #load yolo model
        self.load_yolo_model()
        self.get_logger().info('YOLO Node initialized')
    
    def load_yolo_model(self):
        #to be seen what yolo model is on jetson
        #i will test with yolov4-tiny on my laptop
        import os

        is_jetson = os.path.exists('/etc/nv_tegra_release')
        self.get_logger().info('Trying to detect Jetson...')
        if is_jetson:
            self.get_logger().info('Jetson detected - prioritizing TensorRT...')

            #yolov8 TensorRT engine
            if os.path.exists('yolov8n.engine'):
                try:
                    from ultralytics import YOLO
                    self.get_logger().info('Loading YOLOv8 TensorRT engine...')
                    self.model = YOLO('yolov8n.engine', task='detect')
                    self.model_type = 'yolov8_trt'
                    self.model_loaded = True
                    self.get_logger().info('YOLOv8 TensorRT loaded (~20-30ms/frame)')
                    return
                except Exception as e:
                    self.get_logger().warn(f'YOLOv8 TensorRT failed: {e}')
            else:
                self.get_logger().error('YOLOv8 ENGINE DOES NOT EXIST')

        else:
            #fallback on yolov4-tiny(for laptop)
            self.get_logger().info('Jetson not detected!')
            try:
                #load yolo4-tiny
                #get the directory of the current python file
                pkg_path = os.path.expanduser('~/ros2_ws/src/obstacle_avoidance/obstacle_avoidance')
                weights_path = os.path.join(pkg_path, 'yolov4-tiny.weights')
                config_path = os.path.join(pkg_path, 'yolov4-tiny.cfg')
                classes_path = os.path.join(pkg_path, 'coco.names')

                self.net = cv2.dnn.readNet(weights_path, config_path)
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

                #load COCO class names
                self.classes = []
                with open(classes_path, 'r') as f:
                    self.classes = [line.strip() for line in f.readlines()]
                
                self.get_logger().info('YOLO model loaded succesfully')
                self.model_loaded = True
            except Exception as e:
                self.get_logger().warn(f'Failed to load YOLO model: {e}')
                self.get_logger().warn('Using dummy detection mode')
                self.model_loaded = False

    def image_callback(self, msg):
        #process image and detects objects
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

            if self.model_loaded:
                detections, annotated_image = self.detect_objects(cv_image)
            else:
                #dummy mode for testing without model
                detections, annotated_image = self.dummy_detection(cv_image)
            
            #publish detections
            detection_msg = Detection2DArray()
            detection_msg.header.stamp = self.get_clock().now().to_msg()
            detection_msg.header.frame_id = 'camera_frame'
            detection_msg.detections = detections

            self.detection_publisher.publish(detection_msg)

            #publish annotated image
            annotated_msg = self.bridge.cv2_to_imgmsg(annotated_image, encoding='bgr8')
            annotated_msg.header = msg.header
            self.image_publisher.publish(annotated_msg)

            self.get_logger().info(f'Detected {len(detections)} objects')     
            for i, detection in enumerate(detections):
                cx = detection.bbox.center.position.x
                cy = detection.bbox.center.position.y
                self.get_logger().info(f'Detection {i}: center=({cx:.1f}, {cy:.1f})')     
        except Exception as e:
            self.get_logger().error(f'Error processing image {e}')
        
    
    def detect_objects(self, image):
        self.get_logger().info('Detecting objects...')
        height, width = image.shape[:2]

        #prepare image for yolo
        blob = cv2.dnn.blobFromImage(image, 1/255.0, (416, 416), swapRB=True, crop=False)
        self.net.setInput(blob)

        #forward pass
        output_layers_names = self.net.getUnconnectedOutLayersNames()
        layer_outputs = self.net.forward(output_layers_names)

        boxes = []
        confidences = []
        class_ids = []

        #process detections
        for output in layer_outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]

                if confidence > 0.5: #threshold
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)

                    x = int(center_x - w / 2)
                    y = int(center_y - h/2)

                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        import torch
        from torchvision.ops import nms 

        if len(boxes) > 0:
            #convert from boxes [x, y, w, h] to [x1, y1, x2, y2](torchvision.nms format)
            boxes_xyxy = []
            for box in boxes:
                x, y, w, h = box
                boxes_xyxy.append([x, y, x + w, y + h])

            #convert to CUDA tensor(with tensor all elements are processed at the same time)
            boxes_tensor = torch.tensor(boxes_xyxy, dtype=torch.float32).cuda()
            scores_tensor = torch.tensor(confidences, dtype=torch.float32).cuda()

            #NMS on GPU
            indices = nms(boxes_tensor, scores_tensor, iou_threshold=0.4)

            #convert back to cpu for processing
            indices = indices.cpu().numpy()
        else:
            indices = []
        
        detections = []
        annotated_image = image.copy()

        if len(indices) > 0:
            for i in indices:
                x, y, w, h = boxes[i]

                #create Detection2D message
                detection = Detection2D()
                detection.bbox.center.position.x = float(x + w/2)
                detection.bbox.center.position.y = float(y + h/2)
                detection.bbox.size_x = float(w)
                detection.bbox.size_y = float(h)

                #add info about class
                hypothesis = ObjectHypothesisWithPose()
                hypothesis.hypothesis.class_id = str(class_ids[i])
                hypothesis.hypothesis.score = confidences[i]
                detection.results.append(hypothesis)

                detections.append(detection)

                #draw bbox
                color = (0, 255, 0)
                cv2.rectangle(annotated_image, (x, y), (x + w, y + h), color, 2)
                label = f'{self.classes[class_ids[i]]}: {confidences[i]:.2f}'
                cv2.putText(annotated_image, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return detections, annotated_image

    
    def dummy_detection(self, image):
        height, width = image.shape[:2]

        #create dummy detections
        detections = []
        annotated_image = image.copy()

        #simulates 2 detected objects
        dummy_boxes = [
            (100, 150, 150, 200),
            (400, 200, 150, 200),
        ]

        for i, (x, y, w, h) in enumerate(dummy_boxes):
            detection = Detection2D()
            detection.bbox.center.position.x = float(x + w/2)
            detection.bbox.center.position.y = float(y + h/2)
            detection.bbox.size_x = float(w)
            detection.bbox.size_y = float(h)

            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = 'object'
            hypothesis.hypothesis.score = 0.85
            detection.results.append(hypothesis)

            detections.append(detection)

            #draw bbox
            cv2.rectangle(annotated_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(annotated_image, f'Object {i+1}', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return detections, annotated_image

def main(args=None):
    rclpy.init(args=args)
    node = YOLONode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
    
if __name__ == '__main__':
    main()


