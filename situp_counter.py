import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import math
import time

class SitupCounter:
    def __init__(self):
        # Initialize model
        self.model = None
        self.load_model()
        
        # Sit-up counting variables
        self.situp_count = 0
        self.is_up = False
        self.last_angle = 0
        
        # Angle thresholds for sit-up detection
        self.UP_THRESHOLD = 45      # Angle when sitting up
        self.DOWN_THRESHOLD = 120   # Angle when lying down
        self.MIN_CONFIDENCE = 0.3   # Minimum confidence for keypoints
        
        # MoveNet keypoint indices
        self.KEYPOINTS = {
            'nose': 0,
            'left_eye': 1,
            'right_eye': 2,
            'left_ear': 3,
            'right_ear': 4,
            'left_shoulder': 5,
            'right_shoulder': 6,
            'left_elbow': 7,
            'right_elbow': 8,
            'left_wrist': 9,
            'right_wrist': 10,
            'left_hip': 11,
            'right_hip': 12,
            'left_knee': 13,
            'right_knee': 14,
            'left_ankle': 15,
            'right_ankle': 16
        }
        
        # Colors for visualization
        self.colors = {
            'keypoint': (0, 255, 255),    # Yellow
            'skeleton': (0, 255, 0),      # Green
            'angle_line': (255, 0, 255),  # Magenta
            'text': (255, 255, 255)       # White
        }
    
    def load_model(self):
        """Load MoveNet model from TensorFlow Hub"""
        print("Loading MoveNet model...")
        try:
            # Load MoveNet Lightning model (faster but less accurate)
            # For better accuracy, use: "https://tfhub.dev/google/movenet/singlepose/thunder/4"
            model_url = "https://tfhub.dev/google/movenet/singlepose/lightning/4"
            self.model = hub.load(model_url)
            self.movenet = self.model.signatures['serving_default']
            print("MoveNet model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            exit(1)
    
    def preprocess_frame(self, frame):
        """Preprocess frame for MoveNet input"""
        # Resize frame to 192x192 (MoveNet input size)
        input_frame = cv2.resize(frame, (192, 192))
        input_frame = cv2.cvtColor(input_frame, cv2.COLOR_BGR2RGB)
        
        # Convert to tensor
        input_tensor = tf.cast(input_frame, dtype=tf.int32)
        input_tensor = tf.expand_dims(input_tensor, axis=0)
        
        return input_tensor
    
    def get_keypoints(self, frame):
        """Get keypoints from MoveNet model"""
        try:
            input_tensor = self.preprocess_frame(frame)
            
            # Run inference
            outputs = self.movenet(input_tensor)
            keypoints = outputs['output_0'].numpy()[0, 0, :, :]
            
            # Scale keypoints to frame dimensions
            h, w = frame.shape[:2]
            scaled_keypoints = []
            
            for i in range(17):  # 17 keypoints in MoveNet
                y = int(keypoints[i, 0] * h)
                x = int(keypoints[i, 1] * w)
                confidence = keypoints[i, 2]
                scaled_keypoints.append((x, y, confidence))
            
            return scaled_keypoints
        
        except Exception as e:
            print(f"Error getting keypoints: {e}")
            return None
    
    def calculate_angle(self, point1, point2, point3):
        """Calculate angle between three points"""
        try:
            # Calculate vectors
            vector1 = np.array([point1[0] - point2[0], point1[1] - point2[1]])
            vector2 = np.array([point3[0] - point2[0], point3[1] - point2[1]])
            
            # Calculate angle using dot product
            cosine_angle = np.dot(vector1, vector2) / (np.linalg.norm(vector1) * np.linalg.norm(vector2))
            cosine_angle = np.clip(cosine_angle, -1.0, 1.0)  # Ensure valid range
            
            angle = np.arccos(cosine_angle)
            angle_degrees = np.degrees(angle)
            
            return angle_degrees
        except:
            return 0
    
    def detect_situp(self, keypoints):
        """Detect sit-up based on hip angle"""
        left_shoulder = keypoints[self.KEYPOINTS['left_shoulder']]
        left_hip = keypoints[self.KEYPOINTS['left_hip']]
        left_knee = keypoints[self.KEYPOINTS['left_knee']]
        
        right_shoulder = keypoints[self.KEYPOINTS['right_shoulder']]
        right_hip = keypoints[self.KEYPOINTS['right_hip']]
        right_knee = keypoints[self.KEYPOINTS['right_knee']]
        
        # Check visibility of key points
        left_visible = (left_shoulder[2] > self.MIN_CONFIDENCE and 
                       left_hip[2] > self.MIN_CONFIDENCE and 
                       left_knee[2] > self.MIN_CONFIDENCE)
        
        right_visible = (right_shoulder[2] > self.MIN_CONFIDENCE and 
                        right_hip[2] > self.MIN_CONFIDENCE and 
                        right_knee[2] > self.MIN_CONFIDENCE)
        
        if not (left_visible or right_visible):
            return None, "Not Detected"
        
        # Use the side with better visibility or average both sides
        if left_visible and right_visible:
            # Use average of both sides for better stability
            shoulder = ((left_shoulder[0] + right_shoulder[0]) // 2,
                       (left_shoulder[1] + right_shoulder[1]) // 2)
            hip = ((left_hip[0] + right_hip[0]) // 2,
                  (left_hip[1] + right_hip[1]) // 2)
            knee = ((left_knee[0] + right_knee[0]) // 2,
                   (left_knee[1] + right_knee[1]) // 2)
        elif left_visible:
            shoulder = (left_shoulder[0], left_shoulder[1])
            hip = (left_hip[0], left_hip[1])
            knee = (left_knee[0], left_knee[1])
        else:
            shoulder = (right_shoulder[0], right_shoulder[1])
            hip = (right_hip[0], right_hip[1])
            knee = (right_knee[0], right_knee[1])
        
        # Calculate hip angle (shoulder-hip-knee)
        hip_angle = self.calculate_angle(shoulder, hip, knee)
        
        # Determine position and count sit-ups
        position = "Unknown"
        if hip_angle < self.UP_THRESHOLD:
            position = "Up"
            if not self.is_up:
                self.situp_count += 1
                self.is_up = True
                print(f"Sit-up #{self.situp_count} completed!")
        elif hip_angle > self.DOWN_THRESHOLD:
            position = "Down"
            self.is_up = False
        else:
            position = "Transition"
        
        self.last_angle = hip_angle
        return hip_angle, position
    
    def draw_keypoints(self, frame, keypoints):
        """Draw keypoints on frame"""
        for i, (x, y, confidence) in enumerate(keypoints):
            if confidence > self.MIN_CONFIDENCE:
                cv2.circle(frame, (x, y), 5, self.colors['keypoint'], -1)
                cv2.circle(frame, (x, y), 5, (0, 0, 0), 2)
    
    def draw_skeleton(self, frame, keypoints):
        """Draw skeleton connections"""
        # Define skeleton connections
        connections = [
            ('left_shoulder', 'right_shoulder'),
            ('left_shoulder', 'left_elbow'),
            ('left_elbow', 'left_wrist'),
            ('right_shoulder', 'right_elbow'),
            ('right_elbow', 'right_wrist'),
            ('left_shoulder', 'left_hip'),
            ('right_shoulder', 'right_hip'),
            ('left_hip', 'right_hip'),
            ('left_hip', 'left_knee'),
            ('left_knee', 'left_ankle'),
            ('right_hip', 'right_knee'),
            ('right_knee', 'right_ankle')
        ]
        
        for connection in connections:
            start_idx = self.KEYPOINTS[connection[0]]
            end_idx = self.KEYPOINTS[connection[1]]
            
            start_point = keypoints[start_idx]
            end_point = keypoints[end_idx]
            
            if (start_point[2] > self.MIN_CONFIDENCE and 
                end_point[2] > self.MIN_CONFIDENCE):
                cv2.line(frame, 
                        (start_point[0], start_point[1]),
                        (end_point[0], end_point[1]),
                        self.colors['skeleton'], 2)
    
    def draw_angle_indicator(self, frame, keypoints, angle):
        """Draw angle indicator on the hip"""
        left_hip = keypoints[self.KEYPOINTS['left_hip']]
        right_hip = keypoints[self.KEYPOINTS['right_hip']]
        
        # Use the hip with better confidence
        if left_hip[2] > right_hip[2]:
            hip_point = (left_hip[0], left_hip[1])
        else:
            hip_point = (right_hip[0], right_hip[1])
        
        if angle is not None:
            # Draw angle text
            text = f"{int(angle)}"
            cv2.putText(frame, text, 
                       (hip_point[0] + 20, hip_point[1] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                       self.colors['text'], 2)
    
    def draw_info(self, frame, angle, position):
        """Draw information overlay"""
        h, w = frame.shape[:2]
        
        # Create semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (400, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Draw text information
        info_text = [
            f"Sit-ups: {self.situp_count}",
            f"Hip Angle: {int(angle) if angle else '--'} degrees",
            f"Position: {position}",
            f"Status: {'UP' if self.is_up else 'DOWN'}"
        ]
        
        for i, text in enumerate(info_text):
            y_pos = 35 + i * 25
            cv2.putText(frame, text, (20, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                       self.colors['text'], 2)
    
    def run(self):
        """Main function to run the sit-up counter"""
        # Initialize camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        # Set camera resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("Starting sit-up counter...")
        print("Instructions:")
        print("- Position yourself sideways to the camera")
        print("- Lie on your back with knees bent")
        print("- Perform sit-ups - the system will count automatically")
        print("- Press 'q' to quit, 'r' to reset counter")
        
        fps_counter = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Get keypoints from MoveNet
            keypoints = self.get_keypoints(frame)
            
            if keypoints is not None:
                # Draw pose estimation
                self.draw_keypoints(frame, keypoints)
                self.draw_skeleton(frame, keypoints)
                
                # Detect sit-up
                angle, position = self.detect_situp(keypoints)
                
                # Draw angle indicator
                self.draw_angle_indicator(frame, keypoints, angle)
                
                # Draw information overlay
                self.draw_info(frame, angle, position)
            else:
                # Draw error message
                cv2.putText(frame, "Pose not detected", (50, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Calculate and display FPS
            fps_counter += 1
            if fps_counter % 30 == 0:
                end_time = time.time()
                fps = 30 / (end_time - start_time)
                start_time = end_time
                print(f"FPS: {fps:.1f}")
            
            # Display frame
            cv2.imshow('Sit-up Counter - MoveNet', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.situp_count = 0
                self.is_up = False
                print("Counter reset!")
            elif key == ord('h'):
                print("\nControls:")
                print("- 'q': Quit")
                print("- 'r': Reset counter")
                print("- 'h': Show help")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print(f"\nSession completed! Total sit-ups: {self.situp_count}")

def main():
    """Main function"""
    print("=== Sit-up Counter with MoveNet ===")
    print("Initializing...")
    
    # Check if required packages are installed
    try:
        import cv2
        import tensorflow as tf
        import tensorflow_hub as hub
        print("All required packages found!")
    except ImportError as e:
        print(f"Missing required package: {e}")
        print("Please install required packages:")
        print("pip install opencv-python tensorflow tensorflow-hub numpy")
        return
    
    # Create and run sit-up counter
    counter = SitupCounter()
    counter.run()

if __name__ == "__main__":
    main()