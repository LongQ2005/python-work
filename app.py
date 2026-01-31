from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
import numpy as np
import os
import urllib.request
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import threading

app = Flask(__name__)

def download_model():
    model_url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    model_path = "pose_landmarker.task"
    
    if not os.path.exists(model_path):
        print("正在下载模型文件...")
        try:
            urllib.request.urlretrieve(model_url, model_path)
            print("模型文件下载完成")
        except Exception as e:
            print(f"模型文件下载失败: {e}")
            return False
    return True

class SquatDetector:
    def __init__(self):
        if not download_model():
            raise Exception("无法下载模型文件")
        
        base_options = python.BaseOptions(model_asset_path='pose_landmarker.task')
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            output_segmentation_masks=False,
            num_poses=1
        )
        self.detector = vision.PoseLandmarker.create_from_options(options)
        print("Mediapipe Pose 初始化成功")
        
        self.squat_count = 0
        self.squat_state = 'up'
        self.feedback = "准备开始深蹲"
        self.hip_angle = 0
        self.squat_threshold_down = 100
        self.squat_threshold_up = 160
        self.lock = threading.Lock()
    
    def calculate_angle(self, a, b, c):
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians*180.0/np.pi)
        if angle > 180.0:
            angle = 360 - angle
        return angle
    
    def detect_squat(self, hip_angle):
        if hip_angle < self.squat_threshold_down:
            if self.squat_state == 'up':
                self.squat_state = 'down'
                self.feedback = "保持下蹲姿势"
        
        if hip_angle > self.squat_threshold_up:
            if self.squat_state == 'down':
                self.squat_state = 'up'
                self.squat_count += 1
                self.feedback = f"完成深蹲！计数: {self.squat_count}"
    
    def process_frame(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        detection_result = self.detector.detect(mp_image)
        
        result_data = {
            'count': self.squat_count,
            'state': self.squat_state,
            'feedback': self.feedback,
            'hip_angle': self.hip_angle
        }
        
        if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
            landmarks = detection_result.pose_landmarks[0]
            
            if len(landmarks) >= 29:
                left_hip = [landmarks[23].x, landmarks[23].y]
                left_knee = [landmarks[25].x, landmarks[25].y]
                left_ankle = [landmarks[27].x, landmarks[27].y]
                
                right_hip = [landmarks[24].x, landmarks[24].y]
                right_knee = [landmarks[26].x, landmarks[26].y]
                right_ankle = [landmarks[28].x, landmarks[28].y]
                
                left_hip_angle = self.calculate_angle(left_hip, left_knee, left_ankle)
                right_hip_angle = self.calculate_angle(right_hip, right_knee, right_ankle)
                
                with self.lock:
                    self.hip_angle = int((left_hip_angle + right_hip_angle) / 2)
                    self.detect_squat(self.hip_angle)
                    result_data['count'] = self.squat_count
                    result_data['state'] = self.squat_state
                    result_data['feedback'] = self.feedback
                    result_data['hip_angle'] = self.hip_angle
                
                self.draw_landmarks(frame, landmarks)
            else:
                print(f"检测到 {len(landmarks)} 个关键点，需要至少 29 个")
        
        return frame, result_data
    
    def draw_landmarks(self, frame, landmarks):
        h, w = frame.shape[:2]
        
        if len(landmarks) < 29:
            return
        
        nose = (int(landmarks[0].x * w), int(landmarks[0].y * h))
        left_eye = (int(landmarks[1].x * w), int(landmarks[1].y * h))
        right_eye = (int(landmarks[2].x * w), int(landmarks[2].y * h))
        left_ear = (int(landmarks[7].x * w), int(landmarks[7].y * h))
        right_ear = (int(landmarks[8].x * w), int(landmarks[8].y * h))
        
        left_shoulder = (int(landmarks[11].x * w), int(landmarks[11].y * h))
        right_shoulder = (int(landmarks[12].x * w), int(landmarks[12].y * h))
        left_elbow = (int(landmarks[13].x * w), int(landmarks[13].y * h))
        right_elbow = (int(landmarks[14].x * w), int(landmarks[14].y * h))
        left_wrist = (int(landmarks[15].x * w), int(landmarks[15].y * h))
        right_wrist = (int(landmarks[16].x * w), int(landmarks[16].y * h))
        left_hip = (int(landmarks[23].x * w), int(landmarks[23].y * h))
        right_hip = (int(landmarks[24].x * w), int(landmarks[24].y * h))
        left_knee = (int(landmarks[25].x * w), int(landmarks[25].y * h))
        right_knee = (int(landmarks[26].x * w), int(landmarks[26].y * h))
        left_ankle = (int(landmarks[27].x * w), int(landmarks[27].y * h))
        right_ankle = (int(landmarks[28].x * w), int(landmarks[28].y * h))
        
        cv2.line(frame, left_shoulder, right_shoulder, (0, 255, 255), 2)
        cv2.line(frame, left_shoulder, left_hip, (0, 255, 255), 2)
        cv2.line(frame, right_shoulder, right_hip, (0, 255, 255), 2)
        cv2.line(frame, left_hip, right_hip, (0, 255, 255), 2)
        cv2.line(frame, left_shoulder, left_elbow, (0, 255, 255), 2)
        cv2.line(frame, right_shoulder, right_elbow, (0, 255, 255), 2)
        cv2.line(frame, left_elbow, left_wrist, (0, 255, 255), 2)
        cv2.line(frame, right_elbow, right_wrist, (0, 255, 255), 2)
        cv2.line(frame, left_hip, left_knee, (0, 255, 255), 2)
        cv2.line(frame, left_knee, left_ankle, (0, 255, 255), 2)
        cv2.line(frame, right_hip, right_knee, (0, 255, 255), 2)
        cv2.line(frame, right_knee, right_ankle, (0, 255, 255), 2)
        
        cv2.circle(frame, nose, 6, (255, 0, 0), -1)
        cv2.circle(frame, left_eye, 4, (255, 0, 0), -1)
        cv2.circle(frame, right_eye, 4, (255, 0, 0), -1)
        cv2.circle(frame, left_ear, 4, (255, 0, 0), -1)
        cv2.circle(frame, right_ear, 4, (255, 0, 0), -1)
        
        cv2.circle(frame, left_shoulder, 6, (0, 255, 0), -1)
        cv2.circle(frame, right_shoulder, 6, (0, 255, 0), -1)
        cv2.circle(frame, left_elbow, 6, (0, 255, 0), -1)
        cv2.circle(frame, right_elbow, 6, (0, 255, 0), -1)
        cv2.circle(frame, left_wrist, 6, (0, 255, 0), -1)
        cv2.circle(frame, right_wrist, 6, (0, 255, 0), -1)
        cv2.circle(frame, left_hip, 6, (0, 255, 0), -1)
        cv2.circle(frame, right_hip, 6, (0, 255, 0), -1)
        cv2.circle(frame, left_knee, 6, (0, 255, 0), -1)
        cv2.circle(frame, right_knee, 6, (0, 255, 0), -1)
        cv2.circle(frame, left_ankle, 6, (0, 255, 0), -1)
        cv2.circle(frame, right_ankle, 6, (0, 255, 0), -1)
    
    def reset(self):
        with self.lock:
            self.squat_count = 0
            self.squat_state = 'up'
            self.feedback = "准备开始深蹲"
            self.hip_angle = 0

detector = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    def generate():
        global detector
        if detector is None:
            detector = SquatDetector()
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("无法打开摄像头，尝试其他索引...")
            for i in range(1, 5):
                cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    print(f"成功打开摄像头索引 {i}")
                    break
                else:
                    print(f"无法打开摄像头索引 {i}")
            
            if not cap.isOpened():
                print("无法打开任何摄像头")
                return
        
        print("摄像头已打开，开始视频流...")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("无法读取摄像头画面")
                    break
                
                frame, result_data = detector.process_frame(frame)
                
                ret, buffer = cv2.imencode('.jpg', frame)
                frame_bytes = buffer.tobytes()
                
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        except Exception as e:
            print(f"视频流生成错误: {e}")
        finally:
            cap.release()
            print("摄像头已释放")
    
    return Response(generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_stats')
def get_stats():
    global detector
    if detector is None:
        return jsonify({
            'count': 0,
            'state': 'up',
            'feedback': '准备开始深蹲',
            'hip_angle': 0
        })
    
    with detector.lock:
        return jsonify({
            'count': detector.squat_count,
            'state': detector.squat_state,
            'feedback': detector.feedback,
            'hip_angle': detector.hip_angle
        })

@app.route('/reset', methods=['POST'])
def reset():
    global detector
    if detector is not None:
        detector.reset()
    return jsonify({'message': '计数器已重置', 'count': 0})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
