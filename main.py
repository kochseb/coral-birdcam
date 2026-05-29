import cv2
import numpy as np
import os
import subprocess
import time
import logging
from datetime import datetime
from dotenv import load_dotenv
import tflite_runtime.interpreter as tflite
import requests

# Logging Setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

class VideoSource:
    def __init__(self, url):
        self.url = url
        self.cap = None
        self._connect()

    def _connect(self):
        logger.info(f"Connecting to RTSP stream: {self.url}")
        self.cap = cv2.VideoCapture(self.url)
        if not self.cap.isOpened():
            logger.error("Failed to open video source.")

    def get_frame(self):
        if self.cap is None or not self.cap.isOpened():
            self._connect()
            if not self.cap.isOpened():
                time.sleep(5)
                return None

        ret, frame = self.cap.read()
        if not ret:
            logger.warning("Failed to receive frame. Reconnecting...")
            self.cap.release()
            time.sleep(5)
            return None
        return frame

    def get_dimensions(self):
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0: fps = 25 # Fallback
        return width, height, fps

    def release(self):
        if self.cap:
            self.cap.release()

def apply_privacy_blur(frame, box):
    x1, y1, x2, y2 = box
    # Ensure coordinates are within frame
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return frame

    # Pixellate: downscale and upscale
    roi_w, roi_h = x2 - x1, y2 - y1
    temp = cv2.resize(roi, (max(1, roi_w // 15), max(1, roi_h // 15)), interpolation=cv2.INTER_NEAREST)
    pixellated = cv2.resize(temp, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)

    frame[y1:y2, x1:x2] = pixellated
    return frame

class HUDManager:
    def __init__(self, city_name, api_key, enable_privacy_blur):
        self.city_name = city_name
        self.api_key = api_key
        self.enable_privacy_blur = enable_privacy_blur
        self.weather_data = "Weather: Loading..."
        self.last_weather_update = 0
        self.bird_count = 0
        self.fps = 0
        self.tpu_latency = 0

    def update_weather(self):
        # Update weather every 15 minutes
        if time.time() - self.last_weather_update > 900:
            if not self.api_key or "your_" in self.api_key:
                self.weather_data = f"Weather in {self.city_name}: 18°C, Clear (Mockup)"
            else:
                try:
                    url = f"http://api.openweathermap.org/data/2.5/weather?q={self.city_name}&appid={self.api_key}&units=metric"
                    response = requests.get(url, timeout=5).json()
                    temp = response['main']['temp']
                    desc = response['weather'][0]['description']
                    self.weather_data = f"Weather: {temp}°C, {desc.capitalize()}"
                except Exception:
                    self.weather_data = "Weather: Service unavailable"
            self.last_weather_update = time.time()

    def draw(self, frame):
        self.update_weather()

        h, w = frame.shape[:2]

        # Draw semi-transparent background for HUD
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 40), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        # HUD Text
        padding = 10
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        color = (255, 255, 255)

        # 1. Weather
        cv2.putText(frame, self.weather_data, (padding, 25), font, font_scale, color, thickness)

        # 2. Bird Counter
        counter_text = f"Birds sighted: {self.bird_count}"
        cv2.putText(frame, counter_text, (w // 3, 25), font, font_scale, (0, 255, 255), thickness)

        # 3. Privacy Status
        privacy_text = f"Privacy Filter: {'Active' if self.enable_privacy_blur else 'Off'}"
        p_color = (0, 255, 0) if self.enable_privacy_blur else (0, 0, 255)
        cv2.putText(frame, privacy_text, (2 * w // 3, 25), font, font_scale, p_color, thickness)

        # 4. System Info (Bottom Left)
        cv2.rectangle(frame, (0, h-25), (250, h), (0,0,0), -1)
        sys_info = f"FPS: {self.fps:.1f} | TPU: {self.tpu_latency:.1f}ms"
        cv2.putText(frame, sys_info, (padding, h-8), font, 0.4, (200, 200, 200), 1)

class BirdDetector:
    def __init__(self, model_path, confidence_threshold=0.5):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        self._load_model()

    def _load_model(self):
        logger.info(f"Loading model: {self.model_path}")
        try:
            # Try to load with Edge TPU delegate
            self.interpreter = tflite.Interpreter(
                model_path=self.model_path,
                experimental_delegates=[tflite.load_delegate('libedgetpu.so.1')]
            )
        except Exception as e:
            logger.warning(f"Failed to load Edge TPU delegate, falling back to CPU: {e}")
            self.interpreter = tflite.Interpreter(model_path=self.model_path)

        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        logger.info("Model loaded successfully.")

    def detect(self, frame):
        # YOLOv11 preprocessing (resize and normalize)
        # Note: This is a placeholder for the actual YOLOv11 output parsing
        # which depends on the exact model export format.
        input_shape = self.input_details[0]['shape']
        input_data = cv2.resize(frame, (input_shape[2], input_shape[1]))
        input_data = np.expand_dims(input_data, axis=0)

        if self.input_details[0]['dtype'] == np.uint8:
            input_data = input_data.astype(np.uint8)
        else:
            input_data = input_data.astype(np.float32) / 255.0

        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()

        # Extract output (This parsing logic needs to match YOLOv11 TFLite format)
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])

        # Placeholder for detections: list of [box, class_id, score]
        # boxes in format [x1, y1, x2, y2]
        detections = []

        # TODO: Implement proper YOLOv11 output parsing here.
        # This varies based on whether it's an 'anchors' or 'anchor-free' export.

        return detections

class Streamer:
    def __init__(self, youtube_url, width, height, fps, enable_audio=False, camera_url=None):
        self.youtube_url = youtube_url
        self.width = width
        self.height = height
        self.fps = fps
        self.enable_audio = enable_audio
        self.camera_url = camera_url
        self.process = None
        self._start_ffmpeg()

    def _start_ffmpeg(self):
        # Input 0: Pipe from Python (Video)
        command = [
            'ffmpeg',
            '-y',
            '-f', 'rawvideo',
            '-vcodec', 'rawvideo',
            '-pix_fmt', 'bgr24',
            '-s', f"{self.width}x{self.height}",
            '-r', str(self.fps),
            '-i', '-',
        ]

        # Input 1: RTSP Stream (for Audio)
        if self.enable_audio and self.camera_url:
            command += ['-i', self.camera_url]

        # Output configuration
        command += [
            '-c:v', 'libx264',
            '-preset', 'veryfast',
            '-b:v', '4000k',
            '-maxrate', '4000k',
            '-bufsize', '8000k',
            '-pix_fmt', 'yuv420p',
            '-g', str(self.fps * 2),
        ]

        if self.enable_audio and self.camera_url:
            # Map video from input 0 and audio from input 1
            command += [
                '-map', '0:v',
                '-map', '1:a',
                '-c:a', 'aac',
                '-b:a', '128k',
                '-shortest'
            ]
        else:
            # No audio
            command += ['-an']

        command += [
            '-f', 'flv',
            self.youtube_url
        ]

        logger.info(f"Starting FFmpeg process. Audio enabled: {self.enable_audio}")
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE)

    def send_frame(self, frame):
        if self.process and self.process.poll() is None:
            try:
                self.process.stdin.write(frame.tobytes())
            except Exception as e:
                logger.error(f"Error writing to FFmpeg: {e}")
                self._start_ffmpeg()
        else:
            logger.warning("FFmpeg process not running. Restarting...")
            self._start_ffmpeg()

    def release(self):
        if self.process:
            self.process.stdin.close()
            self.process.wait()

def main():
    # Setup
    camera_url = os.getenv("CAMERA_URL")
    youtube_key = os.getenv("YOUTUBE_STREAM_KEY")
    youtube_url = f"rtmp://a.rtmp.youtube.com/live2/{youtube_key}"
    model_path = os.getenv("MODEL_PATH")
    bird_class_id = int(os.getenv("BIRD_CLASS_ID", 14))
    person_class_id = int(os.getenv("PERSON_CLASS_ID", 0))
    conf_threshold = float(os.getenv("CONFIDENCE_THRESHOLD", 0.5))
    snapshot_threshold = float(os.getenv("SNAPSHOT_THRESHOLD", 0.5))

    enable_audio = os.getenv("ENABLE_AUDIO", "false").lower() == "true"
    enable_privacy_blur = os.getenv("ENABLE_PRIVACY_BLUR", "false").lower() == "true"
    enable_hud = os.getenv("ENABLE_HUD", "true").lower() == "true"
    weather_api_key = os.getenv("WEATHER_API_KEY")
    city_name = os.getenv("CITY_NAME", "Halle (Saale)")

    os.makedirs("snapshots", exist_ok=True)

    video_source = VideoSource(camera_url)

    # Wait for first valid frame to get dimensions
    logger.info("Waiting for first valid frame from camera...")
    frame = None
    while frame is None:
        frame = video_source.get_frame()
        if frame is None:
            time.sleep(2)

    width, height, fps = video_source.get_dimensions()
    logger.info(f"Stream dimensions: {width}x{height} @ {fps} FPS")

    detector = BirdDetector(model_path, conf_threshold)
    streamer = Streamer(youtube_url, width, height, fps, enable_audio, camera_url)
    hud = HUDManager(city_name, weather_api_key, enable_privacy_blur)

    logger.info("Starting main loop...")
    last_time = time.time()
    try:
        while True:
            start_run = time.time()
            if frame is None:
                frame = video_source.get_frame()

            if frame is None:
                continue

            inf_start = time.time()
            detections = detector.detect(frame)
            hud.tpu_latency = (time.time() - inf_start) * 1000

            bird_detected_in_frame = False
            for det in detections:
                box, class_id, score = det

                # Privacy Blur logic (before drawing boxes for birds)
                if enable_privacy_blur and class_id == person_class_id and score > 0.4:
                    frame = apply_privacy_blur(frame, box)
                    continue # Don't draw box for persons if blurred

                if class_id == bird_class_id:
                    bird_detected_in_frame = True
                    # Draw bounding box
                    x1, y1, x2, y2 = box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"Bird: {score:.1%}"
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                    # Snapshot logic
                    if score < snapshot_threshold:
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        snap_path = f"snapshots/bird_lowconf_{timestamp}.jpg"
                        cv2.imwrite(snap_path, frame)
                        logger.info(f"Saved snapshot: {snap_path}")

            if bird_detected_in_frame:
                hud.bird_count += 1

            # HUD
            if enable_hud:
                hud.draw(frame)

            streamer.send_frame(frame)

            # FPS Calculation
            end_run = time.time()
            dt = end_run - last_time
            last_time = end_run
            if dt > 0:
                hud.fps = 0.9 * hud.fps + 0.1 * (1.0 / dt)

            frame = None # Reset frame for next iteration

    except KeyboardInterrupt:
        logger.info("Stopping...")
    finally:
        video_source.release()
        streamer.release()

if __name__ == "__main__":
    main()
