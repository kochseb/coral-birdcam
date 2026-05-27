import cv2
import numpy as np
import os
import subprocess
import time
import logging
from datetime import datetime
from dotenv import load_dotenv
import tflite_runtime.interpreter as tflite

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
    def __init__(self, youtube_url, width, height, fps):
        self.youtube_url = youtube_url
        self.width = width
        self.height = height
        self.fps = fps
        self.process = None
        self._start_ffmpeg()

    def _start_ffmpeg(self):
        command = [
            'ffmpeg',
            '-y',
            '-f', 'rawvideo',
            '-vcodec', 'rawvideo',
            '-pix_fmt', 'bgr24',
            '-s', f"{self.width}x{self.height}",
            '-r', str(self.fps),
            '-i', '-',
            '-c:v', 'libx264',
            '-preset', 'veryfast',
            '-b:v', '4000k',
            '-maxrate', '4000k',
            '-bufsize', '8000k',
            '-pix_fmt', 'yuv420p',
            '-g', str(self.fps * 2),
            '-f', 'flv',
            self.youtube_url
        ]
        logger.info(f"Starting FFmpeg process for YouTube streaming.")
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
    conf_threshold = float(os.getenv("CONFIDENCE_THRESHOLD", 0.5))
    snapshot_threshold = float(os.getenv("SNAPSHOT_THRESHOLD", 0.5))

    os.makedirs("snapshots", exist_ok=True)

    video_source = VideoSource(camera_url)
    width, height, fps = video_source.get_dimensions()

    detector = BirdDetector(model_path, conf_threshold)
    streamer = Streamer(youtube_url, width, height, fps)

    logger.info("Starting main loop...")
    try:
        while True:
            frame = video_source.get_frame()
            if frame is None:
                continue

            detections = detector.detect(frame)

            for det in detections:
                box, class_id, score = det

                if class_id == bird_class_id:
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

            streamer.send_frame(frame)

    except KeyboardInterrupt:
        logger.info("Stopping...")
    finally:
        video_source.release()
        streamer.release()

if __name__ == "__main__":
    main()
