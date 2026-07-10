"""SafeStore AI — Pose Extractor using MediaPipe Tasks API v0.10.35+"""
import cv2, numpy as np, os, urllib.request
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

BASE_DIR   = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "pose_landmarker_lite.task")
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "pose_landmarker/pose_landmarker_lite/float16/latest/"
              "pose_landmarker_lite.task")
CONNECTIONS = [
    (11,12),(11,13),(13,15),(12,14),(14,16),
    (11,23),(12,24),(23,24),(23,25),(24,26),
    (25,27),(26,28),(0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
]

def download_model():
    if os.path.exists(MODEL_PATH): return
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    print("[POSE] Downloading model (~5MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("[POSE] Downloaded OK")


class PoseExtractor:
    def __init__(self):
        download_model()
        os.environ["MEDIAPIPE_DISABLE_GPU"] = "1"
        opts = PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(
                model_asset_path=MODEL_PATH,
                delegate=mp_tasks.BaseOptions.Delegate.CPU),
            running_mode=VisionTaskRunningMode.IMAGE, num_poses=1,
            min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5, output_segmentation_masks=False)
        self.lm = PoseLandmarker.create_from_options(opts)
        self._marks = None
        print("[POSE] Extractor ready")

    def extract(self, frame):
        try:
            small  = cv2.resize(frame, (256, 256))
            rgb    = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self.lm.detect(mp_img)
            if result.pose_landmarks and len(result.pose_landmarks) > 0:
                self._marks = result.pose_landmarks[0]
                kp = np.array([[p.x, p.y, p.visibility]
                               for p in self._marks]).flatten()
                return kp, result
        except Exception:
            pass
        self._marks = None
        return np.zeros(99), None

    def draw_skeleton(self, frame, color=(0,220,0)):
        if self._marks is None: return frame
        h, w = frame.shape[:2]
        for p in self._marks:
            cv2.circle(frame, (int(p.x*w), int(p.y*h)), 4, color, -1)
        for a, b in CONNECTIONS:
            if a < len(self._marks) and b < len(self._marks):
                cv2.line(frame,
                         (int(self._marks[a].x*w), int(self._marks[a].y*h)),
                         (int(self._marks[b].x*w), int(self._marks[b].y*h)),
                         color, 2)
        return frame

    def close(self):
        self.lm.close()
