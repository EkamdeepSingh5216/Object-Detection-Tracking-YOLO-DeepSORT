"""
detector.py
Object DETECTION using a pre-trained YOLOv8 Nano model (Ultralytics).
If models/yolov8n.pt is missing, it is downloaded automatically.
"""

import os
import shutil
import urllib.request

from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "yolov8n.pt")
MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"


def ensure_model_exists():
    """Make sure models/yolov8n.pt exists. Download it if it is missing."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
        return MODEL_PATH

    print("[INFO] yolov8n.pt not found. Downloading (about 6 MB)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as err:
        print(f"[WARN] Direct download failed ({err}). Trying Ultralytics auto-download...")
        try:
            YOLO("yolov8n.pt")
            if os.path.exists("yolov8n.pt"):
                shutil.move("yolov8n.pt", MODEL_PATH)
        except Exception as err2:
            raise RuntimeError(
                "Could not download yolov8n.pt. Check your internet connection, or download it "
                f"manually from:\n{MODEL_URL}\nand place it inside the 'models' folder."
            ) from err2

    print("[INFO] Model ready:", MODEL_PATH)
    return MODEL_PATH


class YOLODetector:
    """Wrapper around the YOLOv8 model."""

    def __init__(self, conf_threshold=0.4):
        self.conf_threshold = conf_threshold
        path = ensure_model_exists()
        self.model = YOLO(path)
        self.class_names = self.model.names
        print("[INFO] YOLOv8n loaded.")

    def detect(self, frame):
        """
        Run YOLO on one frame (NumPy BGR image).
        Returns a list of: ([x, y, w, h], confidence, class_name)
        which is the format Deep SORT expects.
        """
        results = self.model(frame, conf=self.conf_threshold, verbose=False)[0]

        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            name = self.class_names[cls_id]
            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, name))

        return detections