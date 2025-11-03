import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

# Initialize Mediapipe face detection
mp_face_detection = mp.solutions.face_detection

def get_face_locations(image_path):
    """
    Detect faces in an image using Mediapipe and return bounding boxes.
    Each box is a tuple: (x1, y1, x2, y2)
    """
    # Load image
    image = np.array(Image.open(image_path))
    image_rgb = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    boxes = []
    with mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5) as face_detection:
        results = face_detection.process(image_rgb)
        if results.detections:
            for detection in results.detections:
                # Extract bounding box coordinates
                bboxC = detection.location_data.relative_bounding_box
                h, w, _ = image.shape
                x1 = int(bboxC.xmin * w)
                y1 = int(bboxC.ymin * h)
                x2 = x1 + int(bboxC.width * w)
                y2 = y1 + int(bboxC.height * h)
                boxes.append((x1, y1, x2, y2))
    return boxes
