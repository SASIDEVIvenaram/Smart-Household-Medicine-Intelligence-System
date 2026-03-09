# detection.py
# Smart Household Medicine Intelligence System
# YOLO-based Medicine Object Detection Module

import cv2
import numpy as np
from ultralytics import YOLO


class MedicineDetector:
    """
    Detects medicine strips/bottles using a fine-tuned YOLOv8 model.
    Falls back to full-image crop if no detections found.
    """

    def __init__(
        self,
        model_path: str = "runs/content/runs/detect/medicine_detection/strip_yolo26s4/weights/best.pt",
    ):
        print(f"🔍 Loading YOLO model from: {model_path}")
        self.model = YOLO(model_path)

    def detect(self, image: np.ndarray, conf: float = 0.5) -> list[dict]:
        """
        Run YOLO detection on a preprocessed image.

        Returns:
            List of dicts with keys: bbox, confidence, class
        """
        results = self.model(image, conf=conf, verbose=False)
        detections = []

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                confidence = float(box.conf[0])
                class_id   = int(box.cls[0])
                class_name = result.names.get(class_id, "medicine")

                detections.append({
                    "bbox":       (x1, y1, x2, y2),
                    "confidence": round(confidence, 3),
                    "class":      class_name,
                })

        return detections

    def crop_detections(
        self, image: np.ndarray, detections: list[dict]
    ) -> list[np.ndarray]:
        """
        Crop the detected bounding boxes from the image.
        If no detections, returns the full image as one crop.
        """
        if not detections:
            print("⚠️  No detections — using full image as crop.")
            return [image]

        crops = []
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            # Add small padding
            pad = 10
            h, w = image.shape[:2]
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad)
            y2 = min(h, y2 + pad)
            crops.append(image[y1:y2, x1:x2])

        return crops

    def draw_detections(
        self, image: np.ndarray, detections: list[dict]
    ) -> np.ndarray:
        """Draw bounding boxes on the image for visualization."""
        vis = image.copy()
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = f"{det['class']} {det['confidence']:.2f}"
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                vis, label, (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
            )
        return vis