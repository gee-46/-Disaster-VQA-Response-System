import os
from PIL import Image


class ObjectDetector:
    model = None

    def detect_objects(self, image):
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics import YOLO

        if self.model is None:
            self.model = YOLO(os.getenv("YOLO_SOURCE", "yolov8n.pt"))
        result = self.model(image, verbose=False)[0]
        objects = [
            dict(label=result.names[int(box.cls.item())],
                 confidence=round(box.conf.item(), 4),
                 box=list(map(int, box.xyxy[0].tolist())))
            for box in result.boxes
        ]
        annotated = Image.fromarray(result.plot()[:, :, ::-1]) if objects else None
        return annotated, objects


object_detector = ObjectDetector()
