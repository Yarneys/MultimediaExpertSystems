from dataclasses import dataclass

'''
object detection side. Detection is the little data class we pass around for one detected thing,
ObjectDetector runs yolo and hands back a list of them. anything under the confidence cutoff gets
dropped here (stage 1, low confidence detections are uncertain so we dont use them).
'''


@dataclass
class Detection:
    box: tuple          # (x1, y1, x2, y2)
    label: str
    confidence: float
    id: int             # track id, -1 if the tracker didnt give us one

    def center(self):
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class ObjectDetector:
    def __init__(self, weights="yolo26n.pt", conf=0.5):
        self.weights = weights
        self.conf = conf
        self.model = None

    def load_model(self):
        from ultralytics import YOLO       # imported here so the data classes can be used without torch installed
        self.model = YOLO(self.weights)

    def detect(self, frame):
        results = self.model.track(frame, persist=True, verbose=False)
        boxes = results[0].boxes
        names = results[0].names
        detections = []
        for i in range(len(boxes)):
            confidence = boxes.conf[i].item()
            if confidence < self.conf:
                continue
            cls = int(boxes.cls[i].item())
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()
            tid = int(boxes.id[i].item()) if boxes.id is not None else -1
            detections.append(Detection((x1, y1, x2, y2), names[cls], confidence, tid))
        return detections
