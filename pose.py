from dataclasses import dataclass

'''
pose estimation. PoseEstimator runs the keypoint model and gives back one Person per detected
person with their keypoints. the pose model only returns anything when it thinks theres a person,
so each Person we hand back already means human_present.
'''

# coco pose keypoint indices
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_EAR = 3
RIGHT_EAR = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12

MIN_KP_CONF = 0.5


@dataclass
class Person:
    id: int
    box: tuple
    keypoints: list     # list of [x, y]
    scores: list        # per keypoint confidence

    def get_keypoint(self, index):
        # (x, y) if we trust the keypoint, otherwise None
        if index >= len(self.keypoints):
            return None
        if self.scores[index] < MIN_KP_CONF:
            return None
        return (self.keypoints[index][0], self.keypoints[index][1])

    def box_height(self):
        return self.box[3] - self.box[1]


class PoseEstimator:
    def __init__(self, weights="yolo26n-pose.pt"):
        self.weights = weights
        self.model = None
        self.last_result = None

    def load_model(self):
        from ultralytics import YOLO       # imported here so Person can be built in tests without torch installed
        self.model = YOLO(self.weights)

    def estimate(self, frame):
        results = self.model.track(frame, persist=True, verbose=False)
        self.last_result = results[0]
        people = []
        kp = results[0].keypoints
        boxes = results[0].boxes
        if kp is None or boxes is None:
            return people
        for i in range(len(boxes)):
            tid = int(boxes.id[i].item()) if boxes.id is not None else i
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()
            xy = kp.xy[i].tolist()
            scores = kp.conf[i].tolist() if kp.conf is not None else [1.0] * len(xy)
            people.append(Person(tid, (x1, y1, x2, y2), xy, scores))
        return people

    def get_keypoint(self, person, index):
        return person.get_keypoint(index)
