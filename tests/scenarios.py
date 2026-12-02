"""
scripted scenarios for the tests. we build Person and Detection objects by hand so we can drive
the real tracker / fact extractor / inference engine without running the yolo models. each scenario
is a short sequence of frames meant to trigger one activity.
"""
import math

import pose
from detection import Detection
from pose import Person

# a person standing roughly upright. box is 200 wide, 600 tall, so body height = 600 and the
# "15% of body height" movement threshold works out to 90 px.
PERSON_ID = 1
BOX = (800.0, 100.0, 1000.0, 700.0)

BASE = {
    pose.NOSE: (900.0, 160.0),
    pose.LEFT_EAR: (884.0, 165.0),
    pose.RIGHT_EAR: (916.0, 165.0),
    pose.LEFT_SHOULDER: (860.0, 260.0),
    pose.RIGHT_SHOULDER: (940.0, 260.0),
    pose.LEFT_ELBOW: (850.0, 360.0),
    pose.RIGHT_ELBOW: (950.0, 360.0),
    pose.LEFT_WRIST: (845.0, 450.0),
    pose.RIGHT_WRIST: (955.0, 450.0),
    pose.LEFT_HIP: (870.0, 470.0),
    pose.RIGHT_HIP: (930.0, 470.0),
}


def make_person(points, box=BOX, pid=PERSON_ID):
    # fill a 17 slot keypoint list, score 0.9 for the points we set and 0.0 for the rest
    xy = [[0.0, 0.0] for _ in range(17)]
    scores = [0.0] * 17
    for idx, (x, y) in points.items():
        xy[idx] = [x, y]
        scores[idx] = 0.9
    return Person(pid, box, xy, scores)


def shift(points, dx, dy):
    return {idx: (x + dx, y + dy) for idx, (x, y) in points.items()}


def object_at(wrist, elbow, label, oid):
    # sized to sit inside the hand region (radius 0.6 * forearm) so IoU with it clears 0.30
    r = 0.6 * math.dist(wrist, elbow)
    half = 0.7 * r
    box = (wrist[0] - half, wrist[1] - half, wrist[0] + half, wrist[1] + half)
    return Detection(box, label, 0.9, oid)


def stationary():
    # standing still, no objects, hips fixed. fps is low so 5 seconds is only 15 frames.
    frames = [([], [make_person(BASE)]) for _ in range(20)]
    return frames, 3.0, "stationary"


def waving():
    # right hand raised above the shoulder and sweeping up and down, nothing in the hand
    frames = []
    for i in range(14):
        up = (i % 2 == 0)
        pts = dict(BASE)
        pts[pose.RIGHT_ELBOW] = (950.0, 300.0)
        pts[pose.RIGHT_WRIST] = (955.0, 150.0 if up else 250.0)   # both ends above the shoulder (260)
        frames.append(([], [make_person(pts)]))
    return frames, 10.0, "waving"


def talking_on_phone():
    # phone raised to the ear. the arm travels up over the window (so arm_moving) then holds.
    frames = []
    for i in range(12):
        pts = dict(BASE)
        if i < 6:
            # arm on the way up
            pts[pose.RIGHT_ELBOW] = (948.0, 300.0 - i * 10)
            pts[pose.RIGHT_WRIST] = (930.0, 440.0 - i * 40)
        else:
            pts[pose.RIGHT_ELBOW] = (948.0, 230.0)
            pts[pose.RIGHT_WRIST] = (922.0, 175.0)       # right at the ear (916, 165)
        wrist = pts[pose.RIGHT_WRIST]
        elbow = pts[pose.RIGHT_ELBOW]
        det = object_at(wrist, elbow, "cell phone", 100)
        frames.append(([det], [make_person(pts)]))
    return frames, 10.0, "talking_on_phone"


def using_phone():
    # phone held in front of the chest, arm comes up to get there
    frames = []
    for i in range(12):
        pts = dict(BASE)
        if i < 6:
            pts[pose.RIGHT_ELBOW] = (945.0, 420.0 - i * 15)
            pts[pose.RIGHT_WRIST] = (905.0, 500.0 - i * 25)
        else:
            pts[pose.RIGHT_ELBOW] = (945.0, 330.0)
            pts[pose.RIGHT_WRIST] = (900.0, 360.0)       # between shoulders, below them, above hips
        wrist = pts[pose.RIGHT_WRIST]
        elbow = pts[pose.RIGHT_ELBOW]
        det = object_at(wrist, elbow, "cell phone", 101)
        frames.append(([det], [make_person(pts)]))
    return frames, 10.0, "using_phone"


def drinking():
    # cup rising toward the face
    frames = []
    for i in range(12):
        pts = dict(BASE)
        pts[pose.RIGHT_ELBOW] = (945.0, 340.0 - i * 6)
        pts[pose.RIGHT_WRIST] = (915.0, 440.0 - i * 20)   # climbs toward the nose over time
        wrist = pts[pose.RIGHT_WRIST]
        elbow = pts[pose.RIGHT_ELBOW]
        det = object_at(wrist, elbow, "cup", 102)
        frames.append(([det], [make_person(pts)]))
    return frames, 10.0, "drinking"


def reading():
    # book lifted from the lap up to reading height, so the arm clears the movement threshold
    frames = []
    for i in range(12):
        osc = 6.0 if i % 2 == 0 else -6.0
        pts = dict(BASE)
        pts[pose.RIGHT_ELBOW] = (945.0, 360.0)
        pts[pose.RIGHT_WRIST] = (905.0, max(330.0, 440.0 - i * 15.0) + osc)
        wrist = pts[pose.RIGHT_WRIST]
        elbow = pts[pose.RIGHT_ELBOW]
        det = object_at(wrist, elbow, "book", 103)
        frames.append(([det], [make_person(pts)]))
    return frames, 10.0, "reading"


def carrying():
    # walking across the frame holding a cup, so hips move with the wrist but it never nears the face
    frames = []
    for i in range(12):
        pts = shift(BASE, i * 25.0, 0.0)
        pts[pose.RIGHT_ELBOW] = (950.0 + i * 25.0, 360.0)
        pts[pose.RIGHT_WRIST] = (945.0 + i * 25.0, 430.0)
        box = (BOX[0] + i * 25.0, BOX[1], BOX[2] + i * 25.0, BOX[3])
        wrist = pts[pose.RIGHT_WRIST]
        elbow = pts[pose.RIGHT_ELBOW]
        det = object_at(wrist, elbow, "cup", 104)
        frames.append(([det], [make_person(pts, box=box)]))
    return frames, 10.0, "carrying(cup)"


def unknown():
    # arm moving but hand empty and down, nothing to conclude
    frames = []
    for i in range(12):
        dx = 10.0 if i % 2 == 0 else -10.0
        pts = dict(BASE)
        pts[pose.RIGHT_WRIST] = (955.0 + dx, 450.0 - i * 10)   # moving but stays below the shoulder
        frames.append(([], [make_person(pts)]))
    return frames, 10.0, "unknown"


ALL = [stationary, waving, talking_on_phone, using_phone, drinking, reading, carrying, unknown]
