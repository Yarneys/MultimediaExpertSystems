import math
from dataclasses import dataclass, field

import pose

'''
tracking + fact extraction, the bridge between the vision side and the reasoning side.

ObjectTracker keeps a track id alive across frames and counts how long weve seen it so we know when
an object is "confirmed" (stage 1, same object 3 frames in a row). FactExtractor takes the people
and the confirmed objects and turns them into the base facts the rules need, the fiddly geometry
(hand regions, wrist near head, arm/hip motion over time) all happens here.
'''

CONFIRM_FRAMES = 3        # same object this many frames in a row counts as confirmed
MOVE_FRAMES = 10          # arm movement is measured over 10 frames (from the rules)
ARM_MOVE_RATIO = 0.15     # wrist/elbow moving >15% of body height means the arm is moving
HIP_MOVE_RATIO = 0.20
IOU_THRESHOLD = 0.30      # kept for the iou() helper and its unit test
HAND_MARGIN = 0.4         # wrist must be within this fraction of a forearm of the object box to be held
HOLDABLE = {"cell phone", "cup", "bottle", "book"}   # only graspable objects can be held/carried


def _avg(points):
    n = len(points)
    return (sum(p[0] for p in points) / n, sum(p[1] for p in points) / n)


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    areaA = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    areaB = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0


class ObjectTracker:
    def __init__(self):
        self.tracks = {}      # id -> {label, count, last_frame, history}
        self.current = []     # detections from the latest update

    def update(self, detections, frame_idx):
        self.current = detections
        for d in detections:
            if d.id < 0:
                continue
            t = self.tracks.get(d.id)
            if t is None or t["last_frame"] != frame_idx - 1:
                # new track, or we lost it for a frame so the streak restarts
                t = {"label": d.label, "count": 1, "last_frame": frame_idx, "history": []}
            else:
                t["count"] += 1
                t["last_frame"] = frame_idx
            t["label"] = d.label
            t["history"].append(d.center())
            if len(t["history"]) > 30:
                t["history"].pop(0)
            self.tracks[d.id] = t

    def get_history(self, track_id):
        t = self.tracks.get(track_id)
        return t["history"] if t else []

    def motion(self, track_id, window=5):
        hist = self.get_history(track_id)
        if len(hist) < 2:
            return 0.0
        return math.dist(hist[max(0, len(hist) - window)], hist[-1])

    def confirmed_detections(self):
        out = []
        for d in self.current:
            if d.id < 0:
                continue
            t = self.tracks.get(d.id)
            if t and t["count"] >= CONFIRM_FRAMES:
                out.append(d)
        return out


@dataclass
class Fact:
    name: str
    subject: int = -1
    attributes: dict = field(default_factory=dict)
    confidence: float = 1.0
    frame: int = 0

    def args(self):
        return self.attributes.get("args", [])


class FactExtractor:
    def __init__(self, fps=30.0):
        self.fps = fps
        self.history = {}     # person id -> list of per frame snapshots

    def extract(self, people, tracker, frame_idx, t):
        confirmed = tracker.confirmed_detections()

        global_facts = []
        for label in sorted(set(d.label for d in confirmed) & HOLDABLE):
            global_facts.append(Fact("object_confirmed", attributes={"args": [label]}, frame=frame_idx))

        per_person = {}
        for person in people:
            per_person[person.id] = self._person_facts(person, confirmed, frame_idx, t)
        return per_person, global_facts

    def _person_facts(self, person, confirmed, frame_idx, t):
        facts = [Fact("human_present", subject=person.id, frame=frame_idx)]

        kp = {}
        for idx in range(len(person.keypoints)):
            p = person.get_keypoint(idx)
            if p is not None:
                kp[idx] = p

        bodyH = person.box_height()
        if bodyH <= 0:
            bodyH = 1.0

        snap = {"frame": frame_idx, "t": t, "kp": kp, "hips": self._hips(kp, person)}
        hist = self.history.setdefault(person.id, [])
        hist.append(snap)
        maxlen = int(max(MOVE_FRAMES, 5 * self.fps)) + 2
        if len(hist) > maxlen:
            hist.pop(0)

        # R1 input, a wrist or elbow moving a lot over the last ~10 frames
        if self._arm_displacement_high(hist, bodyH):
            facts.append(Fact("arm_displacement_high", subject=person.id, frame=frame_idx))

        # hips moving now, or stationary for the last 5 seconds
        if self._hips_moving(hist, bodyH):
            facts.append(Fact("hips_moving", subject=person.id, frame=frame_idx))
        elif self._hips_stationary_5s(hist, bodyH):
            facts.append(Fact("hips_stationary_5s", subject=person.id, frame=frame_idx))

        # object is in hand if a wrist is inside its box or near its centre (IoU was too strict here)
        scale = self._scale(kp)
        wrists = [kp[i] for i in (pose.LEFT_WRIST, pose.RIGHT_WRIST) if i in kp]
        overlapped = set()
        for d in confirmed:
            if d.label not in HOLDABLE:
                continue
            if any(self._in_hand(w, d.box, scale) for w in wrists):
                overlapped.add(d.label)
        for label in sorted(overlapped):
            facts.append(Fact("hand_overlaps_object", subject=person.id,
                              attributes={"args": [label]}, frame=frame_idx))
        if wrists and not overlapped:
            facts.append(Fact("hand_region_empty", subject=person.id, frame=frame_idx))

        # where the wrists are, for the activity rules
        if self._wrist_above_shoulder(kp):
            facts.append(Fact("wrist_above_shoulder", subject=person.id, frame=frame_idx))
        if self._wrist_near_head(kp):
            facts.append(Fact("wrist_near_head", subject=person.id, frame=frame_idx))
        if self._wrist_in_front_of_chest(kp):
            facts.append(Fact("wrist_in_front_of_chest", subject=person.id, frame=frame_idx))
        if self._wrist_toward_face(hist):
            facts.append(Fact("wrist_toward_face", subject=person.id, frame=frame_idx))

        return facts

    # --- geometry helpers ---

    def _hips(self, kp, person):
        lh = kp.get(pose.LEFT_HIP)
        rh = kp.get(pose.RIGHT_HIP)
        if lh and rh:
            return ((lh[0] + rh[0]) / 2.0, (lh[1] + rh[1]) / 2.0)
        if lh:
            return lh
        if rh:
            return rh
        x1, y1, x2, y2 = person.box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def _scale(self, kp):
        # forearm length, used as a distance unit so thresholds hold at any camera distance
        for wrist_i, elbow_i in ((pose.LEFT_WRIST, pose.LEFT_ELBOW), (pose.RIGHT_WRIST, pose.RIGHT_ELBOW)):
            w = kp.get(wrist_i)
            e = kp.get(elbow_i)
            if w and e:
                return math.dist(w, e)
        return None

    def _head(self, kp):
        for idx in (pose.NOSE, pose.LEFT_EAR, pose.RIGHT_EAR):
            if idx in kp:
                return kp[idx]
        return None

    def _in_hand(self, wrist, box, scale):
        # wrist must sit inside the object box (plus a small margin), not merely near a distant object
        x1, y1, x2, y2 = box
        m = 0.0 if scale is None else HAND_MARGIN * scale
        return x1 - m <= wrist[0] <= x2 + m and y1 - m <= wrist[1] <= y2 + m

    def _hand_regions(self, kp):
        boxes = []
        for wrist_i, elbow_i in ((pose.LEFT_WRIST, pose.LEFT_ELBOW), (pose.RIGHT_WRIST, pose.RIGHT_ELBOW)):
            w = kp.get(wrist_i)
            e = kp.get(elbow_i)
            if w and e:
                r = 0.6 * math.dist(w, e)
                boxes.append((w[0] - r, w[1] - r, w[0] + r, w[1] + r))
        return boxes

    def _arm_displacement_high(self, hist, bodyH):
        # max distance the wrist/elbow travelled anywhere in the last 10 frames (catches a swing back)
        if len(hist) < 2:
            return False
        now = hist[-1]["kp"]
        window = hist[max(0, len(hist) - 1 - MOVE_FRAMES):]
        threshold = ARM_MOVE_RATIO * bodyH
        for idx in (pose.LEFT_WRIST, pose.RIGHT_WRIST, pose.LEFT_ELBOW, pose.RIGHT_ELBOW):
            if idx not in now:
                continue
            for snap in window:
                past = snap["kp"]
                if idx in past and math.dist(now[idx], past[idx]) > threshold:
                    return True
        return False

    def _hips_moving(self, hist, bodyH):
        # net drift of the smoothed position, so detection jitter does not read as movement
        pts = [s["hips"] for s in hist if s["hips"]]
        if len(pts) < 6:
            return False
        k = min(5, len(pts) // 2)
        recent = _avg(pts[-k:])
        earlier = _avg(pts[-2 * k:-k])
        return math.dist(recent, earlier) > HIP_MOVE_RATIO * bodyH

    def _hips_stationary_5s(self, hist, bodyH):
        window = int(5 * self.fps)
        if len(hist) < max(window, 2):
            return False
        pts = [s["hips"] for s in hist[-window:] if s["hips"]]
        if len(pts) < 2:
            return False
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        # stationary if the typical spread around the centre is small (one jittery frame won't break it)
        devs = sorted(math.dist((cx, cy), p) for p in pts)
        p90 = devs[int(0.9 * (len(devs) - 1))]
        return p90 <= HIP_MOVE_RATIO * bodyH

    def _wrist_above_shoulder(self, kp):
        for wrist_i, sh_i in ((pose.LEFT_WRIST, pose.LEFT_SHOULDER), (pose.RIGHT_WRIST, pose.RIGHT_SHOULDER)):
            w = kp.get(wrist_i)
            s = kp.get(sh_i)
            if w and s and w[1] < s[1]:       # image y grows downward, so smaller y is higher up
                return True
        return False

    def _wrist_near_head(self, kp):
        head = self._head(kp)
        scale = self._scale(kp)
        if not head or not scale:
            return False
        for wrist_i in (pose.LEFT_WRIST, pose.RIGHT_WRIST):
            w = kp.get(wrist_i)
            if w and math.dist(w, head) <= scale:
                return True
        return False

    def _wrist_in_front_of_chest(self, kp):
        ls = kp.get(pose.LEFT_SHOULDER)
        rs = kp.get(pose.RIGHT_SHOULDER)
        if not (ls and rs):
            return False
        xmin = min(ls[0], rs[0])
        xmax = max(ls[0], rs[0])
        shoulderY = (ls[1] + rs[1]) / 2.0
        lh = kp.get(pose.LEFT_HIP)
        rh = kp.get(pose.RIGHT_HIP)
        hipY = (lh[1] + rh[1]) / 2.0 if (lh and rh) else None
        for wrist_i in (pose.LEFT_WRIST, pose.RIGHT_WRIST):
            w = kp.get(wrist_i)
            if not w:
                continue
            if xmin <= w[0] <= xmax and w[1] >= shoulderY and (hipY is None or w[1] <= hipY):
                return True
        return False

    def _wrist_toward_face(self, hist):
        if len(hist) < 3:
            return False
        now = hist[-1]["kp"]
        past = hist[-5]["kp"] if len(hist) >= 5 else hist[0]["kp"]
        head_now = self._head(now)
        head_past = self._head(past)
        if not head_now or not head_past:
            return False
        for wrist_i in (pose.LEFT_WRIST, pose.RIGHT_WRIST):
            if wrist_i in now and wrist_i in past:
                d_now = math.dist(now[wrist_i], head_now)
                d_past = math.dist(past[wrist_i], head_past)
                if d_past - d_now > 0.1 * d_past:      # wrist got noticeably closer to the face
                    return True
        return False
