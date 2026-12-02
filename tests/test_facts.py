"""tests for the geometry and tracking that turn vision output into facts."""
import pose
from detection import Detection
from tracking import ObjectTracker, FactExtractor, iou

import scenarios


def names(facts):
    return set(f.name for f in facts)


def test_iou():
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert abs(iou((0, 0, 10, 10), (0, 0, 10, 5)) - 0.5) < 1e-6


def test_object_confirmed_after_three_frames():
    tracker = ObjectTracker()
    det = Detection((0, 0, 10, 10), "cup", 0.9, 7)
    tracker.update([det], 0)
    assert tracker.confirmed_detections() == []
    tracker.update([det], 1)
    assert tracker.confirmed_detections() == []
    tracker.update([det], 2)
    assert len(tracker.confirmed_detections()) == 1


def test_confirmation_resets_on_a_gap():
    tracker = ObjectTracker()
    det = Detection((0, 0, 10, 10), "cup", 0.9, 7)
    tracker.update([det], 0)
    tracker.update([det], 1)
    tracker.update([det], 5)      # lost for a few frames, streak restarts
    assert tracker.confirmed_detections() == []


def test_human_present_always_emitted():
    extractor = FactExtractor(fps=10.0)
    person = scenarios.make_person(scenarios.BASE)
    per_person, _ = extractor.extract([person], ObjectTracker(), 0, 0.0)
    assert "human_present" in names(per_person[person.id])


def test_arm_displacement_detected():
    extractor = FactExtractor(fps=10.0)
    tracker = ObjectTracker()
    # wrist starts low then jumps up well past 15% of body height
    low = dict(scenarios.BASE)
    high = dict(scenarios.BASE)
    high[pose.RIGHT_WRIST] = (955.0, 180.0)
    for i in range(11):
        pts = low if i < 10 else high
        per_person, _ = extractor.extract([scenarios.make_person(pts)], tracker, i, i / 10.0)
    assert "arm_displacement_high" in names(per_person[scenarios.PERSON_ID])


def test_hand_overlap_needs_a_confirmed_object():
    extractor = FactExtractor(fps=10.0)
    tracker = ObjectTracker()
    pts = dict(scenarios.BASE)
    det = scenarios.object_at(pts[pose.RIGHT_WRIST], pts[pose.RIGHT_ELBOW], "cup", 50)
    # first two frames: object seen but not yet confirmed, so no overlap fact
    tracker.update([det], 0)
    per_person, _ = extractor.extract([scenarios.make_person(pts)], tracker, 0, 0.0)
    assert "hand_overlaps_object" not in names(per_person[scenarios.PERSON_ID])
    tracker.update([det], 1)
    tracker.update([det], 2)
    per_person, globals_ = extractor.extract([scenarios.make_person(pts)], tracker, 2, 0.2)
    assert "hand_overlaps_object" in names(per_person[scenarios.PERSON_ID])
    assert any(f.name == "object_confirmed" for f in globals_)


def test_wrist_above_shoulder():
    extractor = FactExtractor(fps=10.0)
    pts = dict(scenarios.BASE)
    pts[pose.RIGHT_WRIST] = (955.0, 180.0)        # above shoulder at y 260
    per_person, _ = extractor.extract([scenarios.make_person(pts)], ObjectTracker(), 0, 0.0)
    assert "wrist_above_shoulder" in names(per_person[scenarios.PERSON_ID])
