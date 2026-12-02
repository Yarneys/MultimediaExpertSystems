"""
render a short annotated clip that shows the activity labels firing. this feeds the scripted
scenarios through the real fact extractor, inference engine and renderer, so the boxes and the
label are produced by the actual system, only the vision input is synthetic (a still image on its
own can only ever say "unknown", there is no motion in it). useful as a preview of what the live
demo shows. run:  python make_demo.py out.mp4
"""
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests"))
import pose
import scenarios
from tracking import ObjectTracker, FactExtractor
from knowledge import KnowledgeBase, WorkingMemory
from engine import InferenceEngine
from output import ResultRenderer
from pipeline import activities_of

W, H = 1400, 760
SKELETON = [
    (pose.LEFT_SHOULDER, pose.RIGHT_SHOULDER), (pose.LEFT_SHOULDER, pose.LEFT_ELBOW),
    (pose.LEFT_ELBOW, pose.LEFT_WRIST), (pose.RIGHT_SHOULDER, pose.RIGHT_ELBOW),
    (pose.RIGHT_ELBOW, pose.RIGHT_WRIST), (pose.LEFT_HIP, pose.RIGHT_HIP),
    (pose.LEFT_SHOULDER, pose.LEFT_HIP), (pose.RIGHT_SHOULDER, pose.RIGHT_HIP),
    (pose.NOSE, pose.LEFT_SHOULDER), (pose.NOSE, pose.RIGHT_SHOULDER),
]


def draw_skeleton(frame, person):
    for a, b in SKELETON:
        pa = person.get_keypoint(a)
        pb = person.get_keypoint(b)
        if pa and pb:
            cv2.line(frame, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (200, 200, 200), 2)
    for i in range(len(person.keypoints)):
        p = person.get_keypoint(i)
        if p:
            cv2.circle(frame, (int(p[0]), int(p[1])), 4, (0, 220, 255), -1)


def main(out_path):
    kb = KnowledgeBase(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules.json"))
    kb.load()
    engine = InferenceEngine(kb)
    renderer = ResultRenderer()
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (W, H))

    for builder in scenarios.ALL:
        frames, fps, expected = builder()
        tracker = ObjectTracker()
        extractor = FactExtractor(fps=fps)
        for frame_idx, (dets, people) in enumerate(frames):
            tracker.update(dets, frame_idx)
            per_person, global_facts = extractor.extract(people, tracker, frame_idx, frame_idx / fps)

            results = {}
            for person in people:
                wm = WorkingMemory()
                for f in global_facts:
                    wm.assert_fact(f.name, f.args())
                for f in per_person.get(person.id, []):
                    wm.assert_fact(f.name, f.args())
                engine.run(wm)
                results[person.id] = {"activities": activities_of(wm)}

            canvas = _black()
            for person in people:
                draw_skeleton(canvas, person)
            renderer.draw(canvas, dets, people, results)
            cv2.putText(canvas, "scenario: " + builder.__name__, (20, H - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            writer.write(canvas)

    writer.release()
    print("wrote", out_path)


def _black():
    import numpy as np
    return np.zeros((H, W, 3), dtype="uint8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "demo.mp4")
