"""
runs a scripted scenario through the real reasoning pipeline (tracker, fact extractor, inference
engine, event logger), the same path app.py uses minus the yolo front end. returns the activity
each person had on every frame plus the populated logger.
"""
import os

from tracking import ObjectTracker, FactExtractor
from knowledge import KnowledgeBase, WorkingMemory
from engine import InferenceEngine
from output import EventLogger

RULES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rules.json")
ACTIVITY_PREFIX = "activity"


def activities_of(wm):
    out = []
    for key in wm.facts:
        if not key[0].startswith(ACTIVITY_PREFIX):
            continue
        name = key[0][len(ACTIVITY_PREFIX) + 1:]
        if len(key) > 1:
            name += "(" + ", ".join(str(a) for a in key[1:]) + ")"
        out.append(name)
    return sorted(out)


def run_scenario(frames, fps, log_path=None):
    tracker = ObjectTracker()
    extractor = FactExtractor(fps=fps)
    kb = KnowledgeBase(RULES)
    kb.load()
    engine = InferenceEngine(kb)
    logger = EventLogger(log_path or "scenario.csv")

    per_frame = []
    for frame_idx, (detections, people) in enumerate(frames):
        tracker.update(detections, frame_idx)
        t = frame_idx / fps if fps else 0.0
        per_person, global_facts = extractor.extract(people, tracker, frame_idx, t)

        frame_result = {}
        for person in people:
            wm = WorkingMemory()
            for fact in global_facts:
                wm.assert_fact(fact.name, fact.args(), frame=frame_idx)
            for fact in per_person.get(person.id, []):
                wm.assert_fact(fact.name, fact.args(), frame=frame_idx)
            fired = engine.run(wm, frame=frame_idx)
            acts = activities_of(wm)
            frame_result[person.id] = acts
            pos = person.get_keypoint(0) or (0.0, 0.0)
            logger.log_event(frame_idx, t, person.id, pos, acts, [r[0] for r in fired])
        per_frame.append(frame_result)

    return per_frame, logger
