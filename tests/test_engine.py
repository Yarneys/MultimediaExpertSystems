"""forward chaining tests, one per rule R1-R11 plus the negatives."""
import os

from knowledge import KnowledgeBase, WorkingMemory
from engine import InferenceEngine

RULES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rules.json")


def conclude(facts):
    kb = KnowledgeBase(RULES)
    kb.load()
    wm = WorkingMemory()
    for f in facts:
        if isinstance(f, tuple):
            wm.assert_fact(f[0], list(f[1:]))
        else:
            wm.assert_fact(f)
    fired = InferenceEngine(kb).run(wm)
    activities = sorted(
        k[0][len("activity") + 1:] + (("(" + ",".join(k[1:]) + ")") if len(k) > 1 else "")
        for k in wm.facts if k[0].startswith("activity")
    )
    return activities, [r[0] for r in fired]


def test_no_person():
    assert conclude([])[0] == []


def test_person_only_is_unknown():
    assert conclude(["human_present"])[0] == ["unknown"]


def test_stationary():
    acts, fired = conclude(["human_present", "hips_stationary_5s"])
    assert acts == ["stationary"] and "R2" in fired


def test_stationary_blocked_when_arm_moving():
    acts, _ = conclude(["human_present", "arm_displacement_high", "hips_stationary_5s", "hand_region_empty"])
    assert "stationary" not in acts


def test_waving():
    acts, _ = conclude(["human_present", "arm_displacement_high", "hand_region_empty", "wrist_above_shoulder"])
    assert acts == ["waving"]


def test_talking_on_phone():
    acts, _ = conclude(["human_present", "arm_displacement_high",
                        ("object_confirmed", "cell phone"), ("hand_overlaps_object", "cell phone"),
                        "wrist_near_head"])
    assert acts == ["talking_on_phone"]


def test_using_phone():
    acts, _ = conclude(["human_present", "arm_displacement_high",
                        ("object_confirmed", "cell phone"), ("hand_overlaps_object", "cell phone"),
                        "wrist_in_front_of_chest"])
    assert acts == ["using_phone"]


def test_drinking():
    acts, _ = conclude(["human_present", "arm_displacement_high",
                        ("object_confirmed", "cup"), ("hand_overlaps_object", "cup"),
                        "wrist_toward_face"])
    assert acts == ["drinking"]


def test_reading():
    acts, _ = conclude(["human_present", "arm_displacement_high",
                        ("object_confirmed", "book"), ("hand_overlaps_object", "book")])
    assert acts == ["reading"]


def test_carrying_binds_the_object():
    acts, _ = conclude(["human_present", "arm_displacement_high",
                        ("object_confirmed", "cup"), ("hand_overlaps_object", "cup"), "hips_moving"])
    assert acts == ["carrying(cup)"]


def test_holding_needs_a_confirmed_object():
    # overlap without confirmation should not produce holding (R4 needs both)
    acts, _ = conclude(["human_present", "arm_displacement_high", ("hand_overlaps_object", "cup")])
    assert acts == ["unknown"]
