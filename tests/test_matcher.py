"""tests for the pattern matcher and knowledge base, independent of the vision side."""
import pytest

from knowledge import Rule, KnowledgeBase, WorkingMemory, match_conditions


def test_variable_binds_consistently():
    wm = WorkingMemory()
    wm.assert_fact("hand_overlaps_object", ["cup"])
    wm.assert_fact("object_confirmed", ["cup"])
    wm.assert_fact("object_confirmed", ["book"])
    conds = [
        {"fact": "hand_overlaps_object", "args": ["?x"]},
        {"fact": "object_confirmed", "args": ["?x"]},
    ]
    bindings = match_conditions(conds, wm)
    assert bindings == [{"?x": "cup"}]


def test_in_restriction():
    wm = WorkingMemory()
    wm.assert_fact("holding_object", ["book"])
    conds = [{"fact": "holding_object", "args": ["?x"], "in": ["cup", "bottle"]}]
    assert match_conditions(conds, wm) == []


def test_negation_absent_fact():
    wm = WorkingMemory()
    wm.assert_fact("human_present")
    conds = [{"fact": "human_present"}, {"not": {"fact": "arm_moving"}}]
    assert match_conditions(conds, wm) == [{}]
    wm.assert_fact("arm_moving")
    assert match_conditions(conds, wm) == []


def test_absent_prefix():
    wm = WorkingMemory()
    wm.assert_fact("human_present")
    assert match_conditions([{"absent_prefix": "activity"}], wm) == [{}]
    wm.assert_fact("activity_waving")
    assert match_conditions([{"absent_prefix": "activity"}], wm) == []


def test_working_memory_basics():
    wm = WorkingMemory()
    assert wm.assert_fact("holding_object", ["cup"]) is True
    assert wm.assert_fact("holding_object", ["cup"]) is False      # no duplicates
    assert wm.query("holding_object", ["cup"])
    wm.retract("holding_object", ["cup"])
    assert not wm.query("holding_object", ["cup"])
    wm.assert_fact("human_present")
    wm.clear_frame()
    assert wm.all_facts() == []


def test_validate_rejects_duplicate_ids():
    kb = KnowledgeBase()
    kb.rules = [
        Rule("R1", [], {"fact": "a"}),
        Rule("R1", [], {"fact": "b"}),
    ]
    with pytest.raises(ValueError):
        kb.validate()


def test_get_rules_sorted_by_priority():
    kb = KnowledgeBase()
    kb.rules = [Rule("B", [], {"fact": "b"}, priority=50), Rule("A", [], {"fact": "a"}, priority=10)]
    assert [r.id for r in kb.get_rules()] == ["A", "B"]
