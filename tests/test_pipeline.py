"""end to end tests: each scripted scenario should settle on its expected activity."""
import pytest

import scenarios
from pipeline import run_scenario

PERSON_ID = scenarios.PERSON_ID


@pytest.mark.parametrize("builder", scenarios.ALL, ids=[b.__name__ for b in scenarios.ALL])
def test_scenario_concludes_expected_activity(builder):
    frames, fps, expected = builder()
    per_frame, _ = run_scenario(frames, fps)
    # look at the back half of the clip, once the temporal facts have warmed up
    tail = per_frame[len(per_frame) // 2:]
    assert any(expected in frame.get(PERSON_ID, []) for frame in tail), \
        "%s never concluded, saw %s" % (expected, [f.get(PERSON_ID) for f in tail])


def test_log_schema_and_rows():
    frames, fps, _ = scenarios.drinking()
    per_frame, logger = run_scenario(frames, fps)
    assert len(logger.rows) == len(frames)        # one row per person per frame, single person here
    row = logger.rows[-1]
    assert set(row.keys()) == set(logger.FIELDS)
    assert row["id"] == PERSON_ID
