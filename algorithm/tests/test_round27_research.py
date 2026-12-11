"""检查原评估的时间边界、会话边界和分组预测。"""
import numpy as np
import pandas as pd

from experiments.round27_chronos import daily_context
from experiments.round27_days import local_offset, profile
from experiments.round27_memory import add_candidates
from experiments.round27_text import histories


def test_local_forecast_waits_for_each_target_day() -> None:
    day = np.array([3, 4, 6, 10])
    end = day + 3
    ref = np.zeros(4)
    state = np.zeros((4, 2))
    one = local_offset(ref, day, end, np.array([0.2, 0.9, 0.9, 0.9]), state)
    two = local_offset(ref, day, end, np.array([0.2, -0.9, 0.9, 0.9]), state)
    np.testing.assert_allclose(one[:3], two[:3])
    assert one[2] > 0
    assert one[3] != two[3]


def test_chronos_and_analog_features_exclude_future_dates() -> None:
    raw = pd.DataFrame({"id": ["A"] * 4, "day": [1, 2, 4, 7], "value": [.4, .6, .3, .9],
                        "ctx": [.1, .4, .3, .9]})
    changed = raw.copy()
    changed.loc[3, ["value", "ctx"]] = [.1, .2]
    origins = pd.DataFrame({"id": ["A"], "day": [4]})
    before, after = daily_context(raw, origins), daily_context(changed, origins)
    np.testing.assert_equal(before[0][0], after[0][0])
    np.testing.assert_equal(before[1][0]["past_covariates"]["interest"],
                            after[1][0]["past_covariates"]["interest"])
    assert np.isnan(before[0][0][-2])
    pd.testing.assert_frame_equal(profile(raw).iloc[:3], profile(changed).iloc[:3])


def test_memory_context_cannot_cross_session_boundary() -> None:
    docs = ["article about astronomy", "a telescope purchase", "a microscope article"]
    index, features, context = add_candidates("which telescope", docs, np.array([1, 1, 2]),
                                              ["user", "assistant", "user"], np.array([1, 2]))
    assert len(set(index)) == len(features)
    assert "astronomy" in context[0]
    assert "microscope" not in context[0]
    assert "telescope" not in context[1]


def test_text_history_requires_prior_end_in_same_dialogue() -> None:
    rows = [
        {"conversation": "a", "speaker": "p", "start": 0, "end": 2, "text": "可见"},
        {"conversation": "a", "speaker": "q", "start": 1, "end": 5, "text": "重叠"},
        {"conversation": "b", "speaker": "p", "start": 1, "end": 2, "text": "其他会话"},
        {"conversation": "a", "speaker": "p", "start": 3, "end": 4, "text": "当前"},
    ]
    example = histories(rows)[-1]
    assert "可见" in example
    assert all(text not in example for text in ("重叠", "其他会话", "当前"))
