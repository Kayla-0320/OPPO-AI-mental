"""核验相邻提交与行为领先特征的时间边界。"""
import numpy as np
import pandas as pd

from experiments.round36_behavior import CHANNELS, orthogonal
from experiments.round36_prompt import FIELDS, forecast, moment, stable, state


def test_prompt_forecast_ignores_next_day_responses() -> None:
    """未来一次已排定的相邻提交不能进入个人转移或时段分布。"""
    times = (np.arange(13)[:, None] + np.array([.2, .4, .6, .8])).reshape(-1)
    rng = np.random.default_rng(42)
    f = pd.DataFrame(rng.uniform(.25, .78, (len(times), len(FIELDS))), columns=FIELDS)
    f["id"], f["time"] = "unit", times
    p = np.stack([np.eye(3) * .74, np.eye(3) * .53])
    start = 10.
    before = forecast(state(f)["unit"], start, 3, p, 6.)
    f.loc[f.time >= start, list(FIELDS)] = .99
    np.testing.assert_array_equal(before, forecast(state(f)["unit"], start, 3, p, 6.))


def test_prompt_moments_wait_for_the_second_response() -> None:
    """跨起点的观测对不会提前计入隔夜转移。"""
    f = pd.DataFrame({"id": ["unit"] * 4, "time": [.5, .7, 1.25, 2.8],
                      "down": [.3, .7, .4, .45], "content": [.5] * 4, "worried": [.2] * 4})
    rec = state(f)["unit"]
    assert moment(rec, 1, 0, 1.)[2] == 1
    assert moment(rec, 1, 1, 1.)[2] == 0
    assert moment(rec, 1, 1, 2.)[2] == 1
    assert np.linalg.norm(stable(np.eye(3) * 8.), ord=2) < 1.


def test_behavior_uses_same_day_mood_and_previous_history_only() -> None:
    """未来情绪变化与未来行为变化均不影响当前创新值。"""
    rng = np.random.default_rng(42)
    days = np.arange(20)
    scores = rng.uniform(.2, .8, len(days))
    behavior = np.tile(scores[:, None], (1, len(CHANNELS)))
    raw, surprise = orthogonal(days, scores, behavior)
    scores[11:] = .93
    behavior[11:] = .89
    changed_raw, changed_surprise = orthogonal(days, scores, behavior)
    np.testing.assert_array_equal(raw[:11], changed_raw[:11])
    np.testing.assert_array_equal(surprise[:11], changed_surprise[:11])
    assert abs(surprise[10, 0]) < abs(raw[10, 0])
