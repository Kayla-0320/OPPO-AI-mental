"""检索时间边界和真实日历缺失的回归测试。"""
import numpy as np
import pandas as pd

from experiments.round40_episodes import add_personal, distance, episodes, top_readout


def test_calendar_keep_gap_and_prior_features_when_future_changes() -> None:
    """缺日不压缩，未来的完整记录不改变起点输入。"""
    raw = pd.DataFrame({"id": ["a"] * 4, "day": [0, 1, 3, 4], "value": [.3, .4, .5, .6],
                        "positive_score": [.7] * 4, "tense_score": [.2] * 4})
    changed = raw.copy()
    changed.loc[changed.day == 4, ["value", "positive_score"]] = .1
    before, after = (episodes(data).query("day <= 3") for data in (raw, changed))
    pd.testing.assert_frame_equal(before, after)
    assert np.isnan(before.iloc[-1].lag1_value)
    assert np.isfinite(before.iloc[-1].lag2_value)


def test_unobserved_target_never_enters_personal_retrieval() -> None:
    """修改尚未到达的目标时，当前及更早的个人预测保持一致。"""
    raw = pd.DataFrame({"id": ["a"] * 4, "day": [0, 1, 2, 3], "value": [.3, .4, .5, .6],
                        "positive_score": [.7] * 4, "tense_score": [.2] * 4})
    query = episodes(raw).assign(target_day=[2, 3, 4, 5], relative=[.2, .4, .6, .8])
    changed = query.copy()
    changed.loc[changed.target_day >= 3, "relative"] = -3.
    values = []
    for data in (query, changed):
        fit = {("context", k): np.zeros(len(raw)) for k in (12, 36)}
        add_personal(fit, data)
        values.append(fit["personal", 12])
    np.testing.assert_array_equal(values[0][:3], values[1][:3])
    assert values[0][0] == values[0][1] == 0 < values[0][2]
    assert values[0][-1] != values[1][-1]


def test_distance_observations_and_ineligible_neighbors() -> None:
    """同量尺完整匹配距离为零，空检索结果不给置信度。"""
    raw = pd.DataFrame({"id": ["a"] * 7, "day": np.arange(7), "value": np.arange(7) * .08,
                        "positive_score": [.7] * 7, "tense_score": [.2] * 7})
    rows = episodes(raw)
    same = distance(rows.tail(1), rows.tail(1), "context")
    np.testing.assert_allclose(same, np.zeros_like(same), atol=1e-10, rtol=0)
    values, confidence = top_readout(np.array([[np.inf, np.inf], [0., np.inf]]),
                                     np.array([.5, .2]), np.ones(2), 12)
    np.testing.assert_array_equal(values, [0., .5])
    np.testing.assert_array_equal(confidence, [0., 1.])
