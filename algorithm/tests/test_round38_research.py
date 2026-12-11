"""核验多跨度误差的兑现边界、历史分层和参与者等权。"""
import numpy as np
import pandas as pd

from experiments.round38_calibration import delivered
from experiments.round38_diagnostics import contribution, hindsight_offset
from experiments.round38_feedback import calibration, origin_features


def example() -> pd.DataFrame:
    """构建多跨度但共享真实目标日期的测试数据。"""
    records = [{"day": i, "target_day": i + h, "h": h, "reference": .3, "base_mix": .3,
                "y": .85, "movement": .2, "distance": .6} for i in range(10) for h in (1, 3, 7)]
    return pd.DataFrame(records)


def test_completed_feedback_ignores_pending_outcomes() -> None:
    """即使其他跨度更短，尚未兑现的真值也不能进入当前更新。"""
    frame = example()
    fixed = frame.day.to_numpy() <= 7
    config = ("shared_horizons", 10., 4.)
    corrected = calibration(frame, config)
    before = delivered(frame)
    frame.loc[frame.target_day > 7, "y"] = .0
    np.testing.assert_array_equal(corrected[fixed], calibration(frame, config)[fixed])
    np.testing.assert_array_equal(before[fixed], delivered(frame)[fixed])
    assert np.all(corrected[frame.day == 7] > .3)


def test_history_profile_ignores_future_values() -> None:
    """已知窗口的历史深度与过去波动在未来改写后保持不变。"""
    a = pd.DataFrame({"id": ["x"] * 5, "day": [1, 4, 5, 6, 12], "value": [.1, .2, .4, .52, .89]})
    first = origin_features(a).iloc[:3]
    later = origin_features(a.assign(value=[.1, .2, .4, .34, .2])).iloc[:3]
    pd.testing.assert_frame_equal(first, later)
    assert first.iloc[-1].history == 3 and first.iloc[-1].history_spread > .075


def test_diagnostic_weights_people_equally() -> None:
    """不同人的窗口数不同，诊断仍保留冻结的参与者等权。"""
    f = pd.DataFrame({"id": ["a", "a", "b"], "y": [.2, .2, .8], "previous_best": [.1, .1, .4]})
    estimates = contribution(f, np.array([True, True, False]), 20.)
    np.testing.assert_allclose([estimates["weighted_window_share"], estimates["error_share"],
                                estimates["conditional_mae"]], [.5, .2, 10.])
    np.testing.assert_allclose(hindsight_offset(f), 0.)
