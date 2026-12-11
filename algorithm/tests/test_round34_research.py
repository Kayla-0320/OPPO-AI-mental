"""核验双时钟可见性、多尺度预测的辅助标签边界和模拟条件。"""
import numpy as np
import pandas as pd

from experiments.round34_clock import candidates, simulate
from experiments.round34_hierarchy import design, predict


def test_clock_prediction_filters_on_frozen_time_first() -> None:
    """原时钟标为前一天的未来提交仍会被冻结时钟排除。"""
    time = np.array([.2, 1.2, 2.2, 3.01, 3.8])
    phase = np.array([.25, 1.25, 2.25, 2.99, 3.85])
    value = np.array([.1, .46, .61, .99, .99])
    p = candidates(time, phase, value, 2, 1)
    np.testing.assert_array_equal(p, candidates(time[:3], phase[:3], value[:3], 2, 1))


def test_auxiliary_target_does_not_enter_score_inputs() -> None:
    """多尺度预测仅使用已知特征和天数，起点之后的标签对回放透明。"""
    history = np.array([[.05, .12], [.09, -.1]])
    origins = pd.DataFrame({"source_row": [0, 1], "h": [1, 7], "reference": [.4, .5],
                            "ema": [.39, .51], "y": [.1, .2], "early": [.2, .1], "late": [.9, .8]})
    x = design(history, origins.h.to_numpy(), np.zeros(2))
    state = [0, 1], np.zeros(2), np.ones(2), np.arange(x.shape[1]) / 65
    ref = predict(state, origins, history, .75)
    origins.loc[:, ["y", "early", "late"]] = .99
    np.testing.assert_array_equal(predict(state, origins, history, .75), ref)


def test_clock_positive_and_negative_simulation_have_identical_visibility() -> None:
    """保留相同缺测、原始时钟和冻结日标签，只更换季节信号。"""
    positive, negative = simulate(True), simulate(False)
    columns = ["id", "time", "phase", "day"]
    pd.testing.assert_frame_equal(positive[columns], negative[columns])
    assert np.max(np.abs(positive.value - negative.value)) > .15
