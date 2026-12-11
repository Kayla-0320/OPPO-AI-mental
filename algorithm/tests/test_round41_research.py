"""验证共享组合的预测界限、分组权重和时点隔离。"""
import numpy as np
import pandas as pd

from experiments.round41_gate import PRIOR, feedback, forward, group_weight
from experiments.round41_rank import fit, interval, predict


def test_same_day_realized_feedback_and_future_label_invariance() -> None:
    """当天兑现的结果可用，晚于起点的结果扰动不会传回历史。"""
    frame = pd.DataFrame({"id": ["x"] * 3, "day": [1, 2, 3], "target_day": [2, 3, 4], "y": [.9, .1, .6]})
    points = np.broadcast_to(np.linspace(0., 1., len(PRIOR)), (3, len(PRIOR)))
    other = frame.assign(y=[.9, .7, .1])
    normal, modified = (feedback(f, points) for f in (frame, other))
    np.testing.assert_array_equal(normal[:2], modified[:2])
    np.testing.assert_array_equal(normal[0], np.zeros(len(PRIOR)))
    assert np.any(normal[1] != 0.) and np.any(normal[2] != modified[2])


def test_loss_weights_each_span_and_person_equally() -> None:
    """重复窗口不会让同一人或同一跨度拥有过多权重。"""
    frame = pd.DataFrame({"h": [1, 1, 1, 1, 3, 3, 3], "id": ["a", "a", "a", "b", "a", "a", "a"]})
    w = group_weight(frame)
    np.testing.assert_allclose(w, [1 / 12, 1 / 12, 1 / 12, .25, 1 / 6, 1 / 6, 1 / 6])


def test_forward_is_convex_without_residual() -> None:
    """专家权重非负且和为一，读出限于各窗口专家范围。"""
    n = len(PRIOR)
    params = np.linspace(-.9, 1.2, 2 * n)
    expert = np.vstack([np.linspace(.3, .7, n), np.linspace(.1, .9, n)])
    point, shift, weights = forward(params, np.array([[1., 0.], [1., 1.]]), expert,
                                    np.zeros_like(expert), "state")
    np.testing.assert_allclose(weights.sum(axis=1), 1.)
    assert (weights > 0.).all() and (shift == 0.).all()
    assert ((point >= expert.min(axis=1)) & (point <= expert.max(axis=1))).all()


def test_ordinal_decoder_is_bounded_and_monotone() -> None:
    """拟合得到正斜率，条件中位数回到预定区间。"""
    frame = pd.DataFrame({"id": ["x", "x", "y", "y"], "h": [1, 3, 1, 3], "y": [.1, .6, .8, .8]})
    x = np.array([[.2, 0.], [.5, 0.], [.2, 1.], [.5, 1.]])
    expert = np.broadcast_to(np.linspace(.25, .65, len(PRIOR)), (len(frame), len(PRIOR)))
    lag = np.zeros_like(expert)
    model = fit(frame, x, expert, lag, ("span", .03, 0.))
    low, high, _ = interval(expert, 0.)
    out = predict(model, x, expert, lag)
    assert model[-1][-1] > 0 and ((low <= out) & (out <= high)).all()
