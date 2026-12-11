"""覆盖预测起点隔离和分位数读出。"""
import numpy as np
import pandas as pd

from experiments.round39_pool import predict, quantile
from experiments.round39_replicates import consistency, snapshots


def test_inconsistent_replicates_return_zero() -> None:
    """相反方向不给位移加权，同向估计采用保守幅度。"""
    assert consistency(.2, -.1, .15) == 0.
    assert consistency(-.2, -.2, .15) == -.2
    assert 0 < consistency(.2, .1, .15) < .1


def test_future_prompts_do_not_change_current_snapshot() -> None:
    """扰动晚于起点的所有日内复测，已出的历史摘要保持一致。"""
    original = pd.DataFrame([
        {"id": "a", "day": day, "time": day + hour, "down": .2 if day < 6 else .55}
        for day in range(12) for hour in (.1, .6)
    ])
    revised = original.copy()
    revised.loc[revised.day > 8, "down"] = .9
    left = snapshots(original).query("day <= 8")
    right = snapshots(revised).query("day <= 8")
    pd.testing.assert_frame_equal(left, right)
    assert left.replicate_delta.iloc[-1] > 0


def test_single_expert_median_and_boundary_quantiles() -> None:
    """混合分位数保留中心、顺序与裁剪边界处的质量。"""
    point = np.array([[.02], [.5], [.98]])
    scale = np.full_like(point, .2)
    weights = np.array([1.])
    low, center, high = (quantile(point, scale, weights, q) for q in (.1, .5, .9))
    np.testing.assert_allclose(center, point[:, 0], atol=3e-7, rtol=0)
    assert (low <= center).all() and (center <= high).all()
    assert low[0] == 0. and high[-1] == 1.


def test_density_predict_does_not_use_targets() -> None:
    """已定权重的分位数预测只依赖起点特征与专家输入。"""
    point = np.array([[.4], [.7]])
    model = ("adaptive_density", np.array([[.1], [.2]]), np.zeros((2, 1)), np.array([1.]))
    frame = pd.DataFrame({"history_variation": [.09, .21], "y": [.2, .3]})
    np.testing.assert_array_equal(predict(model, frame, point), predict(model, frame.assign(y=.95), point))
