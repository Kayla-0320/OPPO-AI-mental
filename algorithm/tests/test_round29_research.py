"""检查跨来源模型、在线权重和变化点的因果边界。"""
import numpy as np
import pandas as pd
import torch

from experiments.round29_forecast import Forecaster, features
from experiments.round29_online import PRIORS, predict
from experiments.round29_regime import sequential


def test_scale_is_estimated_only_from_asof_observations() -> None:
    raw = pd.DataFrame({"id": ["a"] * 4, "day": [1, 2, 4, 7], "value": [.4, .43, .55, .95]})
    origin = pd.DataFrame({"id": ["a"], "day": [4]})
    changed = raw.copy()
    changed.loc[3, "value"] = 0.1
    for a, b in zip(features(raw, origin), features(changed, origin), strict=True):
        np.testing.assert_array_equal(a, b)
    history, _, _ = features(raw, origin)
    assert history[0, -2, 1] == 0 and history[0, -1, 1] == 1


def test_causal_convolution_does_not_reconstruct_from_later_positions() -> None:
    torch.manual_seed(42)
    network = Forecaster().eval()
    history = torch.rand(1, 28, 2)
    profile = torch.zeros(1, 10)
    with torch.inference_mode():
        a = network(history, profile)[1]
        history[:, 17:] = 0
        b = network(history, profile)[1]
    torch.testing.assert_close(a[:, :17], b[:, :17])


def test_online_update_only_uses_targets_already_settled() -> None:
    days = np.array([2, 3, 4, 8])
    targets = days + 3
    bank = np.tile([.35, .44, .55, .60, .62], (len(days), 1))
    a = predict(days, targets, np.array([.2, .2, .2, .9]), bank, PRIORS[-1], 15, .22)
    b = predict(days, targets, np.array([.8, .8, .8, .1]), bank, PRIORS[-1], 15, .22)
    np.testing.assert_array_equal(a[:3], b[:3])
    assert abs(a[-1] - b[-1]) > .01


def test_regime_forecast_is_invariant_to_future_values_and_calendar() -> None:
    days = np.array([1, 2, 3, 5, 6, 8])
    y = np.array([.18, .22, .2, .6, .68, .65])
    earlier = sequential(days, y, np.array([3]))
    later = sequential(days, y, np.array([3, 8]))
    np.testing.assert_allclose(earlier[0], later[0])
    assert (later[1] > later[0]).any()
