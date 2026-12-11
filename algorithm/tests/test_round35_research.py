"""验证来源加权、目标隔离和序列历史可见性。"""
import numpy as np
import pandas as pd
import torch

from experiments.round35_sequence import Reverse, context
from experiments.round35_transfer import FEATURES, fit, weights


def test_population_weights_are_equal_by_source_and_subject() -> None:
    """记录更多的参与人不应比同来源其他人权重更大。"""
    frame = pd.DataFrame({"study": ["a"] * 3 + ["b"] * 4,
                          "id": ["a-one", "a-one", "a-two", "b-one", "b-one", "b-one", "b-one"]})
    w = weights(frame)
    np.testing.assert_allclose([w[:2].sum(), w[2], w[3:].sum()], [.25, .25, .50])


def test_weighted_external_model_does_not_read_calibration_outcomes() -> None:
    """仅用协变量匹配时，修改校准标签不会影响模型。"""
    rng = np.random.default_rng(42)
    rows = pd.DataFrame(rng.uniform(.08, .85, (20, len(FEATURES))), columns=FEATURES)
    rows["id"] = ["s1", "s2", "s3", "s4", "t1"] * 4
    rows["y"], rows["ema"] = rng.uniform(.1, .8, (2, 20))
    source = rows[rows.id != "t1"].assign(study="source")
    target = rows[rows.id == "t1"].assign(study="target")
    a = fit(source, target, "weighted_source", .02)
    b = fit(source, target.assign(y=.00), "weighted_source", .02)
    np.testing.assert_array_equal(a[2], b[2])


def test_context_history_refuses_future_context_and_reverse_flips_only_gradient() -> None:
    """新增条目只读历史，对抗梯度不改变模型前向表示。"""
    f = pd.DataFrame({"id": ["s"] * 4, "day": [1, 2, 3, 4], "positive_score": [.1, .4, .37, .6],
                      "tense_score": [.5, .6, .2, .4]})
    origins = pd.DataFrame({"id": ["s"], "day": [2]})
    a = context(f, origins)
    f.loc[f.day > 2, ["positive_score", "tense_score"]] = .999
    np.testing.assert_array_equal(context(f, origins), a)
    x = torch.tensor([2., 3.], requires_grad=True)
    y = Reverse.apply(x)
    torch.testing.assert_close(y, x)
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.full((2,), -1.))
