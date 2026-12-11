"""核验多条目状态、训练剧加权以及组合的时间边界。"""
import numpy as np
import pandas as pd
import torch

from experiments.round32_aggregation import adapt, optimal_fixed
from experiments.round32_factors import ITEMS, causal_state, simulate
from experiments.round32_group import group_step


def test_factor_state_never_reads_after_end_of_origin() -> None:
    """改写后一天的所有条目，先前预测因子保持不变。"""
    raw = simulate(True)
    raw = raw[raw.id == "sim-000"].copy()
    days = pd.DataFrame({"id": ["sim-000"] * 2, "day": [12, 17]})
    previous = causal_state(raw, days)
    raw.loc[raw.day > 17, list(ITEMS)] = .998
    np.testing.assert_array_equal(causal_state(raw, days), previous)


def test_training_group_updates_visible_loss_only() -> None:
    """高损失剧的梯度权重增加，未在批内出现的剧维持原状态。"""
    loss = torch.tensor([.1, 3.1], requires_grad=True)
    estimate = torch.full((3,), 1.6)
    value, updated = group_step(loss, torch.tensor([0, 1]), estimate, estimate.mean())
    value.backward()
    assert updated[0] < updated[2] < updated[1]
    assert loss.grad[0] < loss.grad[1]
    torch.testing.assert_close(loss.grad.sum(), torch.tensor(1.))


def test_delayed_ensemble_ignores_pending_targets() -> None:
    """已经提交的标签可以调整权重，待兑现的标签保持不可见。"""
    frame = pd.DataFrame({"id": ["x"] * 8, "day": np.arange(8),
                          "target_day": np.arange(8) + 3, "y": [1.] * 8})
    x = np.tile([.2, .8], (8, 1))
    base = adapt(x, frame, np.array([.5, .5]), 30., 10.)
    assert np.all(base[:5] == .5) and base[5] > .5
    frame.loc[frame.target_day > 5, "y"] = .0
    np.testing.assert_array_equal(base[:6], adapt(x, frame, np.array([.5, .5]), 30., 10.)[:6])


def test_linear_program_finds_exact_convex_solution() -> None:
    """事后 LP 仅优化一个固定凸组合。"""
    x = np.array([[0., 1.], [1., 0.]])
    assert optimal_fixed(x, np.array([.3, .7])) < 1e-9
    assert abs(optimal_fixed(x, np.array([0., 0.])) - 50.) < 1e-9
