"""回归核验第 31 轮的角色边界、概率和预测起点时间。"""
import numpy as np
import pandas as pd
import torch

from experiments.round31_analogs import analog, simulate, snapshots, table, training_bank
from experiments.round31_cped import factor_logprobs, prefixes


def test_role_prefix_uses_past_in_order_and_resets_with_show() -> None:
    """剧集编号不同的对话无法串入同一上下文。"""
    frame = pd.DataFrame({
        "TV_ID": ["a", "a", "a", "b"],
        "Dialogue_ID": ["same"] * 4,
        "Speaker": ["甲", "乙", "甲", "甲"],
        "Utterance": ["一", "二", "三", "四"],
    })
    assert prefixes(frame) == ["", "对方：一", "对方：二。本人：一", ""]


def test_factorized_odds_preserve_neutral_independently_of_direction() -> None:
    """两阶段产生归一化分布，方向条件不改变中立概率。"""
    p = factor_logprobs(torch.tensor([[1., -5.], [1., 5.], [-5., 5.]])).exp()
    torch.testing.assert_close(p.sum(1), torch.ones(3))
    torch.testing.assert_close(p[0, 1], p[1, 1])
    assert p.argmax(1).tolist() == [0, 2, 1]


def test_analog_local_distance_and_labels_ignore_future() -> None:
    """未来数据改写后，起点处的波动特征和个人记忆都保持不变。"""
    data = simulate(True)
    train = data[data.id.isin(["sim-000", "sim-001", "sim-002"])]
    held = data[data.id == "sim-003"].copy()
    pool = training_bank(table(train, snapshots(train), 3), None)
    q = table(held, snapshots(held), 3)
    day = 31
    fixed = q.day.to_numpy() <= day
    first = analog(pool, q, "context", .45, 0)
    held.loc[held.day > day, ["value", "positive_score", "tense_score"]] = .986
    changed = table(held, snapshots(held), 3)
    result = analog(pool, changed, "context", .45, 0)
    np.testing.assert_array_equal(first[fixed], result[fixed])
