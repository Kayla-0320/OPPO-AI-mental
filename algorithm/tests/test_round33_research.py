"""核验短句对选择和个人多条目转移的严格时间边界。"""
import numpy as np
import pandas as pd
import torch

from experiments.round33_short import contrast_loss, contrast_pairs, style
from experiments.round33_var import FIELDS, limit, project, simulate, summarize, table, transitions


def test_short_pair_has_same_text_different_label_and_show() -> None:
    """只在同一短句存在相反标签和不同剧来源时组对。"""
    frame = pd.DataFrame({"Utterance": ["对", "对！", "对", "真好"], "Sentiment": [
        "negative", "positive", "negative", "positive"], "TV_ID": [1, 2, 1, 2]})
    pairs = contrast_pairs(frame)
    assert len(pairs) == 3
    for a, b in pairs:
        assert {frame.TV_ID[a], frame.TV_ID[b]} == {1, 2}
        assert frame.Sentiment[a] != frame.Sentiment[b]
        assert frame.Utterance[a].rstrip("！") == frame.Utterance[b].rstrip("！")


def test_ranking_prefers_the_correct_context() -> None:
    """不同语境下正确给标签排序会降低训练目标。"""
    scores = torch.tensor([[3., 0., -1.], [-1., 0., 3.]])
    labels = torch.tensor([0, 2])
    assert contrast_loss(scores, labels) < contrast_loss(scores.flip(0), labels)


def test_speaker_change_does_not_cross_dialogues() -> None:
    """跨剧对话编号重用时不把第一条误判为换人。"""
    frame = pd.DataFrame({"TV_ID": [1, 1, 2], "Dialogue_ID": [1, 1, 1],
                          "Utterance": ["好的", "我有话想跟你当面谈", "嗯"], "Speaker": ["甲", "乙", "甲"]})
    short, switches = style(frame)
    assert short.tolist() == [True, False, True]
    assert switches.tolist() == [False, True, False]


def test_personal_transition_is_stable_and_uses_no_future_value() -> None:
    """改写未来后预测保持一致，外推矩阵有稳定谱半径。"""
    frame = simulate(True)
    frame = frame[frame.id == "sim-001"].copy()
    origins = table(frame, 3, "sim_signal")
    def forecast(data: pd.DataFrame) -> np.ndarray:
        return project(transitions(summarize(data)), origins, 3, np.eye(3) * .45, (3, 5., .65, 0.))

    previous = forecast(frame)
    frame.loc[frame.day > 40, list(FIELDS)] = .999
    np.testing.assert_array_equal(previous[origins.day <= 40], forecast(frame)[origins.day <= 40])
    assert np.max(np.abs(np.linalg.eigvals(limit(np.array([[1.2, 1.0], [.4, 1.25]]))))) <= .9600001
