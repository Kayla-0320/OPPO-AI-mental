"""核对第 24 轮新特征的时间边界和实验维度。"""

import numpy as np
import pandas as pd
import torch

from experiments.round24_cped import states
from experiments.round24_days import DOMAINS, profiles
from experiments.round24_memory import ROUTES, feature_rows
from experiments.round24_text import TextSequence, build_links


def test_text_sequence_does_not_read_overlap_or_another_conversation() -> None:
    utterances = [
        dict(conversation=c, speaker=s, start=a, end=b)
        for c, s, a, b in [
            ("a", "x", 1, 2),
            ("a", "y", 1.5, 4),
            ("b", "x", 1, 2),
            ("a", "x", 3, 4),
            ("a", "y", 5, 6),
        ]
    ]
    links, data, mask = build_links(utterances)
    assert links[3, mask[3]].tolist() == [0]
    assert data[3, 0, 0] == 1
    assert set(links[4, mask[4]]) == {0, 1, 3}
    model = TextSequence([4]).eval()
    prediction = model(
        [torch.zeros((1, 9, 4))], torch.zeros((1, 8, 3)), torch.zeros((1, 8), dtype=torch.bool)
    )
    assert prediction[0].shape == (1, 3) and torch.isfinite(prediction[0]).all()


def test_current_context_preserved_when_future_scores_change() -> None:
    f = pd.DataFrame(
        {
            "Dialogue_ID": ["a", "a", "b", "a"],
            "Speaker": ["u", "v", "u", "u"],
            "Utterance": ["甲", "乙", "丙", "丁"],
        }
    )
    raw = np.array([[0.3, 0.1, 0.6], [0.7, 0.2, 0.1], [0.5, 0.3, 0.2], [0.4, 0.1, 0.5]])
    full = states(f, raw)
    raw[3] = [0, 1, 0]
    corrupted = states(f, raw)
    np.testing.assert_array_equal(full[:3], corrupted[:3])
    np.testing.assert_allclose(full[3, 3:6], [0.3, 0.1, 0.6])
    np.testing.assert_array_equal(full[2, 3:6], [0, 0, 0])


def test_rolling_multivariate_profiles_use_elapsed_days() -> None:
    f = pd.DataFrame({"id": ["a", "a", "a", "a"], "day": [1, 2, 5, 12]})
    for cols in DOMAINS.values():
        for name in cols:
            f[name] = [0.1, 0.4, 0.8, 0.2]
    got = profiles(f)
    short = profiles(f.iloc[:3])
    pd.testing.assert_frame_equal(got.iloc[:3], short)
    assert got.loc[2, "mood_coverage3"] == 1 / 3
    assert got.loc[2, "mood_coverage7"] == 3 / 7


def test_memory_features_only_cover_valid_candidates() -> None:
    docs = ["user: coffee and eggs", "assistant: second breakfast", "user: apples"]
    roles = ["user", "assistant", "user"]
    paths = [[2, 0]] + [[0]] * (len(ROUTES) - 1)
    ids, x = feature_rows(
        "last breakfast?",
        docs,
        roles,
        np.array([2.0, 1.0, 0.0]),
        np.array([0, 0, 1]),
        paths,
        (np.array([0.1, 0.4, 0.3]), np.array([0.0, 0.2, 0.0]), np.zeros(3)),
    )
    assert ids.tolist() == [2, 0] and np.isfinite(x).all()
    assert x[0, 0] == 1.0 and x[0, 1] == 0.0
