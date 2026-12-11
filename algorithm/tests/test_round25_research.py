"""验证个人校准的时间边界与新排序、分类入口。"""

import numpy as np
import pandas as pd
import torch

from experiments.round25_cped import ANCHOR, apply
from experiments.round25_days import forecast
from experiments.round25_excerpt import excerpt
from experiments.round25_intraday import ITEMS, payload
from experiments.round25_memory import normalize
from experiments.round25_text import RoleContext


def test_online_update_waits_for_exact_target_day() -> None:
    days = np.array([0, 1, 3, 4, 7])
    targets = days + 3
    known = np.array([0.30, 0.57, 0.58, 0.12, 0.11])
    bank = np.tile([0.4, 0.5, 0.45, 0.2, 0.32, 0.31, 0.24], (len(days), 1))
    args = (10.0, 7.0, 0.60, 3.0)
    old = forecast(days, targets, known, bank, args)
    known[1:] = [0.90, 0.60, 0.47, 0.90]
    new = forecast(days, targets, known, bank, args)
    np.testing.assert_allclose(new[:3], old[:3])
    assert new[3] != old[3]
    assert new[0] == bank[0, 0]


def test_query_normalization_uses_only_its_candidates_and_handles_ties() -> None:
    groups = np.array(["a", "b", "a", "b"])
    x = np.array([3.0, 58.0, 3.0, 105.0])
    standardized = normalize(x, groups, "rank")
    np.testing.assert_array_equal(standardized, [0.75, 0.5, 0.75, 1.0])
    for mode in ("standard", "winsor"):
        z = normalize(x, groups, mode)
        assert np.isfinite(z).all()
        np.testing.assert_array_equal(z[[0, 2]], 0)


def test_excerpt_can_find_a_match_after_long_first_part() -> None:
    text = "neutral " * 95 + "visited Venice and Rome " + "neutral " * 55
    fragment, start, n = excerpt("Which cities, Venice or Rome, did I visit?", text, size=14)
    assert "Venice" in fragment and "Rome" in fragment
    assert start > 0 and n == 154


def test_role_attention_without_history_is_finite() -> None:
    net = RoleContext([5]).eval()
    with torch.inference_mode():
        result = net(
            [torch.zeros((1, 9, 5))], torch.zeros((1, 8, 3)), torch.zeros((1, 8), dtype=torch.bool)
        )
    assert result[0].shape == (1, 3) and torch.isfinite(result[0]).all()


def test_fusion_uses_class_wise_weights_and_fixed_scaling() -> None:
    x = np.zeros((2, len(ANCHOR), 3))
    x[0, 2, 1] = 1
    x[1, 3, 2] = 1
    a = np.ones((1, len(ANCHOR), 1))
    w = np.tile(ANCHOR[:, None], (1, 3))
    np.testing.assert_array_equal(apply(x.reshape(2, -1), (a, w, np.zeros(3))), [1, 2])


def test_intraday_features_ignore_next_day_measurements() -> None:
    """UTC 日结束后的自评不能改变该日发出的预测。"""
    times = pd.to_datetime(["2026-11-21T09:00:00Z", "2026-11-21T17:00:00Z", "2026-11-22T03:00:00Z"])
    d = times[0].toordinal()
    raw = pd.DataFrame(
        {"id": "fixture", "day": [d, d, d + 1], "finish_utc": times, **{k: [0.2, 0.7, 1.0] for k in ITEMS}}
    )
    origin = pd.DataFrame({"id": ["fixture"], "day": [d]})
    a = payload(raw, origin)
    b = payload(raw.iloc[:2], origin)
    np.testing.assert_array_equal(a, b)
    assert a[0, :, -1].sum() == 2
