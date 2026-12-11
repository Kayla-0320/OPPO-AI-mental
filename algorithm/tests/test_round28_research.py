"""验证截止时点、日期聚合及角色注意力的可见性。"""
import numpy as np
import pandas as pd
import torch

from experiments.round28_filter import filtered
from experiments.round28_markov import replay
from experiments.round28_schedule import FIELDS, daily, profile
from experiments.round28_transfer import ContextNet


def test_response_submitted_after_cutoff_is_still_unobserved() -> None:
    start = pd.to_datetime(["2020-01-01T02:00Z", "2020-01-01T12:00Z", "2020-01-02T14:00Z"], utc=True)
    finish = pd.to_datetime(["2020-01-01T02:03Z", "2020-01-02T03:00Z", "2020-01-02T14:10Z"], utc=True)
    raw = pd.DataFrame({"id": ["a"] * 3, "start_utc": start, "finish_utc": finish, "down": [.2, .7, .8]})
    for field in FIELDS:
        raw[field] = [.2, .3, .8]
    current = daily(raw)[["id", "day"]].iloc[:1]
    still_pending = raw.iloc[:2].copy()
    still_pending.loc[1, "finish_utc"] = pd.NaT
    pd.testing.assert_frame_equal(profile(raw, current), profile(still_pending, current))
    assert profile(raw, current)["schedule_share1"].iloc[0] == 0.5


def test_filter_freezes_last_observed_state_at_each_origin() -> None:
    ordinal = 737425
    dates = ordinal + np.array([.1, .7, 1.4, 1.8, 2.1])
    actual = np.array([.5, .3, .62, .75, .9])
    modified = actual.copy()
    modified[2:] = [.9, .2, .1]
    origins = np.array([ordinal, ordinal + 1])
    a, b = (filtered(dates, values, origins) for values in (actual, modified))
    assert np.isfinite(a).all()
    np.testing.assert_allclose(a[0], b[0])
    assert not np.allclose(a[1], b[1])


def test_masked_role_branch_never_reads_invalid_history() -> None:
    torch.manual_seed(42)
    net = ContextNet([]).eval()
    x = torch.ones((1, 3, 768))
    t = torch.zeros((1, 2, 3))
    allowed = torch.zeros((1, 2), dtype=torch.bool)
    with torch.inference_mode():
        a = net(x, t, allowed)
        x[:, 1:, :384] = -6
        b = net(x, t, allowed)
    torch.testing.assert_close(a, b)


def test_markov_prior_is_causal_and_resets_between_dialogues() -> None:
    frame = pd.DataFrame({"Dialogue_ID": ["A", "A", "B"], "Speaker": ["a", "a", "a"]})
    z = np.array([[2.0, 0.0, -2.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    transition = np.repeat((0.8 * np.eye(3) + 0.2 / 3)[None], 3, axis=0)
    options = [(1.1, 1.0, 0.0, 0.0)]
    a = replay(frame, z, transition, np.full(3, 1 / 3), options)
    z[1] = [-5.0, 0.0, 5.0]
    b = replay(frame, z, transition, np.full(3, 1 / 3), options)
    np.testing.assert_array_equal(a[[0, 2]], b[[0, 2]])
    assert a[1, 0] != b[1, 0]
