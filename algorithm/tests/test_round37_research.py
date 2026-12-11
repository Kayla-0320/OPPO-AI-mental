"""核验复测方差、状态转移、因果过滤的回归边界。"""
import numpy as np
import pandas as pd

from experiments.round37_filter import filter_days
from experiments.round37_reporting import emission, expect, given_reply
from experiments.round37_state import FIELDS, expectation, filter_forward, observation, summarize


def test_day_likelihood_is_flat_on_missing_days() -> None:
    """完全缺测日只推进转移，不能为某个状态增加证据。"""
    raw = pd.DataFrame({"id": ["unit"] * 4, "day": [1, 1, 3, 3],
                        "down": [.3, .4, .25, .55], "content": [.2] * 4, "worried": [.5] * 4})
    fixed = summarize(raw)["unit"]
    assert fixed[0].tolist() == [1, 2, 3]
    likelihood = observation(fixed, 3, True)
    np.testing.assert_array_equal(likelihood[1], np.ones(5))
    transition = .65 * np.eye(5) + .35 / 5
    states, _ = filter_forward(likelihood, transition)
    np.testing.assert_allclose(states[1], states[0] @ transition, atol=1e-14)
    np.testing.assert_allclose(expectation(likelihood, transition).sum(), 2., atol=1e-12)


def test_high_replicate_variation_reduces_day_evidence_with_same_mean() -> None:
    """两个日均相同的输入中，分歧大的复测产生较平坦的发射分布。"""
    f = pd.DataFrame({"id": ["unit"] * 6, "day": [1, 1, 2, 2, 3, 3],
                      "down": [.25, .25, .2, .3, .6, .6],
                      "content": [.38] * 6, "worried": [.64] * 6})
    clean = summarize(f)["unit"]
    f.loc[f.day == 3, "down"] = [.22, .98]
    noisy = summarize(f)["unit"]
    np.testing.assert_allclose(clean[1], noisy[1], atol=1e-12)
    assert clean[5][-1, 0] < noisy[5][-1, 0]
    assert observation(clean, 1, True)[-1].min() < observation(noisy, 1, True)[-1].min()


def test_daily_filter_ignores_future_measurements() -> None:
    """未来有重复自评也不进入当前状态或后续目标日的推演。"""
    rng = np.random.default_rng(42)
    data = pd.DataFrame(rng.uniform(.25, .8, size=(24, len(FIELDS))), columns=FIELDS)
    data["id"], data["day"] = "unit", np.repeat(np.arange(12), 2)
    query = np.array([5, 8])
    before = filter_days(summarize(data)["unit"], query)
    data.loc[data.day > 8, list(FIELDS)] = .999
    after = filter_days(summarize(data)["unit"], query)
    np.testing.assert_array_equal(before, after)


def test_reporting_evidence_uses_only_the_observed_prefix() -> None:
    """未来是否报告对当前过滤状态透明，条件分布由训练概率独立计算。"""
    raw = np.ones((4, 5))
    answers = np.array([True, False, True, False])
    rates = np.array([.90, .83, .76, .63, .55])
    trans = .65 * np.eye(5) + .35 / 5
    present = filter_forward(emission(raw, answers, rates), trans)[0]
    answers[-1] = True
    modified = filter_forward(emission(raw, answers, rates), trans)[0]
    np.testing.assert_array_equal(present[:3], modified[:3])
    condition = given_reply(present[:3], rates)
    np.testing.assert_allclose(condition.sum(1), 1.)
    assert np.all(condition[:, 0] > present[:3, 0])
    _, occupancy, replies = expect(raw, answers, trans, rates)
    np.testing.assert_allclose([occupancy.sum(), replies.sum()], [len(raw), answers.sum()])
