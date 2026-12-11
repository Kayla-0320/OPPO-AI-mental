"""验证概率边界、个人逆映射和历史隔离。"""
import numpy as np
import pandas as pd

from experiments.round44_distribution import GRID, condition, median, profiles, simulate
from experiments.round44_rank_transfer import calibrated_map, from_rank, to_rank


def test_daily_distribution_does_not_read_future_reports() -> None:
    """未来日的重复观测、零点及取整模式不能进入起点的 CDF。"""
    x = pd.DataFrame({"id": ["a"] * 4, "day": [1, 1, 2, 3], "down": [0., .2, .4, .8]})
    y = x.assign(down=[0., .2, .4, 0.])
    a, b = (profiles(f) for f in (x, y))
    pd.testing.assert_frame_equal(a[0].iloc[:2], b[0].iloc[:2])
    np.testing.assert_array_equal(a[1][:2], b[1][:2])
    assert a[0].zero_prompt.iloc[0] == .5


def test_median_preserves_zero_mass_and_interpolates() -> None:
    """零点质量达到一半时读出零，连续 CDF 可还原对应分位数。"""
    out = median(np.vstack([.55 + .45 * GRID, GRID]))
    np.testing.assert_array_equal(out, [0., .5])
    j = np.flatnonzero(GRID == .2)[0]
    low = condition(GRID[None, :], j, True)[0]
    high = condition(GRID[None, :], j, False)[0]
    assert low[j] == 1. and high[j] == 0. and high[-1] == 1.


def test_personal_rank_mapping_roundtrip() -> None:
    """加入均匀质量后，同一份个人历史可稳定还原分值。"""
    cdf = calibrated_map(np.array([GRID**2, GRID**.5, GRID]))
    values = np.array([.148, .62, .28])
    np.testing.assert_allclose(from_rank(to_rank(values, cdf), cdf), values, atol=1e-12, rtol=0)


def test_positive_and_null_share_report_clocks() -> None:
    """模拟低分机制的对照共享日期、身份和观测缺失。"""
    active, null = simulate(True), simulate(False)
    pd.testing.assert_frame_equal(active.drop(columns="down"), null.drop(columns="down"))
    assert active.down.eq(0.).sum() > null.down.eq(0.).sum()
