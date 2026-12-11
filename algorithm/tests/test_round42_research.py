"""保留缺失掩码、个人睡眠基准和预测起点隔离。"""
import numpy as np
import pandas as pd

from experiments.round42_sleep import MASK, profiles, simulate


def test_profile_uses_no_sleep_report_after_origin() -> None:
    """未来日期的睡眠和情绪不会改变当前档案。"""
    raw = pd.DataFrame({"id": ["a"] * 5, "day": [1, 2, 3, 7, 9], "value": [.5, .6, .3, .7, .8],
                        "hours": [6., 8., 3., 8., 9.], "difficult": [.6, .2, .8, .4, .2],
                        "unsatisfy": [.5, .3, .7, .6, .3]})
    revised = raw.copy()
    revised.loc[revised.day > 3, ["value", "hours", "difficult", "unsatisfy"]] = 0.
    x, y = (profiles(p).loc[lambda t: t.day <= 3] for p in (raw, revised))
    pd.testing.assert_frame_equal(x, y)
    assert x.short_now.iloc[-1] > 0.


def test_missing_sleep_is_distinct_from_short_sleep() -> None:
    """无记录与真正短睡有独立特征，缺日保留实际日历距离。"""
    raw = pd.DataFrame({"id": ["a"] * 3, "day": [1, 3, 4], "value": [.3, .4, .3],
                        "hours": [7., np.nan, 2.], "difficult": [.2, np.nan, .6],
                        "unsatisfy": [.2, np.nan, .4]})
    f = profiles(raw)
    assert f.sleep_today.tolist() == [1., 0., 1.]
    assert f.sleep_age.iloc[1] == 2. / 14.
    assert f.short_now.iloc[1] == 0. < f.short_now.iloc[2]


def test_paired_simulations_share_sleep_and_missingness() -> None:
    """开关只影响情绪目标，睡眠值和覆盖标记完整匹配。"""
    real, null = simulate(True), simulate(False)
    pd.testing.assert_frame_equal(real.drop(columns="value"), null.drop(columns="value"))
    assert not real.value.equals(null.value)
    pd.testing.assert_frame_equal(profiles(real)[list(MASK)], profiles(null)[list(MASK)])
