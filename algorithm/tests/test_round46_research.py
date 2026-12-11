"""验证个人样例和连续反馈的可见时间与日期去重。"""
import numpy as np
import pandas as pd

from experiments.round46_kernel import available, forecast
from experiments.round46_landmark import personal_memory, signatures


def test_personal_context_only_includes_revealed_unique_dates() -> None:
    """同一目标日的多个跨度只选一份，未兑现日期被排除。"""
    f = pd.DataFrame({"target_day": [4, 4, 5, 6, 8], "h": [1, 3, 7, 1, 3]})
    use = personal_memory(f, np.arange(len(f)), 6)
    assert f.target_day.iloc[use].tolist() == [4, 5, 6]
    assert 4 not in use


def test_donor_signature_never_reads_past_landmark() -> None:
    """修改标记日后的历史，不会改变此前估出的供体特征。"""
    raw = pd.DataFrame({"id": ["a"] * 5, "day": [4, 7, 11, 22, 34], "value": [.2, .3, .4, .8, .9]})
    altered = raw.copy()
    altered.loc[altered.day > 18, "value"] = 0.
    pd.testing.assert_frame_equal(signatures(raw, 14), signatures(altered, 14))


def test_kernel_prefers_same_horizon_for_each_date() -> None:
    """同一日期有多条结果时，选择与查询跨度最接近的一份。"""
    day = np.array([1, 3, 4, 5, 8])
    target = np.array([4, 4, 7, 6, 11])
    span = target - day
    picks = available(day, target, span, 4)
    assert target[picks].tolist() == [7, 6, 4]
    assert picks[-1] == 0


def test_kernel_cannot_read_unrevealed_labels() -> None:
    """扰动尚未兑现的目标，所有更早窗口的结果保持不变。"""
    n = 12
    frame = pd.DataFrame({"id": ["a"] * n, "day": np.arange(n), "target_day": np.arange(n) + 1,
                          "h": np.ones(n, dtype=int), "y": np.full(n, .7), "prior": np.full(n, .5)})
    changed = frame.assign(y=frame.y.where(frame.target_day <= 6, .1))
    a, b = (forecast(x, np.zeros((n, 27)))[0] for x in (frame, changed))
    np.testing.assert_array_equal(a[:7], b[:7])
    assert np.all(a[6] > .5) and np.any(a[-1] > b[-1])
