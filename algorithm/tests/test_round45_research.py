"""验证表格因果特征、按人抽样和跨跨度反馈。"""
import numpy as np
import pandas as pd

from experiments.round45_feedback import pooled
from experiments.round45_tabular import PER_SPAN, profiles, sampled_indices


def test_profile_invariant_to_future_observations() -> None:
    """未来日的情绪和辅助字段不可进入当前表格。"""
    raw = pd.DataFrame({"id": ["a"] * 4, "day": [3, 4, 6, 7], "value": [.3, .2, .55, .8],
                        "aux": [.55, .7, .1, .3]})
    changed = raw.copy()
    changed.loc[changed.day == 7, ["value", "aux"]] = .0
    q = pd.DataFrame({"id": ["a"], "day": [6], "target_day": [9], "h": [3], "reference": [.4], "expert": [.43]})
    original = profiles(raw, q, ("aux",))
    altered = profiles(changed, q, ("aux",))
    for a, b in zip(original, altered, strict=True):
        np.testing.assert_array_equal(a, b)


def test_context_sampling_uses_dates_not_labels() -> None:
    """每一人每一跨度按同一个容量取样，且选日不读取结果。"""
    f = pd.DataFrame([(uid, h, day, 0.) for uid in ("u1", "u2") for h in (1, 3, 7) for day in range(50)],
                     columns=["id", "h", "day", "y"])
    a = sampled_indices(f)
    b = sampled_indices(f.assign(y=np.linspace(0., 1., len(f))))
    np.testing.assert_array_equal(a, b)
    assert f.loc[a].groupby(["id", "h"]).size().eq(PER_SPAN).all()


def test_feedback_counts_each_revealed_target_once() -> None:
    """同一目标日的重复预测可以共享误差信息，兑现前保持不可见。"""
    f = pd.DataFrame({"id": ["a"] * 3, "day": [1, 2, 5], "target_day": [3, 4, 6],
                      "f": [.4, .4, .4], "y": [.8, .2, .99]})
    duplicate = pd.concat([f, f.iloc[[0]]], ignore_index=True)
    future = f.assign(y=[.8, .2, .01])
    np.testing.assert_allclose(pooled(f, "f"), pooled(duplicate, "f")[:3], atol=0., rtol=0.)
    np.testing.assert_allclose(pooled(f, "f"), pooled(future, "f"), atol=0., rtol=0.)
    np.testing.assert_array_equal(pooled(f, "f")[:2], [.4, .4])
