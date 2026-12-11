"""验证基础模型日历窗和留人组合的因果约束。"""
import numpy as np
import pandas as pd

from experiments.round43_calibrate import fit
from experiments.round43_tirex import calendar


def test_calendar_preserves_days_and_ignores_future_channels() -> None:
    """实际缺日独立保留，未来目标及协变量改动不进入输入。"""
    raw = pd.DataFrame({"id": ["a"] * 3, "day": [2, 4, 5], "value": [.2, .3, .4], "aux": [.5, .6, .7]})
    query = pd.DataFrame({"id": ["a"], "day": [4]})
    before = calendar(raw, query, ("aux",), 4)
    changed = raw.copy()
    changed.loc[changed.day == 5, ["value", "aux"]] = 1.
    np.testing.assert_array_equal(before, calendar(changed, query, ("aux",), 4))
    assert before.shape == (1, 2, 4)
    assert np.isnan(before[:, :, [0, 2]]).all()
    np.testing.assert_allclose(before[0, :, -1], [.3, .6])


def test_context_never_crosses_participant() -> None:
    """同日其他人的自评无法填补该人的日历窗。"""
    raw = pd.DataFrame({"id": ["a", "b"], "day": [4, 3], "value": [.2, .9]})
    out = calendar(raw, raw.loc[[0], ["id", "day"]], (), 2)
    assert np.isnan(out[0, 0, 0])
    np.testing.assert_allclose(out[0, 0, 1], .2)


def test_calibration_simplex_is_person_balanced() -> None:
    """重复复制同一人的等值窗口不会改变按人等权解。"""
    raw = pd.DataFrame({"id": ["a", "b", "c"], "y": [.2, .3, .9], "reference": [.2, .4, .4],
                        "univariate": [.45, .2, .8], "affect": [.6, .3, .7]})
    expanded = pd.concat([raw, raw.iloc[[0, 0, 0, 0]]], ignore_index=True)
    fields = ("reference", "univariate", "affect")
    model = fit(raw, fields, .02)
    np.testing.assert_allclose(model, fit(expanded, fields, .02), atol=1e-8, rtol=0)
    assert np.all(model >= 0.)
    np.testing.assert_allclose(model.sum(), 1.)
