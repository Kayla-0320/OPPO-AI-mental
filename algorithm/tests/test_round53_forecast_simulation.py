"""核验合成前瞻窗的时间边界、缺失回退和配对噪声。"""
import numpy as np
import pandas as pd

from experiments.round53_forecast_simulation import (
    ARMS, BASE_COLUMNS, forecast, modal_daily, modal_history, person_rows, planned_signal,
)
from experiments.round53_forecast_guard import guard


def test_plan_versions_use_only_information_available_at_issue() -> None:
    """改期与取消只能影响确认后的预测。"""
    records = [(0, 8, 12, 1.), (0, 4, 9, 1.), (0, 10, 12, 0.)]
    assert planned_signal(records, 6, 3) == 1.
    assert planned_signal(records, 8, 1) == 0.
    assert planned_signal(records, 8, 1, latest=False) == 1.
    assert planned_signal(records, 9, 3) == 1.
    assert planned_signal(records, 10, 3) == 0.


def test_gate_filters_low_quality_conflicts_and_future_values() -> None:
    """有歧义和缺失时可回退，未来模态不能被历史聚合使用。"""
    raw, gated = modal_daily(
        np.array([[.7, .1], [.8, .1], [np.nan, np.nan], [.9, np.nan]]),
        np.array([[.9, .1], [.9, .9], [.9, .9], [.9, .9]]),
    )
    np.testing.assert_allclose(raw[:2], [.4, .45])
    np.testing.assert_allclose(gated, [.7, np.nan, np.nan, .9], equal_nan=True)
    np.testing.assert_allclose(modal_history(gated, 2), .2)
    assert modal_history(gated, 1) == modal_history(gated[:2], 1)
    assert modal_history(np.array([np.nan, np.nan]), 1) == 0.


def test_no_extra_evidence_falls_back_exactly_to_same_history() -> None:
    """缺模态和事件时退回原自评基线，预测日期保持一致。"""
    row = {name: .4 for name in BASE_COLUMNS}
    row.update(id="P100", origin=2, target_day=5, y=.6, ema=.5, modal_today_used=False,
               modal=0., raw_modal=0., events=0., stale_events=0.)
    model = {"history": [0.] * (1 + len(BASE_COLUMNS)),
             "correction": {name: [1.] * len(cols) for name, cols in ARMS.items()}}
    result = forecast(pd.DataFrame([row]), model).iloc[0]
    assert result.target_day == 5
    assert all(result[arm] == result["history"] == .4 for arm in ARMS)
    assert result.event_signal == result.stale_event_signal == 0.
    assert result["events"] == .4


def test_stress_changes_observations_but_keeps_same_truth_and_windows() -> None:
    """配对压力测试复用完全相同的模拟人日结果。"""
    clean = person_rows(99, signal=True, stressed=False)
    stress = person_rows(99, signal=True, stressed=True)
    for horizon, rows in clean.items():
        assert [(r["id"], r["origin"], r["target_day"], r["y"]) for r in rows] == [
            (r["id"], r["origin"], r["target_day"], r["y"]) for r in stress[horizon]
        ]
        assert all(r["target_day"] - r["origin"] == horizon for r in rows)
        assert any(a["modal"] != b["modal"] for a, b in zip(rows, stress[horizon], strict=True))


def test_guard_uses_only_matured_results_and_isolates_people() -> None:
    """当前目标尚未揭晓时不能影响自己的附加证据权重。"""
    rows = pd.DataFrame({"id": ["A", "A", "A", "B"], "origin": [1, 2, 3, 3],
                         "target_day": [2, 3, 4, 4], "history": [.5] * 4,
                         "joint": [.7] * 4, "y": [.1] * 4})
    result = guard(rows)
    assert result["matured"].tolist() == [0, 0, 1, 0]
    assert result["guard_weight"].tolist()[:2] == [.5, .5]
    assert result["guard_weight"].tolist()[2] < .5
    assert result["guard_weight"].tolist()[3] == .5
    rows.loc[1:, "y"] = .9
    np.testing.assert_allclose(guard(rows)["guard_weight"], result["guard_weight"])
    rows.loc[1, "y"] = np.nan
    gated = guard(rows)
    assert np.isfinite(gated["guarded"]).all()
    assert gated["matured"].tolist() == [0, 0, 1, 0]
