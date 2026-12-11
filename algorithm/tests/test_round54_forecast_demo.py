"""回归验证手工情境遵守和研究队列一致的时间限制。"""
import copy

from experiments.round53_forecast_simulation import ARMS, BASE_COLUMNS, HORIZONS
from experiments.round54_forecast_demo import fixture, scenario_rows


def rehearsal_cases() -> tuple[dict, dict, dict]:
    """确定性无外部文件的系数夹具。"""
    models = {
        str(h): {
            "history": [0.] * (1 + len(BASE_COLUMNS)),
            "correction": {name: [.1] * len(cols) for name, cols in ARMS.items()},
        }
        for h in HORIZONS
    }
    return fixture(), models, {h: .12 for h in HORIZONS}


def test_future_truth_and_revisions_cannot_change_old_snapshot() -> None:
    """提前改写未来自评或计划都不能改动过去发出的快照。"""
    cases, models, radii = rehearsal_cases()
    story = cases["story"]
    original = scenario_rows("story", story, models, radii)
    changed = copy.deepcopy(story)
    changed["mood"][9] = 10.
    changed["plans"][1] = (0, 7, 14, .5)
    edited = scenario_rows("story", changed, models, radii)
    assert original["days"][6] == edited["days"][6]
    assert original["days"][6]["forecasts"][3]["event_used"]
    assert not original["days"][7]["forecasts"][3]["event_used"]
    assert not any(row["event_used"] for row in original["days"][9]["forecasts"].values())


def test_modal_and_missing_rehearsals_default_conservatively() -> None:
    """冲突回退、单路质量保留、缺失待补及恢复均触发正确路径。"""
    cases, models, radii = rehearsal_cases()
    conflict = scenario_rows("conflict", cases["conflict"], models, radii)["days"]
    assert conflict[5]["modality"] == "conflict"
    assert conflict[5]["modality_accepted"] == []
    assert all(row["forecast"] == row["baseline"] for row in conflict[5]["forecasts"].values())
    assert conflict[6]["modality_accepted"] == ["文字"]
    sparse = scenario_rows("sparse", cases["sparse"], models, radii)["days"]
    assert sparse[5]["status"] == "missing_today"
    assert sparse[7]["status"] == "few_observations"
    assert sparse[8]["status"] == "ready"
    assert sparse[8]["forecasts"][3]["target"] == 11
    assert 11 not in cases["sparse"]["mood"]
    for case in (conflict, sparse):
        for snapshot in case.values():
            for row in snapshot["forecasts"].values():
                assert 1 <= row["reference"][0] <= row["forecast"] <= row["reference"][1] <= 10
