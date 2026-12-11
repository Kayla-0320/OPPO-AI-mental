"""覆盖第 50 轮的预算边界、训练折隔离和拟合提交验证。"""
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from experiments import round50_conflict as conflict
from experiments.round50_conflict_audit import grouped_average_precision
from experiments.round50_neutral_followup import recalibrate


def test_alert_threshold_obeys_budget_and_abstains_on_ties() -> None:
    """阈值在全部同分和预算小于一条时仍满足预算。"""
    score = np.arange(100, dtype=float)
    assert int((score >= conflict.alert_threshold(score)).sum()) == 2
    tied = np.r_[np.zeros(97), [3, 3, 3]]
    assert not (tied >= conflict.alert_threshold(tied)).any()
    small = np.arange(15, dtype=float)
    assert not (small >= conflict.alert_threshold(small)).any()


def test_alert_metrics_and_paired_replay() -> None:
    """排序、锁定阈值、混淆计数和聚类区间各自对齐。"""
    gold = np.array([True, False, False, True, False, False])
    score = np.array([.8, .7, .3, .4, .6, .2])
    report = conflict.alert_metrics(gold, score, .7)
    assert report["alerts"] == 2
    assert report["hits"] == report["false_positives"] == report["false_negatives"] == 1
    assert report["average_precision"] == average_precision_score(gold, score)
    tied = np.array([.8, .8, .3, .4, .4, .2])
    assert grouped_average_precision(gold, tied) == pytest.approx(average_precision_score(gold, tied))
    groups = np.array(["a", "a", "a", "b", "b", "b"])
    interval = conflict.paired_ap(gold, score, score, groups, repeats=12)
    assert interval == {"delta": 0, "source_cluster_95": [0, 0], "bootstrap_repeats_used": 12}
    assert conflict.clopper_pearson(0, 0) is None


def test_cross_fit_uses_training_transform_and_can_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证来源隔离、每折变换只拟合一次和续跑可读取同一组预测。"""
    monkeypatch.setattr(conflict, "OUTPUT", tmp_path)
    (tmp_path / "checkpoints").mkdir()
    rows = np.arange(24)
    groups = np.repeat(np.arange(8), 3)
    data = {"source_groups": groups, "text_label": np.tile([-1, 0, 1], 8), "row": rows}
    fitted_groups = []

    def transform(part: dict[str, np.ndarray], fields: tuple[str, ...],
                  fitted: set[int] | None = None) -> tuple[np.ndarray, set[int]]:
        assert fields == conflict.VIEWS["text"]
        sources = {int(value) for value in part["source_groups"]}
        if fitted is None:
            fitted_groups.append(sources)
            fitted = sources
        else:
            assert not (sources & fitted)
        return part["row"][:, None], fitted

    class Classifier:
        classes_ = [-1, 0, 1]

        def fit(self, x: np.ndarray, y: np.ndarray) -> "Classifier":
            assert len(x) == len(y)
            return self

        def predict_proba(self, x: np.ndarray) -> np.ndarray:
            p = np.full((len(x), 3), .1)
            p[np.arange(len(x)), x[:, 0] % 3] = .8
            return p

    monkeypatch.setattr(conflict, "transform", transform)
    monkeypatch.setattr(conflict, "CatBoostClassifier", lambda **_: Classifier())
    predictions = conflict.cross_fit(data, "text", rows, "frozen")
    assert len(fitted_groups) == 4
    assert np.array_equal(predictions.argmax(1), rows % 3)
    assert np.array_equal(conflict.cross_fit(data, "text", rows, "frozen"), predictions)
    assert len(fitted_groups) == 4
    with pytest.raises(ValueError, match="续跑检查点不匹配"):
        conflict.cross_fit(data, "text", rows, "changed")


def test_fit_manifest_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """只有完成并通过逐文件摘要的方案才可进入留出评分。"""
    monkeypatch.setattr(conflict, "OUTPUT", tmp_path)
    artifact = tmp_path / "text_polarity.joblib"
    artifact.write_bytes(b"fitted")
    with pytest.raises(FileNotFoundError):
        conflict.load_commit()
    commit = {"sha256": {artifact.name: conflict.sha(artifact)}}
    conflict.save(tmp_path / "fit_manifest.json", commit)
    assert conflict.load_commit() == commit
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="拟合摘要不匹配"):
        conflict.load_commit()


def test_neutral_recalibration_preserves_conditional_direction() -> None:
    """调高中性概率不改变非中性时的正负方向。"""
    p = np.array([[.1, .5, .4], [.6, .2, .2]])
    result = recalibrate(p, np.array([.8, .6]))
    assert np.allclose(result.sum(1), 1)
    assert np.allclose(result[:, 1], [.8, .6])
    assert np.allclose(result[:, 0] / result[:, 2], p[:, 0] / p[:, 2])
