"""回归检测中性分解、并列阈值及外部标注对齐。"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import round51_conflict as conflict
from experiments.round51_context_audio import prior_changes
from experiments.round52_conflict import and_sign, newer_voice


def test_factorization_preserves_neutral_and_direction(monkeypatch: pytest.MonkeyPatch) -> None:
    """把是否中性和条件极性合并为归一化概率。"""
    monkeypatch.setattr(conflict, "transform", lambda *_: (np.zeros((2, 1)), {}))
    model = {
        "scaler": {},
        "presence": SimpleNamespace(predict_proba=lambda _: np.array([[.9, .1], [0., 1.]])),
        "direction": SimpleNamespace(predict_proba=lambda _: np.array([[0., 1.], [.8, .2]])),
        "intensity": SimpleNamespace(predict=lambda _: np.array([.1, -.6])),
    }
    probability, strength = conflict.predict_view(model, {}, 1)
    assert np.allclose(probability, [[0., .9, .1], [.8, 0., .2]])
    assert np.allclose(probability.sum(1), 1)
    assert np.allclose(strength, [.1, -.6])


def test_two_sided_signal_and_neutral_are_distinct() -> None:
    """真实相反的双路概率应强于同方向或单路中性。"""
    text = np.array([[.03, .07, .9]] * 3)
    audio = np.array([[.9, .07, .03], [.03, .07, .9], [.05, .9, .05]])
    posteriors = np.stack([text, audio], axis=1)
    values = conflict.calculate(posteriors, posteriors, posteriors[:, :, 2] - posteriors[:, :, 0])
    assert all(score[0] > max(score[1:]) for score in values.values())


def test_source_budget_counts_negatives_and_abstains_on_ties() -> None:
    """预算只基于非冲突，切点同分时不能超额。"""
    gold = np.array([False] * 100 + [True] * 5)
    values = np.r_[np.arange(100), [50, 50, 99, 100, 101]]
    cut = conflict.threshold(gold, values, .01)
    summary = conflict.metrics(gold, values, cut)
    assert summary["false_positives"] == 1
    assert summary["hits"] == 3
    values[98:100] = 99
    cut = conflict.threshold(gold, values, .01)
    assert conflict.metrics(gold, values, cut)["false_positives"] == 0


def test_external_polarities_and_consensus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """区分明确相反、中性、意外及标注分歧。"""
    monkeypatch.setattr(conflict, "LABEL_OUTPUT", tmp_path)
    def record(label: str, votes: list[str]) -> dict:
        return {"label": label, "votes": votes}
    (tmp_path / "unimodal_annotations.json").write_text(json.dumps({"ids": {
        "x": {"text": record("happy", ["happy"] * 5), "audio": record("Anger", ["angry"] * 5)},
        "y": {"text": record("neutral", ["neutral"] * 5), "audio": record("sad", ["neutral"] * 5)},
        "z": {"text": record("surprised", ["surprised"] * 5), "audio": record("sad", ["sad"] * 5)},
    }}), encoding="utf-8")
    labels, keep, consensus = conflict.external_labels({"sample_ids": np.array(["z", "x", "y"])})
    assert labels.tolist() == [[2, -1], [1, -1], [0, -1]]
    assert keep.tolist() == [False, True, True]
    assert consensus[keep].tolist() == [True, False]


def test_speaker_reference_uses_only_three_completed_prior_turns() -> None:
    """乱序会话中的重叠片段、其他说话人和旧于三轮的片段不影响声学参照。"""
    ids = np.array(["overlap", "old", "target", "recent", "other", "middle", "older", "other_dialogue"])
    reference = {
        "sample_ids": ids,
        "speaker_ids": np.array(["a", "a", "a", "a", "b", "a", "a", "a"]),
        "conversation_ids": np.array(["x"] * 7 + ["y"]),
        "audio": np.array([[100], [30], [12], [9], [50], [6], [3], [80]]),
        "speech_emotion": np.zeros((8, 1)),
        "sensevoice_emotion": np.zeros((8, 1)),
    }
    data = {name: rows[2:3] for name, rows in reference.items()}
    times = dict(zip(ids, [
        {"start": 8, "end": 11}, {"start": 0, "end": 1},
        {"start": 10, "end": 12}, {"start": 7, "end": 10},
        {"start": 6, "end": 8}, {"start": 5, "end": 7},
        {"start": 2, "end": 4}, {"start": 7, "end": 9},
    ], strict=True))
    changes, counts = prior_changes(data, reference, times)
    assert counts.tolist() == [3]
    assert changes.tolist() == [[6., 0., 0.]]


def test_new_voice_excludes_unavailable_rows_and_preserves_request_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """缓存位置不同及解码失败时，标签与新旧特征仍按同一身份对齐。"""
    monkeypatch.setattr("experiments.round52_conflict.VOICE", tmp_path)
    np.savez(tmp_path / "valid.npz", ids=["a", "b", "c"], available=[True, False, True],
             embedding=[[1], [2], [3]], probabilities=[[.1], [.2], [.3]])
    keep, embeddings, probabilities = newer_voice("valid", np.array(["c", "x", "b", "a"]))
    assert keep.tolist() == [True, False, False, True]
    assert embeddings[:, 0].tolist() == [3, 1]
    assert probabilities[:, 0].tolist() == [.3, .1]


def test_new_voice_conflict_score_is_symmetric() -> None:
    """互换文音两侧不影响严格反向的联合分数。"""
    text = np.array([[0., 0., 1.], [0., 1., 0.]])
    voice = np.array([[.8, .1, .1], [1., 0., 0.]])
    np.testing.assert_allclose(and_sign(text, voice), [.8, 0.])
    np.testing.assert_allclose(and_sign(voice, text), [.8, 0.])
