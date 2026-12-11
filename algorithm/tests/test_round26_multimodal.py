"""第 26 轮的模态缺失与对照完整性回归。"""
import json

import numpy as np
import pytest
import torch

from experiments import round26_compare
from experiments.round26_conflict import conflict_features, heldout_audio_swap
from experiments.round26_context import ReliabilityFusion


def test_missing_audio_is_not_classified_as_cross_modal_evidence() -> None:
    evidence = np.zeros((2, 40))
    evidence[:, 3] = 1
    evidence[0, 8] = 1
    evidence[:, 25] = 1
    evidence[0, 26] = 1
    active, conflict, features = conflict_features(evidence, np.ones((2, 3)))
    np.testing.assert_array_equal(active, [True, False])
    np.testing.assert_array_equal(conflict, [1, 0])
    assert np.isfinite(features).all()


def test_audio_swap_keeps_the_text_and_changes_source() -> None:
    n = 4
    original = {
        name: np.arange(n)
        for name in ("audio", "speech", "speech_emotion", "speech_available", "sensevoice",
                     "sensevoice_query", "sensevoice_emotion", "sensevoice_available")
    }
    groups = np.array(["a", "a", "b", "b"])
    original.update(source_groups=groups, sample_ids=np.array(["1", "2", "3", "4"]),
                    quality=np.arange(12).reshape(4, 3), modality_mask=np.ones((4, 3), bool))
    shuffled, donor = heldout_audio_swap(original, np.ones(n, bool))
    assert (groups != groups[donor]).all()
    np.testing.assert_array_equal(shuffled["audio"], original["audio"][donor])
    np.testing.assert_array_equal(shuffled["quality"][:, [0, 2]], original["quality"][:, [0, 2]])
    np.testing.assert_array_equal(shuffled["quality"][:, 1], original["quality"][donor, 1])


def test_gated_model_outputs_finite_scores_with_no_audio_or_video() -> None:
    widths = [4] * 8
    model = ReliabilityFusion(widths).eval()
    features = tuple(torch.ones(2, 3, 4) if i < 4 else torch.zeros(2, 3, 4)
                     for i in range(8))
    with torch.no_grad():
        score = model((*features, torch.tensor([[1., 0., 0.], [1., 0., 0.]])))
    assert score.shape == (2, 3)
    assert torch.isfinite(score).all()


def test_full_benchmark_refuses_incomplete_or_repeated_rows(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(round26_compare, "OMNI", tmp_path)
    (tmp_path / "context_inputs.json").write_text(json.dumps([{"id": "a"}, {"id": "b"}]), "utf8")
    row = json.dumps({"id": "a", "scores": [0.4, 0.5, 0.1]}) + "\n"
    path = tmp_path / "context.jsonl"
    path.write_text(row, "utf8")
    with pytest.raises(ValueError, match="1/2"):
        round26_compare.load_qwen("context", True)
    path.write_text(row * 2, "utf8")
    with pytest.raises(ValueError, match="重复"):
        round26_compare.load_qwen("context", False)
