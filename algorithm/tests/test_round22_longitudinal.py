"""验证线上历史筛选与逐日研究预测的时间边界。"""

import time
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from assessment.longitudinal_collection import LongitudinalCollection
from assessment.longitudinal_memory import EventMemoryStore
from experiments.round22_context import matrix
from experiments.round22_days import BASE, CONTEXT, MEMORY, windows
from experiments.round22_predict import forecasts
from shared import InnovationObservation


def test_busy_conversation_history(tmp_path: Path) -> None:
    store = EventMemoryStore(tmp_path / "memory.db")
    store.consent("u", True)
    collect = LongitudinalCollection(store)
    collect.collection_consent("u", True, "round22")
    now = time.time() - 10
    obs = asdict(
        InnovationObservation(available=True, probabilities=[0.1, 0.2, 0.7], observed_modalities=["text"])
    )
    for i in range(80):
        convo = "relevant" if i < 12 else "other"
        collect.record_trace("u", str(i), now - 100 + i, obs, "a" * 64, convo, "base", True)
    collect.record_trace("u", "future", now + 1, obs, "a" * 64, "relevant", "base", True)
    history = collect.context_history("u", "relevant", "T", "base", now, "11")
    assert [row["observation_id"] for row in history] == [str(i) for i in range(1, 11)]
    assert not collect.context_history("u", "relevant", "TV", "base", now, "")
    assert [
        r["observation_id"] for r in collect.context_history("u", "relevant", "T", "base", now + 86401, "")
    ] == ["future"]
    assert not collect.context_history("u", "relevant", "T", "base", now + 86402, "")
    collect.collection_consent("u", False, "round22")
    assert not collect.context_history("u", "relevant", "T", "base", now, "")


def test_only_completed_turns_and_same_conversation() -> None:
    rows = [
        dict(conversation=c, speaker=s, start=a, end=b)
        for c, s, a, b in [
            ("a", "me", 0, 1),
            ("a", "peer", 1, 2),
            ("a", "peer", 1, 8),
            ("b", "me", 0, 1),
            ("a", "me", 3, 4),
            ("a", "peer", 5, 6),
        ]
    ]
    matrix_out, mask = matrix(rows, np.array([[1], [2], [99], [66], [4], [9]]))
    assert mask[4] and matrix_out[4].tolist() == [4, 1, 2]


def test_future_free_inference_agrees_with_offline_windows() -> None:
    source = pd.DataFrame(
        {
            "id": "fixture",
            "day": [1, 2, 3, 5, 6, 10],
            "value": [0.2, 0.5, 0.4, 0.8, 0.6, 0.9],
            "ctx": [0.4, np.nan, 0.6, 0.2, 0.6, 0.7],
        }
    )
    weights = {
        str(h): {
            "full": {
                "cols": BASE + CONTEXT + MEMORY,
                "weights": [0] + [0.001] * (len(BASE + CONTEXT + MEMORY)),
            }
        }
        for h in (1, 3, 7)
    }
    history = [
        {
            "date": (date(2026, 1, 1) + timedelta(days=int(r.day) - 1)).isoformat(),
            "low_mood": r.value * 100,
            "anhedonia": r.ctx * 100 if np.isfinite(r.ctx) else None,
        }
        for r in source.iloc[:3].itertuples()
    ]
    result = forecasts(history, weights)
    assert [row["target_date"] for row in result["predictions"]] == [
        "2026-01-04",
        "2026-01-06",
        "2026-01-10",
    ]
    for h in (3, 7):
        observed = windows(source, h).query("day == 3").iloc[0]
        predicted = 100 * (observed.median3 + 0.001 * observed[BASE + CONTEXT + MEMORY].sum())
        assert result["predictions"][(1, 3, 7).index(h)]["predicted_low_mood_0_100"] == round(predicted, 3)
    assert 3 not in windows(source, 1).day.values
    with pytest.raises(ValueError, match="日均"):
        forecasts(history + history[:1], weights)
    with pytest.raises(ValueError, match="至少三个"):
        forecasts(history + [{"date": "2026-01-11", "low_mood": 5}], weights)
    with pytest.raises(ValueError, match="100"):
        forecasts([dict(history[0], low_mood=101)], weights)


def test_research_classifier_routes_by_actual_inputs(tmp_path: Path) -> None:
    """有三帧才路由图文，未来与其他会话的帧不读取。"""
    import hashlib
    import json

    from PIL import Image

    from experiments.round22_classify import classify

    class Encoder:
        def encode_text(self, texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 2))

        def encode(self, images: list, texts: list[str]) -> dict:
            return {"visual": np.ones((len(images), 2))}

    manifest = []
    for name, width in [("T_current", 2), ("TV_context", 12)]:
        path = tmp_path / (name + ".npz")
        np.savez(path, coef=np.zeros((3, width)), intercept=np.array([0, 1, 0]))
        manifest.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (tmp_path / "lock.json").write_text(json.dumps({"model_files": manifest}), encoding="utf8")
    setup = dict(conversation="c", speaker="a", start=0, end=1, text="周一")
    assert classify([setup], tmp_path, Encoder(), tmp_path)["head"] == "current"
    Image.new("RGB", (12, 12)).save(tmp_path / "img.png")
    final = dict(setup, start=2, end=3, text="周二", frames=["img.png"] * 3)
    future = dict(setup, start=9, end=10, frames=["missing"] * 3)
    other = dict(setup, conversation="elsewhere", frames=["missing"] * 3)
    result = classify([setup, future, other, final], tmp_path, Encoder(), tmp_path)
    assert (result["mode"], result["head"], result["label"]) == ("TV", "context", "neutral")
