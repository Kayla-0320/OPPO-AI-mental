"""回归检查逐日因果边界与历史分类路由。"""

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.round22_days import windows
from experiments.round23_forecast import COMMON, asof_features
from experiments.round23_forecast_adaptive import adaptive
from experiments.round23_fusion import Fusion
from experiments.round23_state_space import values


def source() -> pd.DataFrame:
    """构建包含缺测和大变化的一人序列。"""
    return pd.DataFrame(
        {
            "id": "fixture",
            "day": [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14],
            "value": [0.24, 0.41, 0.29, 0.70, 0.28, 0.65, 0.61, 0.1, 0.1, 0.05, 1.0, 0.8, 0.1],
            "ctx": [0.52] * 13,
        }
    )


@pytest.mark.parametrize("horizon", [1, 3, 7])
def test_latest_features_equal_offline_features(horizon: int) -> None:
    raw = source()
    past = raw.loc[raw.day <= 6]
    live = asof_features(past, horizon, latest=True)
    offline = asof_features(raw, horizon).query("day == 6")
    assert len(live) == len(offline) == 1
    np.testing.assert_allclose(live[COMMON], offline[COMMON], atol=1e-12)


def test_adaptive_weights_ignore_unresolved_labels() -> None:
    frame = pd.DataFrame(
        {"id": "fixture", "day": range(1, 9), "y": [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}
    )
    arm = np.column_stack([np.linspace(0.7, 0.8, 8), np.linspace(0.2, 0.3, 8)])
    baseline = adaptive(frame, 3, arm, np.array([0.5, 0.5]))
    frame.loc[frame.day >= 3, "y"] = 0.0
    changed = adaptive(frame, 3, arm, np.array([0.5, 0.5]))
    np.testing.assert_allclose(baseline[:5], changed[:5])
    assert (baseline[5:] != changed[5:]).any()


def test_state_filter_cannot_observe_future() -> None:
    raw = source()
    rows = windows(raw, 1)
    earlier = rows.query("day <= 6").reset_index(drop=True)
    config = np.array([[0.09, 0.42, 0.82, 0.2]])
    entire = values(raw, rows, 1, config)[: len(earlier)]
    prefix = values(raw.query("day <= 6"), earlier, 1, config)
    np.testing.assert_allclose(entire, prefix)


def test_fusion_accepts_missing_all_video_inputs() -> None:
    model = Fusion([4, 3]).eval()
    with torch.inference_mode():
        actual = model((torch.ones((2, 3, 4)), torch.zeros((2, 3, 3))))
    assert actual.shape == (2, 3) and torch.isfinite(actual).all()
