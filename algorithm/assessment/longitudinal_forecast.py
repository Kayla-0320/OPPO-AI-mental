"""按实际时间间隔构造多跨度自评预测；模型与自评目标通过显式量表契约隔离。"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any
import numpy as np


def ema(history: list[float] | np.ndarray, alpha: float = .4) -> float:
    """只消费过去观测的指数平滑参考。"""
    h = np.asarray(history, dtype=float)
    if not len(h) or not np.isfinite(h).all() or np.any((h < 0) | (h > 1)):
        raise ValueError("自评须为理论边界归一化的有限0至1值")
    result = float(h[0])
    for value in h[1:]:
        result = (1 - alpha) * result + alpha * value
    return result


def daily_features(days: list[int], history: list[float]) -> np.ndarray:
    """个人中心、波动、趋势和缺测只由截止前的观测计算。"""
    h = np.asarray(history, dtype=float); d = np.asarray(days, dtype=float)
    ema(h)
    if len(h) < 3 or len(h) != len(d) or not np.isfinite(d).all() or np.any(np.diff(d) <= 0):
        raise ValueError("至少三日递增观测")
    result = [h[-1], ema(h), np.mean(h), np.median(h), np.std(h), min(len(h), 56) / 56,
              (d[-1] - d[0]) / 56, np.max(np.diff(d)) / 7]
    for n in (3, 7, 14, 28):
        mask = d > d[-1] - n
        v, t = h[mask], d[mask] - d[-1]
        slope = float(np.polyfit(t, v, 1)[0]) if len(v) > 1 else 0.
        result.extend([v.mean(), v.std(), slope, len(v) / n])
    return np.asarray(result, dtype=np.float64)


def daily_windows(frame: Any, horizon: int, lookback: int = 28) -> list[dict[str, Any]]:
    """预测精确的未来研究日，缺失目标不补造；大空档后重新暖启动。"""
    if horizon not in {1, 3, 7} or lookback not in {14, 28, 56}:
        raise ValueError("不支持的跨度或历史长度")
    if not {"person", "day", "value"} <= set(frame.columns) or frame.duplicated(["person", "day"]).any():
        raise ValueError("自评人日重复或缺少字段")
    result = []
    for person, group in frame.groupby("person", sort=True):
        values = {int(r.day): float(r.value) for r in group.itertuples()}
        for origin in sorted(values):
            days = [d for d in sorted(values) if origin - lookback < d <= origin]
            breaks = [i for i in range(1, len(days)) if days[i] - days[i - 1] > 3]
            if breaks:
                days = days[breaks[-1]:]
            if len(days) < 3 or origin + horizon not in values:
                continue
            history = [values[d] for d in days]
            result.append({"person": str(person), "origin": origin, "target_day": origin + horizon,
                           "history_days": days, "history": history,
                           "x": daily_features(days, history).tolist(), "y": values[origin + horizon]})
    return result


class MultiHorizonForecast:
    """加载无pickle的锁定线性残差模型，保留EMA回退和验证范围。"""

    def __init__(self, folder: str | Path) -> None:
        folder = Path(folder)
        self.meta = json.loads((folder / "manifest.json").read_text("utf-8"))
        if self.meta.get("schema") != "longitudinal_forecast.v1":
            raise ValueError("未知时序工件")
        weights = folder / "weights.npz"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != self.meta["weights_sha256"]:
            raise ValueError("时序权重摘要不匹配")
        with np.load(weights, allow_pickle=False) as data:
            self.weights = {k: data[k] for k in data.files}
        if any(not np.isfinite(x).all() for x in self.weights.values()):
            raise ValueError("时序权重非有限")

    def predict(self, days: list[int], values: list[float], horizon: int,
                source_schema: str) -> dict[str, Any]:
        """明确目标与尺度，禁止把识别概率冒充自评或暗称项目已验证。"""
        if source_schema not in self.meta["source_schemas"]:
            raise ValueError("未知自评来源契约")
        if str(horizon) not in self.meta["horizons"]:
            raise ValueError("未验证的预测跨度")
        if any(type(d) is not int for d in days) or len(days) > 512:
            raise ValueError("研究日须为有界整数序列")
        x = daily_features(days, values)
        cfg = self.meta["horizons"][str(horizon)]
        keep = [i for i, d in enumerate(days) if days[-1] - cfg["lookback"] < d <= days[-1]]
        history = [values[i] for i in keep]; dates = [days[i] for i in keep]
        breaks=[i for i in range(1,len(dates)) if dates[i]-dates[i-1]>3]
        if breaks:
            history=history[breaks[-1]:];dates=dates[breaks[-1]:]
        x = daily_features(dates, history)
        prediction = ema(history)
        if cfg["kind"] == "residual_ridge":
            prefix = f"h{horizon}_"
            z = (x - self.weights[prefix + "mean"]) / self.weights[prefix + "scale"]
            prediction += float(z @ self.weights[prefix + "coef"] + self.weights[prefix + "intercept"])
        prediction = float(np.clip(prediction, 0, 1))
        radius = cfg.get("empirical_radius") if source_schema!='project:mood:1_10' else None
        return {"prediction": prediction, "horizon_research_days": horizon, "target_day": days[-1] + horizon,
                "source_schema": source_schema, "method": cfg["kind"],
                "interval": [max(0., prediction-radius), min(1., prediction+radius)] if radius is not None else None,
                "interval_status": "development_empirical_not_individual_guarantee" if radius is not None else "not_calibrated_for_project",
                "validated_for_project": False, "paired_memory_effect_validated": False}
