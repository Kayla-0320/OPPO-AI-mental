"""按活动情境回放个人心率基线，生成可供后续核对的时序参考。"""
from __future__ import annotations

from collections.abc import Iterable
from math import isfinite
from statistics import median

from shared import WearableObservation, WearableTrace

# 回放原型参数，基于分钟级样例。真机采样频率确认后再校准。
RECENT_WEARABLE_SECONDS = 5 * 60
_HISTORY_SECONDS = 30 * 24 * 60 * 60
_MAX_GAP_SECONDS = 90
_MIN_REFERENCE_WINDOWS = 6
_REFERENCE_WINDOW_SECONDS = 5 * 60
_MIN_CONSECUTIVE = 3
_MIN_DURATION_SECONDS = 120
# 家用回放接收范围，仅排除无效编码和明显错误的单位。
_MIN_INPUT_BPM = 20
_MAX_INPUT_BPM = 300
ACTIVITY_CONTEXTS = frozenset({"rest", "active", "recovery"})


def assess_wearable_trace(
    observations: Iterable[WearableObservation],
    *,
    user_id: str,
    source_id: str,
    provenance: str,
    as_of: float,
    match_activity: bool = True,
    assumed_activity: str | None = None,
    known_by: float | None = None,
) -> WearableTrace:
    """以 as_of 锚定观测窗口，以 known_by 限定当时可用的记录。"""
    if not isfinite(as_of) or not user_id or not source_id:
        raise ValueError("回放需要有效时点、用户和设备来源")
    knowledge_cutoff = as_of if known_by is None else known_by
    if not isfinite(knowledge_cutoff) or knowledge_cutoff < as_of:
        raise ValueError("证据获知截止时间不得早于观测窗口锚点")
    if provenance not in {"synthetic", "device"}:
        raise ValueError("来源类型须标为 synthetic 或 device")
    if assumed_activity is not None and (assumed_activity not in ACTIVITY_CONTEXTS or not match_activity):
        raise ValueError("假设情境须是受支持的活动类型，并使用同情境基线")

    by_time: dict[float, WearableObservation] = {}
    conflicts: set[float] = set()
    for sample in observations:
        if (
            sample.user_id != user_id
            or sample.source_id != source_id
            or sample.provenance != provenance
            or not isfinite(sample.observed_at)
            or not isfinite(sample.known_at)
            or not as_of - _HISTORY_SECONDS <= sample.observed_at <= as_of
            or not sample.observed_at <= sample.known_at <= knowledge_cutoff
        ):
            continue
        prior = by_time.get(sample.observed_at)
        if prior is not None and (
            prior.activity, prior.bpm, prior.worn, prior.quality_valid
        ) != (sample.activity, sample.bpm, sample.worn, sample.quality_valid):
            conflicts.add(sample.observed_at)
        by_time[sample.observed_at] = sample

    cutoff = as_of - RECENT_WEARABLE_SECONDS
    recent = sorted(t for t in by_time if t > cutoff)
    if not recent or as_of - recent[-1] > _MAX_GAP_SECONDS:
        return WearableTrace(provenance=provenance, reason="no_recent_sample")

    latest = by_time[recent[-1]]
    activity = assumed_activity or latest.activity
    if latest.observed_at in conflicts or not _recent_usable(latest, activity, match_activity, assumed_activity):
        return WearableTrace(provenance=provenance, reason="latest_sample_unavailable")

    # 每个历史五分钟窗口仅贡献一个中位数，避免高频上传主导个人参考。
    windows: dict[int, list[float]] = {}
    for timestamp, sample in by_time.items():
        if (
            timestamp <= cutoff
            and timestamp not in conflicts
            and (not match_activity or sample.activity == activity)
            and _usable(sample)
        ):
            windows.setdefault(int(timestamp // _REFERENCE_WINDOW_SECONDS), []).append(sample.bpm)

    reference = [median(values) for values in windows.values()]
    trace = WearableTrace(
        provenance=provenance, activity=activity, reference_windows=len(reference)
    )
    if len(reference) < _MIN_REFERENCE_WINDOWS:
        trace.reason = "insufficient_context_history"
        return trace

    center = median(reference)
    mad = median(abs(value - center) for value in reference)
    # 使用最小统计尺度，避免训练样本读数相同时产生无限倍偏离。
    scale = max(1.4826 * mad, 1.0)
    limit = center + 3 * scale
    trace.reference_bpm = round(center, 2)
    trace.latest_delta_bpm = round(latest.bpm - center, 2)

    next_time = latest.observed_at
    elevation_started_at = next_time
    for timestamp in reversed(recent):
        sample = by_time[timestamp]
        if (
            next_time - timestamp > _MAX_GAP_SECONDS
            or timestamp in conflicts
            or not _recent_usable(sample, activity, match_activity, assumed_activity)
        ):
            break
        trace.contiguous_samples += 1
        if trace.contiguous_samples == trace.consecutive_elevated + 1 and sample.bpm > limit:
            trace.consecutive_elevated += 1
            elevation_started_at = timestamp
        next_time = timestamp

    if (
        trace.contiguous_samples < _MIN_CONSECUTIVE
        or latest.observed_at - next_time < _MIN_DURATION_SECONDS
    ):
        trace.reason = "insufficient_contiguous_samples"
        return trace

    trace.status = (
        "sustained_elevation"
        if trace.consecutive_elevated >= _MIN_CONSECUTIVE
        and latest.observed_at - elevation_started_at >= _MIN_DURATION_SECONDS
        else "no_sustained_elevation"
    )
    trace.reason = None
    return trace


def _recent_usable(
    sample: WearableObservation, activity: str, match_activity: bool, assumed_activity: str | None
) -> bool:
    if assumed_activity is not None and sample.activity == "unknown":
        return _signal_usable(sample)
    return _usable(sample) and (not match_activity or sample.activity == activity)


def _usable(sample: WearableObservation) -> bool:
    return sample.activity in ACTIVITY_CONTEXTS and _signal_usable(sample)


def _signal_usable(sample: WearableObservation) -> bool:
    return (
        sample.worn is True
        and sample.quality_valid is True
        and isinstance(sample.bpm, (int, float))
        and not isinstance(sample.bpm, bool)
        and _MIN_INPUT_BPM <= sample.bpm <= _MAX_INPUT_BPM
    )
