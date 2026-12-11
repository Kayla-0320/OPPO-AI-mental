"""可回放的穿戴核对决策，将解释反馈与询问时机分别处理。"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from math import isfinite

from assessment.multimodal_incongruence import wearable_self_report_evidence
from assessment.relationship_quality import rqi_to_relationship_depth
from assessment.wearable_context import assess_wearable_trace
from shared import (
    WearableCheckIn,
    WearableCheckInDecision,
    WearableCheckInFeedback,
    WearableObservation,
)

_FEEDBACK_LOOKBACK_SECONDS = 30 * 24 * 60 * 60
_EXPLANATION_KINDS = {"confirmed_relevant", "corrected_context"}
_TIMING_KINDS = {"offered", "deferred", "resumed", "dismissed"}


def evaluate_wearable_check_in(
    opportunity: WearableCheckIn,
    observations: Iterable[WearableObservation],
    feedback: Iterable[WearableCheckInFeedback] = (),
    *,
    observations_known_by: float | None = None,
    confirmed_activity: str | None = None,
) -> WearableCheckInDecision:
    """结合活动基线、自评和 RQI，生成可解释的候选交互。"""
    if not opportunity.episode_id:
        raise ValueError("核对机会需要稳定的片段编号")
    if opportunity.self_report == "wants_support":
        return WearableCheckInDecision("user_led_support", "explicit_self_report", "support_requested")
    if not opportunity.check_in_enabled:
        return WearableCheckInDecision("stay_silent", "check_in_disabled", "not_evaluated")
    if opportunity.quiet_now:
        return WearableCheckInDecision("stay_silent", "quiet_period", "not_evaluated")

    trace = assess_wearable_trace(
        observations,
        user_id=opportunity.user_id,
        source_id=opportunity.source_id,
        provenance=opportunity.provenance,
        as_of=opportunity.as_of,
        known_by=observations_known_by,
        assumed_activity=confirmed_activity,
    )
    evidence = wearable_self_report_evidence(trace, opportunity.self_report)
    scoped = _known_feedback(opportunity, feedback)
    current = [item for item in scoped if item.episode_id == opportunity.episode_id]
    if any(item.kind == "dismissed" for item in current):
        return WearableCheckInDecision("stay_silent", "dismissed_for_episode", evidence)
    if any(item.kind in _EXPLANATION_KINDS for item in current):
        return WearableCheckInDecision("stay_silent", "already_answered", evidence)
    deferrals = [item for item in current if item.kind == "deferred"]
    if deferrals:
        latest = max(item.known_at for item in deferrals)
        if any(item.kind == "resumed" and item.known_at >= latest for item in current):
            return WearableCheckInDecision("stay_silent", "already_presented", evidence)
        if not opportunity.user_reopened or any(
            item.known_at == latest
            and item.resume_at is not None
            and item.resume_at > opportunity.as_of
            for item in deferrals
        ):
            return WearableCheckInDecision("defer", "wait_for_user_to_resume", evidence)
    elif any(item.kind == "offered" for item in current):
        return WearableCheckInDecision("stay_silent", "already_presented", evidence)

    if evidence != "clarification_candidate":
        if deferrals:
            return WearableCheckInDecision(
                "resume_check_in", "user_resumed_without_fresh_signal", evidence,
                question="你想说说之前留到现在的事吗？也可以先跳过。",
            )
        return WearableCheckInDecision("stay_silent", evidence, evidence)

    count, relevance = _context_relevance(opportunity.episode_id, trace.activity, scoped)
    if not deferrals and count >= 3 and relevance is not None and relevance <= 0.25:
        return WearableCheckInDecision(
            "stay_silent", "repeated_context_corrections", evidence, count, relevance
        )

    rqi = opportunity.rqi
    stage = rqi_to_relationship_depth(rqi) if rqi is not None and isfinite(rqi) and 0 <= rqi <= 1 else None
    question = (
        "你想聊聊刚才发生了什么，还是先放一放？"
        if stage in {"熟悉期", "信任期"}
        else "现在想做一次简短的状态确认吗？也可以跳过。"
    )
    return WearableCheckInDecision(
        "resume_check_in" if deferrals else "offer_check_in",
        "compare_with_self_report", evidence, count, relevance, stage, question
    )


def _known_feedback(
    opportunity: WearableCheckIn,
    feedback: Iterable[WearableCheckInFeedback],
) -> set[WearableCheckInFeedback]:
    return {
        item for item in feedback
        if item.user_id == opportunity.user_id
        and item.source_id == opportunity.source_id
        and item.provenance == opportunity.provenance
        and bool(item.episode_id)
        and isfinite(item.known_at)
        and item.known_at <= opportunity.as_of
        and (
            item.episode_id == opportunity.episode_id
            or item.known_at >= opportunity.as_of - _FEEDBACK_LOOKBACK_SECONDS
        )
        and item.kind in _EXPLANATION_KINDS | _TIMING_KINDS
        and (
            item.resume_at is None
            or (isfinite(item.resume_at) and item.resume_at >= item.known_at)
        )
    }


def _context_relevance(
    current_id: str,
    activity: str | None,
    feedback: set[WearableCheckInFeedback],
) -> tuple[int, float | None]:
    # 每个已结束片段只贡献一次最近的解释反馈。冲突修订不进入统计。
    by_episode: dict[str, list[WearableCheckInFeedback]] = defaultdict(list)
    for item in feedback:
        if item.episode_id != current_id and item.kind in _EXPLANATION_KINDS:
            by_episode[item.episode_id].append(item)

    votes: list[str] = []
    for items in by_episode.values():
        latest_at = max(item.known_at for item in items)
        latest = {(item.activity, item.kind) for item in items if item.known_at == latest_at}
        if len(latest) == 1:
            context, kind = latest.pop()
            if context == activity:
                votes.append(kind)
    count = len(votes)
    # Beta(1,1) 平滑，用于回放策略验证，不表示模型或情绪判断置信度。
    relevance = (1 + votes.count("confirmed_relevant")) / (2 + count) if count else None
    return count, relevance

