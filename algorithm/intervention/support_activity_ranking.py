"""按同情境反馈分别估计活动完成机会及完成后的主观帮助。"""
from collections import Counter
from collections.abc import Iterable
from math import isfinite

from shared import (
    SupportActivityEstimate,
    SupportActivityFeedback,
    SupportActivityOption,
    SupportActivityRanking,
    SupportActivityRequest,
)

_COMPLETED = {"completed_helpful", "completed_unhelpful", "completed_unrated"}
_RATED = {"completed_helpful", "completed_unhelpful"}
_OUTCOMES = _COMPLETED | {"unavailable", "skipped"}
_PROVENANCE = {"synthetic", "self_report"}


def rank_support_activities(
    request: SupportActivityRequest,
    activities: Iterable[SupportActivityOption],
    feedback: Iterable[SupportActivityFeedback] = (),
) -> SupportActivityRanking:
    """按可用条件过滤后，以两个经平滑的体验估计排序候选活动。"""
    if (
        not request.user_id or not request.context or not isfinite(request.as_of)
        or request.provenance not in _PROVENANCE
        or type(request.minutes_available) is not int or request.minutes_available < 0
    ):
        raise ValueError("活动排序需要有效用户、来源、情境、回放时点和分钟数")

    options = tuple(activities)
    ids = {option.activity_id for option in options}
    if len(ids) != len(options) or any(
        not option.activity_id or not option.title
        or type(option.minimum_minutes) is not int or option.minimum_minutes < 1
        or not option.contexts
        for option in options
    ):
        raise ValueError("活动编号必须唯一，且每个活动都需要可用场地与时长条件")

    counts: dict[str, Counter[str]] = {}
    willingness: dict[str, Counter[bool]] = {}
    for item in _latest_known_feedback(request, feedback):
        if item.context == request.context:
            counts.setdefault(item.activity_id, Counter())[item.outcome] += 1
            if item.outcome in _COMPLETED and type(item.wants_to_repeat) is bool:
                willingness.setdefault(item.activity_id, Counter())[item.wants_to_repeat] += 1

    preferred = set(request.interests)
    excluded = set(request.excluded)
    estimates = []
    for option in options:
        if (
            option.activity_id in excluded
            or request.context not in option.contexts
            or option.minimum_minutes > request.minutes_available
        ):
            continue
        outcomes = counts.get(option.activity_id, Counter())
        completed = sum(outcomes[kind] for kind in _COMPLETED)
        feasible_count = completed + outcomes["unavailable"]
        helpful_count = sum(outcomes[kind] for kind in _RATED)
        feasibility = (1 + completed) / (2 + feasible_count)
        helpfulness = (1 + outcomes["completed_helpful"]) / (2 + helpful_count)
        repeat = willingness.get(option.activity_id, Counter())
        repeat_count = repeat[True] + repeat[False]
        repeat_score = (1 + repeat[True]) / (2 + repeat_count) if repeat_count else None
        estimates.append(SupportActivityEstimate(
            option, feasibility, helpfulness, feasibility * helpfulness, feasible_count, helpful_count,
            repeat_score, repeat_count,
        ))

    estimates.sort(key=lambda item: (
        -item.joint_score, item.activity.activity_id not in preferred,
        item.activity.minimum_minutes, item.activity.activity_id,
    ))

    exploration_id = None
    interest_id = None
    if request.allow_exploration:
        # 未回答按中立处理。意愿只改变本人打开的兴趣建议，保留原来的帮助排序。
        interest = max(
            (item for item in estimates if item.willingness_to_repeat is None or item.willingness_to_repeat >= 0.5),
            key=lambda item: item.willingness_to_repeat or 0.5,
            default=None,
        )
        if interest is not None:
            interest_id = interest.activity.activity_id
        candidates = [
            item for item in estimates[1:]
            if item.activity.activity_id in preferred
            and item.helpfulness_count == 0
            and item.feasibility >= 0.5
            and (item.willingness_to_repeat is None or item.willingness_to_repeat >= 0.5)
        ]
        if candidates:
            exploration_id = candidates[0].activity.activity_id
    return SupportActivityRanking(tuple(estimates), exploration_id, interest_id)


def _latest_known_feedback(
    request: SupportActivityRequest, feedback: Iterable[SupportActivityFeedback]
) -> Iterable[SupportActivityFeedback]:
    latest: dict[str, SupportActivityFeedback] = {}
    conflicting: set[str] = set()
    for item in feedback:
        if (
            item.user_id != request.user_id or item.provenance != request.provenance
            or not item.attempt_id or not item.activity_id or not item.context
            or not isfinite(item.offered_at) or not isfinite(item.known_at)
            or not item.offered_at <= item.known_at <= request.as_of
            or item.outcome not in _OUTCOMES
        ):
            continue
        previous = latest.get(item.attempt_id)
        if previous is None or item.known_at > previous.known_at:
            latest[item.attempt_id] = item
            conflicting.discard(item.attempt_id)
        elif item.known_at == previous.known_at and item != previous:
            conflicting.add(item.attempt_id)
    return (item for key, item in latest.items() if key not in conflicting)

