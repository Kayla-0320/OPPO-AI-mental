"""同一段穿戴记录在多个可行情境下的个人基线对照。"""
from __future__ import annotations

from collections.abc import Iterable

from assessment.wearable_context import ACTIVITY_CONTEXTS, assess_wearable_trace
from shared import WearableCheckIn, WearableContextReview, WearableObservation

_ELEVATED = "sustained_elevation"
_ORDINARY = "no_sustained_elevation"


def review_activity_alternatives(
    opportunity: WearableCheckIn,
    observations: Iterable[WearableObservation],
    candidates: Iterable[str],
    *,
    review_requested: bool = False,
    confirmed_activity: str | None = None,
    known_by: float | None = None,
) -> WearableContextReview:
    """仅由情境解释改变结论时考虑提问；本人确认后按该条件重算。"""
    contexts = tuple(dict.fromkeys(candidates))
    if len(contexts) < 2 or any(context not in ACTIVITY_CONTEXTS for context in contexts):
        raise ValueError("情境比较需要至少两种可行情境")
    if confirmed_activity is not None and (
        confirmed_activity not in contexts or not review_requested
    ):
        raise ValueError("确认的情境须属于本次由本人打开的核对选项")

    observations = tuple(observations)
    comparisons = tuple(
        assess_wearable_trace(
            observations,
            user_id=opportunity.user_id,
            source_id=opportunity.source_id,
            provenance=opportunity.provenance,
            as_of=opportunity.as_of,
            assumed_activity=context,
            known_by=known_by,
        )
        for context in (contexts if confirmed_activity is None else (confirmed_activity,))
    )

    statuses = {trace.status for trace in comparisons}
    if confirmed_activity is not None:
        return WearableContextReview(comparisons[0].status, comparisons)
    if "insufficient_evidence" in statuses:
        return WearableContextReview("insufficient_evidence", comparisons)
    if len(statuses) == 1:
        return WearableContextReview(comparisons[0].status, comparisons)
    if statuses != {_ELEVATED, _ORDINARY}:
        raise ValueError("收到无法比较的穿戴状态")

    # 活动回答至多消除一个与决策有关的分歧。保留跳过出口。
    if (
        not review_requested
        or not opportunity.check_in_enabled
        or opportunity.quiet_now
        or opportunity.self_report == "wants_support"
    ):
        return WearableContextReview("context_changes_result", comparisons)
    return WearableContextReview(
        "context_changes_result",
        comparisons,
        question="回想一下，那段时间更接近哪个情境？",
        answer_options=contexts,
    )

