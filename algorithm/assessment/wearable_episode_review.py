"""并排计算原时点与当前已知信息下的同片段穿戴回看。"""
from __future__ import annotations

from collections.abc import Iterable
from math import isfinite

from assessment.wearable_context import RECENT_WEARABLE_SECONDS
from assessment.wearable_context_review import review_activity_alternatives
from shared import (
    WearableCheckIn,
    WearableEpisodeCorrection,
    WearableEpisodeReview,
    WearableObservation,
)


def build_wearable_episode_review(
    opportunity: WearableCheckIn,
    observations: Iterable[WearableObservation],
    candidates: Iterable[str],
    *,
    review_at: float,
    opened_by_user: bool,
    review_authorized: bool,
    correction: WearableEpisodeCorrection | None = None,
) -> WearableEpisodeReview:
    """用户主动授权回看时，以原决策时间为锚点重新核对证据。"""
    if not opened_by_user or not review_authorized:
        return WearableEpisodeReview("review_not_available")
    if (
        not isfinite(opportunity.as_of) or not isfinite(review_at)
        or review_at < opportunity.as_of or not opportunity.episode_id
    ):
        raise ValueError("回看需要有效的原时点、当前时点和片段")

    if correction is not None and (
        correction.episode_id != opportunity.episode_id
        or correction.user_id != opportunity.user_id
        or correction.source_id != opportunity.source_id
        or correction.provenance != opportunity.provenance
        or not opportunity.as_of < correction.confirmed_at <= review_at
    ):
        raise ValueError("本人更正需要归属当前片段，且已经在回看时获知")

    contexts = tuple(candidates)
    observations = tuple(observations)
    original = review_activity_alternatives(opportunity, observations, contexts)
    reconstructed = review_activity_alternatives(
        opportunity, observations, contexts, review_requested=True, known_by=review_at
    )
    confirmed = None
    if correction is not None:
        confirmed = review_activity_alternatives(
            opportunity, observations, contexts, review_requested=True,
            confirmed_activity=correction.activity, known_by=review_at
        )

    known_then: set[float] = set()
    late: set[float] = set()
    for sample in observations:
        if (
            sample.user_id == opportunity.user_id
            and sample.source_id == opportunity.source_id
            and sample.provenance == opportunity.provenance
            and opportunity.as_of - RECENT_WEARABLE_SECONDS < sample.observed_at <= opportunity.as_of
            and sample.observed_at <= sample.known_at <= review_at
        ):
            target = known_then if sample.known_at <= opportunity.as_of else late
            target.add(sample.observed_at)
    return WearableEpisodeReview(
        "review_ready", original, reconstructed, confirmed, len(late - known_then)
    )

