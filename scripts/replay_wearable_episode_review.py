"""用合成延迟同步与更正记录展示双时点回看。"""
from dataclasses import asdict, replace
from itertools import product
import json

if __package__:
    from .replay_wearable_context import _AS_OF, demo_cases
else:
    from replay_wearable_context import _AS_OF, demo_cases

from assessment.relationship_quality import compute_rqI
from intervention.wearable_check_in import evaluate_wearable_check_in
from assessment.wearable_episode_review import build_wearable_episode_review
from shared import WearableCheckIn, WearableEpisodeCorrection, WearableObservation

_IDENTITY = dict(user_id="demo", source_id="demo-watch", provenance="synthetic")
_EPISODE = "after-school-demo"
_SYNC_AT = _AS_OF + 120
_REVIEW_AT = _AS_OF + 300
_CONTEXTS = ("rest", "recovery")


def episode_observations() -> tuple[WearableObservation, ...]:
    """生成历史基线和原片段内晚到的三条穿戴记录。"""
    return tuple(
        replace(sample, activity="unknown", known_at=_SYNC_AT)
        if sample.observed_at > _AS_OF - 300 else sample
        for sample in demo_cases()["while_resting"]
    )


def build_episode_replay() -> dict:
    """生成同步前、同步后和本人确认后的四个只读回放状态。"""
    opportunity = WearableCheckIn(
        episode_id=_EPISODE, as_of=_AS_OF, self_report=None, rqi=None,
        check_in_enabled=True, **_IDENTITY
    )
    observations = episode_observations()
    states = {
        key: asdict(build_wearable_episode_review(
            opportunity, observations, _CONTEXTS, review_at=review_at,
            opened_by_user=True, review_authorized=True,
            correction=WearableEpisodeCorrection(
                episode_id=_EPISODE, activity=activity, confirmed_at=_REVIEW_AT, **_IDENTITY
            ) if activity else None,
        ))
        for key, review_at, activity in (
            ("before_sync", _AS_OF + 60, None), ("after_sync", _REVIEW_AT, None),
            ("confirm_rest", _REVIEW_AT, "rest"), ("confirm_recovery", _REVIEW_AT, "recovery"),
        )
    }
    return {"provenance": "synthetic", "states": states}


def build_episode_check_ins() -> dict:
    """以页面情境和本人自述调用原有核对策略，保持原观测窗口。"""
    moments = {
        "before_sync": (_AS_OF, None),
        "after_sync": (_SYNC_AT, None),
        "confirm_rest": (_SYNC_AT, "rest"),
        "confirm_recovery": (_SYNC_AT, "recovery"),
    }
    profiles = {
        "new": compute_rqI(1, 20, 0.1, 1, 1, 0, 0.3),
        "familiar": compute_rqI(20, 160, 0.5, 5, 8, 7, 0.8),
    }
    observations = episode_observations()
    result = {}
    for state, profile, report in product(moments, profiles, ("calm", "wants_support", "not_shared")):
        known_by, activity = moments[state]
        opportunity = WearableCheckIn(
            episode_id="after-school-demo", as_of=_AS_OF,
            self_report=None if report == "not_shared" else report, rqi=profiles[profile],
            check_in_enabled=True, **_IDENTITY,
        )
        result[f"{state}:{profile}:{report}"] = asdict(evaluate_wearable_check_in(
            opportunity, observations, observations_known_by=known_by, confirmed_activity=activity,
        ))
    return result


def main() -> None:
    """打印含合成来源标记的片段结果。"""
    print(json.dumps(build_episode_replay(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

