"""用同一批合成片段对照三种回看方式，不接触用户记录。"""
from dataclasses import replace
import json

if __package__:
    from .replay_wearable_episode_review import _AS_OF, _CONTEXTS, _EPISODE, _IDENTITY, _REVIEW_AT, episode_observations
else:
    from replay_wearable_episode_review import _AS_OF, _CONTEXTS, _EPISODE, _IDENTITY, _REVIEW_AT, episode_observations

from assessment.wearable_episode_review import build_wearable_episode_review
from shared import WearableCheckIn, WearableEpisodeCorrection


def run_comparison() -> dict:
    """逐场景记录原时点、复盘时点及当事人确认后的输出。"""
    samples = episode_observations()
    histories = tuple(s for s in samples if s.known_at <= _AS_OF)
    recent = tuple(s for s in samples if s.known_at > _AS_OF)
    scenarios = (
        ("同步及时", histories + tuple(replace(s, known_at=_AS_OF) for s in recent), "rest", True),
        ("延迟同步后确认静坐", samples, "rest", True),
        ("延迟同步后确认运动恢复", samples, "recovery", True),
        ("延迟同步且本人未确认", samples, None, True),
        ("回看时仍未同步", histories + tuple(replace(s, known_at=_REVIEW_AT + 1) for s in recent), None, True),
        ("延迟同步但读数无效", histories + tuple(replace(s, quality_valid=False) for s in recent), None, True),
        ("本人未授权", samples, None, False),
    )
    opportunity = WearableCheckIn(_EPISODE, as_of=_AS_OF, self_report=None, rqi=None,
                                  check_in_enabled=True, **_IDENTITY)
    rows = []
    for scenario, observations, context, permitted in scenarios:
        decision = build_wearable_episode_review(
            opportunity, observations, _CONTEXTS, review_at=_REVIEW_AT, opened_by_user=True,
            review_authorized=permitted,
            correction=WearableEpisodeCorrection(
                _EPISODE, activity=context, confirmed_at=_REVIEW_AT, **_IDENTITY
            ) if context else None,
        )
        orig = decision.original
        late = decision.reconstructed
        rows.append({
            "scenario": scenario,
            "original": orig.status if orig else decision.status,
            "later_evidence": late.status if late else decision.status,
            "confirmed": decision.confirmed.status if decision.confirmed else None,
        })
    return {
        "provenance": "synthetic",
        "cases": rows,
        "late_cases_reopened_with_usable_evidence": sum(
            row["original"] == "insufficient_evidence" and row["later_evidence"] == "context_changes_result"
            for row in rows
        ),
        "late_cases_resolved_by_user": sum(
            row["original"] == "insufficient_evidence" and row["confirmed"] is not None for row in rows
        ),
    }


def main() -> None:
    """打印工程对照；不将这些用例当作真实试用。"""
    print(json.dumps(run_comparison(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

