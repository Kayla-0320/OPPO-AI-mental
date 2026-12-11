"""使用相同询问预算按时间回放三种穿戴核对策略。"""
from collections import Counter
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from math import isfinite

from assessment.wearable_context import assess_wearable_trace
from intervention.wearable_check_in import evaluate_wearable_check_in
from shared import WearableReplayCase

_POLICIES = ("fixed_schedule", "pooled_personal_baseline", "contextual_check_in")
_LOCAL_TIMEZONE = timezone(timedelta(hours=8))


def benchmark_wearable_policies(
    cases: Iterable[WearableReplayCase], *, daily_budget: int = 1
) -> dict:
    """给每种策略独立计账，使用相同机会和中国标准时间的每日上限。"""
    if isinstance(daily_budget, bool) or not isinstance(daily_budget, int) or daily_budget < 1:
        raise ValueError("每人每日的询问预算须为正整数")

    ordered = sorted(cases, key=lambda case: (case.opportunity.as_of, _episode_key(case)))
    for case in ordered:
        if not isfinite(case.opportunity.as_of) or not all(_episode_key(case)):
            raise ValueError("回放样本需要有效时点和完整片段标识")
        if case.opportunity.provenance != "synthetic":
            raise ValueError("该工程对照只处理明确标注的合成样例")

    positives = {
        _episode_key(case)
        for case in ordered if _eligible(case) and case.worthwhile is True
    }
    policies: dict[str, dict] = {}
    for policy in _POLICIES:
        used: Counter[tuple[str, str]] = Counter()
        already_offered: set[tuple[str, str, str, str]] = set()
        hits: set[tuple[str, str, str, str]] = set()
        counts: Counter[str] = Counter()
        trace = []
        for case in ordered:
            opportunity = case.opportunity
            episode = _episode_key(case)
            day = datetime.fromtimestamp(opportunity.as_of, tz=_LOCAL_TIMEZONE).date().isoformat()
            bucket = (opportunity.user_id, day)
            if not _eligible(case):
                outcome = "user_control_or_self_requested"
            elif episode in already_offered:
                outcome = "duplicate_episode"
            else:
                candidate, reason = _candidate(policy, case)
                if not candidate:
                    outcome = reason
                elif used[bucket] >= daily_budget:
                    outcome = "budget_exhausted"
                else:
                    outcome = "offered"
                    used[bucket] += 1
                    already_offered.add(episode)
                    if case.worthwhile is True:
                        hits.add(episode)
                        counts["worthwhile"] += 1
                    elif case.worthwhile is False:
                        counts["unnecessary"] += 1
                    else:
                        counts["unrated"] += 1
            counts[outcome] += 1
            trace.append({
                "episode_id": opportunity.episode_id, "scenario": case.scenario,
                "user_id": opportunity.user_id, "day": day,
                "outcome": outcome, "label": case.worthwhile,
            })
        policies[policy] = {
            "offers": counts["offered"], "worthwhile": counts["worthwhile"],
            "unnecessary": counts["unnecessary"], "unrated": counts["unrated"],
            "missed_worthwhile_episodes": len(positives - hits),
            "budget_exhausted": counts["budget_exhausted"], "trace": trace,
        }
    return {
        "provenance": "synthetic", "timezone": "Asia/Shanghai (UTC+08:00)",
        "daily_budget_per_user": daily_budget, "opportunities": len(ordered),
        "eligible_worthwhile_episodes": len(positives), "policies": policies,
    }


def _eligible(case: WearableReplayCase) -> bool:
    opportunity = case.opportunity
    return (
        opportunity.check_in_enabled
        and not opportunity.quiet_now
        and not opportunity.user_reopened
        and opportunity.self_report != "wants_support"
    )


def _episode_key(case: WearableReplayCase) -> tuple[str, str, str, str]:
    opportunity = case.opportunity
    return opportunity.user_id, opportunity.source_id, opportunity.provenance, opportunity.episode_id


def _candidate(policy: str, case: WearableReplayCase) -> tuple[bool, str]:
    if policy == "fixed_schedule":
        return case.fixed_due, "outside_fixed_schedule"
    opportunity = case.opportunity
    if policy == "pooled_personal_baseline":
        trace = assess_wearable_trace(
            case.observations, user_id=opportunity.user_id, source_id=opportunity.source_id,
            provenance=opportunity.provenance, as_of=opportunity.as_of, match_activity=False,
        )
        return trace.status == "sustained_elevation", trace.status
    result = evaluate_wearable_check_in(opportunity, case.observations, case.feedback)
    return result.action == "offer_check_in", result.reason

