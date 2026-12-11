"""回放同一人的两种场景和四种活动反馈。"""
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithm"))

from intervention.support_activity_ranking import rank_support_activities
from shared import SupportActivityFeedback, SupportActivityOption, SupportActivityRequest

_CATALOG = (
    SupportActivityOption("walk", "走一小段路", 8, ("school", "home")),
    SupportActivityOption("music", "听一首喜欢的歌", 4, ("school", "home")),
    SupportActivityOption("draw", "在纸上随手画一会儿", 10, ("home",)),
    SupportActivityOption("write", "写下一句此刻的感受", 3, ("school", "home")),
)
# 这些是用户主动选择的支持目标，与设备读数无关。
_GOALS = {"any": ("walk", "music", "draw", "write"), "unwind": ("music", "draw"), "express": ("write", "draw")}
_AS_OF = 1_800_000_000


def build_activity_replay(*, include_trials: bool = False, goal: str = "any") -> dict:
    """生成场景切换和一次本人更正后的排序，用于浏览器演示。"""
    observations = (
        ("home", "walk", "completed_helpful", 4),
        ("home", "walk", "unavailable", 1),
        ("home", "music", "completed_helpful", 1),
        ("home", "music", "completed_unhelpful", 1),
        ("school", "walk", "unavailable", 4),
        ("school", "music", "completed_helpful", 3),
    )
    history = [
        SupportActivityFeedback(
            "demo", "synthetic", f"prior-{context}-{activity}-{outcome}-{index}", activity, context,
            _AS_OF - 3600 - index * 600, _AS_OF - 3000 - index * 600, outcome,
        )
        for context, activity, outcome, count in observations for index in range(count)
    ]
    allowed = _GOALS[goal]
    excluded = tuple(option.activity_id for option in _CATALOG if option.activity_id not in allowed)
    result = {}
    for context, minutes, exploration in product(("home", "school"), (5, 12), (False, True)):
        request = SupportActivityRequest(
            "demo", "synthetic", context, _AS_OF, minutes,
            interests=allowed, excluded=excluded, allow_exploration=exploration,
        )
        key = f"{context}:{minutes}:{int(exploration)}"
        before = rank_support_activities(request, _CATALOG, history)
        featured = before.ranked[0].activity.activity_id
        after = {}
        completed = ("completed_unhelpful", "completed_helpful", "completed_unrated")
        for outcome in ("unavailable", "completed_unhelpful", "completed_helpful", "skipped"):
            feedback = SupportActivityFeedback(
                "demo", "synthetic", "this-attempt", featured, context, _AS_OF - 120, _AS_OF, outcome,
            )
            after[outcome] = asdict(rank_support_activities(request, _CATALOG, [*history, feedback]))
        entry = {"before": asdict(before), "after": after, "featured": featured}
        if include_trials and exploration:
            trials = {}
            for option in before.ranked:
                activity = option.activity.activity_id
                outcomes = {}
                for outcome, repeat in product(completed + ("unavailable", "skipped"), (None, True, False)):
                    if outcome not in completed and repeat is not None:
                        continue
                    feedback = SupportActivityFeedback(
                        "demo", "synthetic", "this-attempt", activity, context,
                        _AS_OF - 120, _AS_OF, outcome, wants_to_repeat=repeat,
                    )
                    answer = {None: "unset", True: "yes", False: "no"}[repeat]
                    outcomes[f"{outcome}:{answer}"] = asdict(
                        rank_support_activities(request, _CATALOG, [*history, feedback]),
                    )
                trials[activity] = outcomes
            entry["trials"] = trials
        result[key] = entry
    return result


def main() -> None:
    """输出合成来源标注、基础结果和各种反馈后的结果。"""
    print(json.dumps({"provenance": "synthetic", "cases": build_activity_replay()},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

