"""输出同一段读数在不同活动情境下的反事实对照。"""
from dataclasses import asdict, replace
import json

if __package__:
    from .replay_wearable_context import _AS_OF, demo_cases
else:
    from replay_wearable_context import _AS_OF, demo_cases

from assessment.wearable_context_review import review_activity_alternatives
from shared import WearableCheckIn

_CANDIDATES = ("rest", "recovery")


def build_context_replay() -> dict:
    """生成四类合成样例及各个本人答案对应的重算结果。"""
    baseline = tuple(s for s in demo_cases()["while_resting"] if s.observed_at <= _AS_OF - 300)
    recent = tuple(s for s in demo_cases()["while_resting"] if s.observed_at > _AS_OF - 300)
    examples = {
        "flips": (baseline, (106, 105, 104)),
        "stable_ordinary": (baseline, (75, 74, 76)),
        "stable_elevated": (baseline, (130, 131, 132)),
        "missing_reference": (
            tuple(sample for sample in baseline if sample.activity != "recovery"), (106, 105, 104)
        ),
    }
    opportunity = WearableCheckIn(
        "context-demo", "demo", "demo-watch", "synthetic", _AS_OF, "calm", None, check_in_enabled=True
    )
    result = {}
    for name, (history, values) in examples.items():
        samples = history + tuple(
            replace(sample, activity="unknown", bpm=bpm) for sample, bpm in zip(recent, values)
        )
        review = review_activity_alternatives(opportunity, samples, _CANDIDATES, review_requested=True)
        result[name] = {
            "samples": values, "review": asdict(review),
            "after_answer": {
                context: asdict(review_activity_alternatives(
                    opportunity, samples, _CANDIDATES, review_requested=True, confirmed_activity=context
                ))
                for context in review.answer_options
            },
        }
    return result


def main() -> None:
    """输出带合成来源标记的情境对照 JSON。"""
    print(json.dumps({"provenance": "synthetic", "cases": build_context_replay()},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

