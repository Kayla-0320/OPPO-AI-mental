"""从真实离线决策代码生成可在普通浏览器打开的合成回放页。"""
from argparse import ArgumentParser
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

from replay_wearable_context import _AS_OF, demo_cases
from replay_wearable_context_review import build_context_replay
from replay_support_activity_ranking import _GOALS, build_activity_replay
from replay_wearable_episode_review import build_episode_check_ins, build_episode_replay

from assessment.relationship_quality import compute_rqI
from assessment.wearable_context import assess_wearable_trace
from intervention.wearable_check_in import evaluate_wearable_check_in
from shared import WearableCheckIn, WearableCheckInFeedback

_ROOT = Path(__file__).resolve().parents[1]
_IDENTITY = dict(user_id="demo", source_id="demo-watch", provenance="synthetic")


def build_replay_data() -> dict:
    """按页面预设逐一调用现有算法，页面只负责展示结果。"""
    decisions = {}
    traces = {}
    levels = {
        "new": compute_rqI(1, 20, 0.1, 1, 1, 0, 0.3),
        "familiar": compute_rqI(20, 160, 0.5, 5, 8, 7, 0.8),
    }
    prior_corrections = [
        WearableCheckInFeedback(
            episode_id=f"previous-{i}", activity="rest",
            known_at=_AS_OF - (i + 1) * 3600, kind="corrected_context", **_IDENTITY
        )
        for i in range(3)
    ]
    selections = ("fresh", "offered", "corrected", "deferred", "resumed", "resumed_receipt", "dismissed", "confirmed")
    for scenario, observations in demo_cases().items():
        trace = assess_wearable_trace(observations, as_of=_AS_OF, **_IDENTITY)
        traces[scenario] = {
            "trace": asdict(trace),
            "samples": [sample.bpm for sample in observations if sample.observed_at > _AS_OF - 300],
        }
        flags = (False, True)
        for level, quiet, history, enabled, selection in product(levels, flags, flags, flags, selections):
            opportunity = WearableCheckIn(
                episode_id=scenario, as_of=_AS_OF, self_report="calm", rqi=levels[level],
                check_in_enabled=enabled, quiet_now=quiet, user_reopened=selection in {"resumed", "resumed_receipt"},
                **_IDENTITY,
            )
            feedback = list(prior_corrections) if history else []
            current_kinds = {
                "offered": ("offered",), "corrected": ("offered", "corrected_context"),
                "deferred": ("offered", "deferred"), "resumed": ("offered", "deferred"),
                "resumed_receipt": ("offered", "deferred", "resumed"),
                "dismissed": ("offered", "dismissed"), "confirmed": ("offered", "confirmed_relevant"),
            }
            feedback.extend(
                WearableCheckInFeedback(
                    episode_id=scenario, activity=trace.activity or "unknown",
                    known_at=_AS_OF, kind=kind, **_IDENTITY
                )
                for kind in current_kinds.get(selection, ())
            )
            key = ":".join((scenario, level, str(int(quiet)), str(int(history)), str(int(enabled)), selection))
            decisions[key] = asdict(evaluate_wearable_check_in(opportunity, observations, feedback))
    return {
        "traces": traces, "decisions": decisions, "rqi": levels,
        "context_reviews": build_context_replay(),
        "activity_rankings": build_activity_replay(),
        "episode_review": build_episode_replay(),
    }


def main() -> None:
    """生成无需后端服务的 HTML 回放。"""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_ROOT / "output" / "wearable-check-in-demo.html")
    parser.add_argument("--flow-data", type=Path, help="为正式回看页面导出合成数据")
    args = parser.parse_args()
    if args.flow_data:
        args.flow_data.parent.mkdir(parents=True, exist_ok=True)
        args.flow_data.write_text(json.dumps({
            "episode_review": build_episode_replay(),
            "episode_check_ins": build_episode_check_ins(),
            "sleep_demo": {"provenance": "synthetic", "duration_minutes": 430},
            "activity_rankings": {
                goal: {
                    key: value["before"]["ranked"]
                    for key, value in build_activity_replay(goal=goal).items()
                    if key.endswith(":1")
                }
                for goal in _GOALS
            },
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return
    template = (_ROOT / "scripts" / "lib" / "wearable_check_in_demo.html").read_text(encoding="utf-8")
    data = json.dumps(build_replay_data(), ensure_ascii=False).replace("<", "\\u003c")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace("__REPLAY_DATA__", data, 1), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()

