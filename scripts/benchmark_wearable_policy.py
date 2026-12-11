"""复跑固定时段、个人阈值和情境核对三种策略。"""
from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithm"))

from assessment.wearable_policy_benchmark import benchmark_wearable_policies
from shared import WearableCheckIn, WearableObservation, WearableReplayCase

_START = datetime(2026, 11, 1, 16, tzinfo=timezone(timedelta(hours=8)))
_LABELS = {
    "fixed_schedule": "固定时段",
    "pooled_personal_baseline": "不分活动的个人阈值",
    "contextual_check_in": "活动基线＋MIS 核对",
}


def synthetic_cases() -> list[WearableReplayCase]:
    """预设模拟核对结果，包含有帮助、误打扰、缺失和用户控制场景。"""
    specs = (
        # 每条：本地第几天、距 16:00 分钟数、活动、末三次心率、模拟事后反馈、备注
        (0, 0, "recovery", (105, 106, 104), False, "运动后，活动已解释变化"),
        (0, 25, "rest", (104, 106, 105), True, "静坐排练后愿意核对"),
        (0, 75, "rest", (104, 106, 105), True, "同日第二个愿意核对的情境"),
        (1, 0, "rest", (74, 76, 75), False, "平常的放学时段"),
        (1, 35, "rest", (105, 105, 104), True, "考试前紧张，事后确认愿意聊"),
        (2, 0, "rest", (105, 104, 106), False, "本人当天并不需要核对，原因未被系统区分"),
        (2, 20, "rest", (106, 105, 104), True, "本人想被询问，但当时未自评"),
        (3, 0, "rest", (76, 74, 75), True, "本人想被询问但身体读数没有明显变化"),
        (3, 50, "rest", (105, 104, 106), True, "本人愿意核对，但处在安静时段"),
        (4, 0, "rest", (107, 106, 105), None, "设备不可用，事后反馈缺失"),
        (4, 50, "rest", (104, 106, 105), True, "同步迟到，决策时尚不可用"),
        (5, 0, "rest", (77, 74, 75), False, "本人已关闭主动核对"),
        (5, 40, "rest", (107, 106, 105), True, "本人直接发起求助"),
    )
    user = "engineered-demo-01"
    source = "synthetic-wearable"
    history_values = (
        [("rest", 74 + i % 3) for i in range(15)] +
        [("recovery", 104 + i % 3) for i in range(7)]
    )
    initial_time = _START.timestamp()
    timeline = [
        WearableObservation(user, source, "synthetic", initial_time - 3600 - j * 600,
                            initial_time - 3600 - j * 600, state, value, True)
        for j, (state, value) in enumerate(history_values)
    ]
    events = []
    for index, (day, minutes, activity, bpm, label, explanation) in enumerate(specs):
        now = (_START + timedelta(days=day, minutes=minutes)).timestamp()
        timeline.extend(
            WearableObservation(
                user, source, "synthetic", now + offset, now + 120 if index == 10 else now + offset,
                activity, value, worn=index != 9
            )
            for offset, value in zip((-130, -70, -10), bpm)
        )
        report = None if index == 6 else "wants_support" if index == 12 else "calm"
        opportunity = WearableCheckIn(
            f"case-{index+1:02d}", user, source, "synthetic", now, report, 0.65,
            check_in_enabled=index != 11, quiet_now=index == 8,
        )
        events.append((opportunity, explanation, minutes == 0, label))
    observations = tuple(timeline)
    return [
        WearableReplayCase(opportunity, observations, explanation, fixed_due, label)
        for opportunity, explanation, fixed_due, label in events
    ]


def _markdown(report: dict) -> str:
    lines = [
        "# 隐变量同预算策略回放", "",
        "本报告使用人为构造的工程样例。事后标签用于计数，不参与策略决策。结论限于回放行为。", "",
        f"同一批 {report['opportunities']} 个机会，三种策略均最多每人每天询问 "
        f"{report['daily_budget_per_user']} 次。日期按北京时间计算。同一用户的所有机会共享固定观测时间线，只读取决策时已到达的数据。"
        "安静时段、关闭主动询问和本人已经求助的机会不进入主动询问比较。", "",
        "| 策略 | 询问 | 有帮助 | 无需询问 | 无反馈 | 漏掉的有帮助片段 | 达到预算后未询问 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for policy, stats in report["policies"].items():
        lines.append(
            f"| {_LABELS[policy]} | {stats['offers']} | {stats['worthwhile']} | {stats['unnecessary']}"
            f" | {stats['unrated']} | {stats['missed_worthwhile_episodes']} | {stats['budget_exhausted']} |"
        )
    lines += [
        "", "## 需要继续验证的情境", "",
        "- 本人觉得询问有帮助时，也可能没有明显身体变化，或当时还未填写自评。",
        "- 同一个静坐偏离可能无关情绪支持，回放保留这类询问来暴露误打扰。",
        "- 设备同步迟到时，回放只使用当时确实能取得的信息。",
        "- RQI 调整的问法需另用用户评价比较。本表只统计是否询问。", "",
    ]
    return "\n".join(lines)


def main() -> None:
    """生成统计报告和逐片段审计记录。"""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--daily-budget", type=int, default=1)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    report = benchmark_wearable_policies(synthetic_cases(), daily_budget=args.daily_budget)
    markdown = _markdown(report)
    print(markdown)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "wearable-policy-benchmark.md").write_text(markdown, encoding="utf-8")
        (args.output_dir / "wearable-policy-benchmark.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()

