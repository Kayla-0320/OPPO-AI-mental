"""保护回放的时间边界、对照预算和标签独立性。"""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import unittest

from assessment.wearable_policy_benchmark import benchmark_wearable_policies
from scripts.benchmark_wearable_policy import synthetic_cases


class WearablePolicyBenchmarkTests(unittest.TestCase):
    def test_labels_do_not_control_decisions(self) -> None:
        cases = synthetic_cases()
        original = benchmark_wearable_policies(cases)
        reversed_labels = benchmark_wearable_policies(
            replace(case, worthwhile=not case.worthwhile) for case in cases
        )
        for name, policy in original["policies"].items():
            outcomes = [item["outcome"] for item in policy["trace"]]
            self.assertEqual(outcomes, [item["outcome"] for item in reversed_labels["policies"][name]["trace"]])
        self.assertEqual(original["provenance"], "synthetic")

    def test_budget_is_per_user_and_local_day_with_episode_dedup(self) -> None:
        local_zone = timezone(timedelta(hours=8))
        before = datetime(2026, 11, 1, 23, 55, tzinfo=local_zone).timestamp()
        base = synthetic_cases()[0]

        def create(episode: str, time: float, *, source: str = "a", user: str = "u"):
            return replace(base, opportunity=replace(
                base.opportunity, episode_id=episode, as_of=time, source_id=source, user_id=user
            ))

        cases = (
            create("same", before), create("same", before + 30),
            create("other-watch", before + 90, source="b"),
            create("user-two", before + 100, user="another"),
            create("next-day", before + 360), create("same", before + 420),
        )
        output = benchmark_wearable_policies(reversed(cases))
        trace = output["policies"]["fixed_schedule"]["trace"]
        self.assertEqual([event["outcome"] for event in trace], [
            "offered", "duplicate_episode", "budget_exhausted", "offered", "offered", "duplicate_episode"
        ])

    def test_policies_share_opt_outs_and_direct_support_exclusions(self) -> None:
        result = benchmark_wearable_policies(synthetic_cases())
        for policy in result["policies"].values():
            outcomes = {entry["episode_id"]: entry["outcome"] for entry in policy["trace"]}
            for episode in ("case-09", "case-12", "case-13"):
                self.assertEqual(outcomes[episode], "user_control_or_self_requested")

    def test_contextual_policy_accounts_for_late_missing_and_unclear_data(self) -> None:
        trace = benchmark_wearable_policies(synthetic_cases())["policies"]["contextual_check_in"]["trace"]
        outcomes = {entry["episode_id"]: entry["outcome"] for entry in trace}
        self.assertEqual(outcomes["case-01"], "no_sustained_elevation")
        self.assertEqual(outcomes["case-02"], "offered")
        self.assertEqual(outcomes["case-03"], "budget_exhausted")
        self.assertEqual(outcomes["case-07"], "no_confirmed_self_report")
        self.assertEqual(outcomes["case-10"], "insufficient_evidence")
        self.assertEqual(outcomes["case-11"], "insufficient_evidence")

    def test_invalid_budget_and_real_records_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            benchmark_wearable_policies(synthetic_cases(), daily_budget=0)
        base = synthetic_cases()[0]
        with self.assertRaises(ValueError):
            benchmark_wearable_policies([replace(base, opportunity=replace(
                base.opportunity, provenance="device"
            ))])


if __name__ == "__main__":
    unittest.main()

