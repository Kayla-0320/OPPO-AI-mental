"""验证情境分歧、用户控制、缺失数据和观测时间边界。"""
from dataclasses import replace
import unittest

from assessment.wearable_context_review import review_activity_alternatives
from scripts.replay_wearable_context import _AS_OF, demo_cases
from scripts.replay_wearable_context_review import build_context_replay
from shared import WearableCheckIn, WearableContextReview, WearableObservation


class WearableContextReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.opportunity = WearableCheckIn(
            "review", "demo", "demo-watch", "synthetic", _AS_OF, "calm", None, check_in_enabled=True
        )
        self.samples = [
            replace(sample, activity="unknown") if sample.observed_at > _AS_OF - 300 else sample
            for sample in demo_cases()["while_resting"]
        ]

    def review(self, samples: list[WearableObservation], **overrides: object) -> WearableContextReview:
        return review_activity_alternatives(
            replace(self.opportunity, **overrides), samples, ("rest", "recovery"), review_requested=True
        )

    def test_only_decision_flips_ask_and_answers_recompute(self) -> None:
        cases = build_context_replay()
        self.assertTrue(cases["flips"]["review"]["question"])
        self.assertEqual(cases["flips"]["after_answer"]["rest"]["status"], "sustained_elevation")
        self.assertEqual(cases["flips"]["after_answer"]["recovery"]["status"], "no_sustained_elevation")
        self.assertEqual(cases["stable_elevated"]["review"]["status"], "sustained_elevation")
        self.assertEqual(cases["stable_ordinary"]["review"]["status"], "no_sustained_elevation")
        for name in ("stable_elevated", "stable_ordinary", "missing_reference"):
            self.assertIsNone(cases[name]["review"]["question"])

    def test_opt_out_quiet_and_absent_user_intent_suppress_questions(self) -> None:
        for change in ({"check_in_enabled": False}, {"quiet_now": True}, {"self_report": "wants_support"}):
            self.assertIsNone(self.review(self.samples, **change).question)
        result = review_activity_alternatives(self.opportunity, self.samples, ("rest", "recovery"))
        self.assertEqual(result.status, "context_changes_result")
        self.assertIsNone(result.question)

    def test_assumptions_cannot_replace_known_labels(self) -> None:
        known = demo_cases()["while_resting"]
        report = self.review(known)
        self.assertEqual(report.status, "insufficient_evidence")
        self.assertIsNone(report.question)
        self.assertEqual(report.comparisons[1].reason, "latest_sample_unavailable")

    def test_device_quality_filters_still_apply(self) -> None:
        poor = self.samples[:-1] + [replace(self.samples[-1], quality_valid=False)]
        self.assertEqual(self.review(poor).status, "insufficient_evidence")

    def test_late_history_never_builds_counterfactual_reference(self) -> None:
        revised = [
            replace(sample, known_at=_AS_OF + 1) if sample.activity == "recovery" else sample
            for sample in self.samples
        ]
        result = self.review(revised)
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.comparisons[1].reference_windows, 0)

    def test_confirmed_choice_must_be_an_available_context_requested_by_user(self) -> None:
        for requested, value in ((False, "rest"), (True, "active")):
            with self.subTest(requested=requested, value=value), self.assertRaises(ValueError):
                review_activity_alternatives(
                    self.opportunity, self.samples, ("rest", "recovery"),
                    review_requested=requested, confirmed_activity=value,
                )


if __name__ == "__main__":
    unittest.main()

