"""联动回放验证：同样的身体记录在不同情境和本人反馈下应有不同结果。"""
from dataclasses import replace
import unittest

from intervention.wearable_check_in import evaluate_wearable_check_in
from shared import WearableCheckIn, WearableCheckInDecision, WearableCheckInFeedback, WearableObservation


class WearableCheckInTests(unittest.TestCase):
    as_of = 100_000.0

    def setUp(self) -> None:
        self.opportunity = WearableCheckIn(
            "ep-now", "u", "watch", "synthetic", self.as_of, "calm", 0.2, check_in_enabled=True
        )

    def observations(self, activity: str = "rest") -> list[WearableObservation]:
        center = 75 if activity == "rest" else 105
        records = [(-600 - i * 600, center + i % 3 - 1) for i in range(8)]
        records += [(-130, 106), (-70, 105), (-10, 104)]
        return [
            WearableObservation(
                "u", "watch", "synthetic", self.as_of + offset, self.as_of + offset, activity, bpm, True
            )
            for offset, bpm in records
        ]

    def event(self, episode_id: str, kind: str = "corrected_context") -> WearableCheckInFeedback:
        return WearableCheckInFeedback(
            episode_id, "u", "watch", "synthetic", "rest", self.as_of - 1, kind
        )

    def evaluate(
        self,
        feedback: tuple[WearableCheckInFeedback, ...] = (),
        *,
        activity: str = "rest",
        **overrides: object,
    ) -> WearableCheckInDecision:
        return evaluate_wearable_check_in(
            replace(self.opportunity, **overrides), self.observations(activity), feedback
        )

    def test_personal_baseline_and_self_report_jointly_gate_a_question(self) -> None:
        self.assertEqual(self.evaluate().action, "offer_check_in")
        self.assertEqual(self.evaluate(activity="recovery").reason, "no_sustained_elevation")
        self.assertEqual(self.evaluate(self_report=None).reason, "no_confirmed_self_report")
        self.assertEqual(self.evaluate(self_report="wants_support").action, "user_led_support")

    def test_rqi_changes_wording_without_overriding_user_control(self) -> None:
        low, high = self.evaluate(), self.evaluate(rqi=0.8)
        self.assertEqual(low.action, high.action)
        self.assertNotEqual(low.question, high.question)
        self.assertEqual(self.evaluate(rqi=0.8, check_in_enabled=False).reason, "check_in_disabled")
        self.assertEqual(self.evaluate(rqi=0.8, quiet_now=True).reason, "quiet_period")
        self.assertIsNone(self.evaluate(rqi=float("nan")).relationship_stage)

    def test_correction_calibrates_matching_context(self) -> None:
        past = tuple(self.event(f"ep-{i}") for i in range(3))
        result = self.evaluate(past)
        self.assertEqual((result.reason, result.feedback_count, result.relevance_estimate),
                         ("repeated_context_corrections", 3, 0.2))
        corrected = self.evaluate(past + (replace(past[0], kind="confirmed_relevant", known_at=self.as_of),))
        self.assertEqual((corrected.action, corrected.relevance_estimate), ("offer_check_in", 0.4))

    def test_duplicate_other_source_future_and_timing_feedback_do_not_calibrate(self) -> None:
        item = self.event("ep-1")
        cues = (
            item, item, self.event("ep-2", "dismissed"),
            replace(self.event("ep-3"), known_at=self.as_of + 1),
            replace(self.event("ep-4"), provenance="device"),
            replace(self.event("ep-5"), user_id="other"),
            replace(self.event("ep-6"), source_id="other-device"),
            replace(self.event("ep-7"), activity="recovery"),
        )
        result = self.evaluate(cues)
        self.assertEqual((result.action, result.feedback_count), ("offer_check_in", 1))

    def test_deferral_needs_user_reopening_and_does_not_change_calibration(self) -> None:
        later = replace(self.event("ep-now", "deferred"), resume_at=self.as_of + 60)
        self.assertEqual(self.evaluate((later,), user_reopened=True).action, "defer")
        deferral = replace(later, resume_at=None)
        self.assertEqual(self.evaluate((deferral,)).action, "defer")
        replay = self.evaluate((deferral,), user_reopened=True)
        self.assertEqual((replay.action, replay.feedback_count), ("resume_check_in", 0))

    def test_explicit_resume_can_continue_without_old_sensor_evidence(self) -> None:
        readings = [replace(s, worn=False) for s in self.observations()]
        feedback = (self.event("ep-now", "deferred"),)
        result = evaluate_wearable_check_in(
            replace(self.opportunity, user_reopened=True), readings, feedback
        )
        self.assertEqual((result.action, result.reason, result.evidence),
                         ("resume_check_in", "user_resumed_without_fresh_signal", "insufficient_evidence"))
        self.assertIsNone(result.relationship_stage)
        self.assertEqual(evaluate_wearable_check_in(self.opportunity, readings, feedback).action, "defer")

    def test_old_episode_receipt_outlives_calibration_lookback(self) -> None:
        offered = replace(self.event("ep-now", "offered"), known_at=self.as_of - 31 * 86400)
        old_correction = replace(self.event("past"), known_at=offered.known_at)
        self.assertEqual(self.evaluate((offered, old_correction)).reason, "already_presented")
        self.assertEqual(self.evaluate((old_correction,)).feedback_count, 0)

    def test_active_support_request_bypasses_proactive_settings(self) -> None:
        result = self.evaluate(self_report="wants_support", check_in_enabled=False, quiet_now=True)
        self.assertEqual(result.action, "user_led_support")

    def test_presentation_receipt_prevents_reissue_and_explicit_resume_is_once(self) -> None:
        offered = self.event("ep-now", "offered")
        self.assertEqual(self.evaluate((offered,)).reason, "already_presented")
        deferred = self.event("ep-now", "deferred")
        self.assertEqual(self.evaluate((offered, deferred)).action, "defer")
        self.assertEqual(self.evaluate((offered, deferred), user_reopened=True).action, "resume_check_in")
        resumed = self.event("ep-now", "resumed")
        self.assertEqual(
            self.evaluate((offered, deferred, resumed), user_reopened=True).reason, "already_presented"
        )

    def test_answered_or_dismissed_current_episode_does_not_reprompt(self) -> None:
        for kind in ("dismissed", "confirmed_relevant", "corrected_context"):
            with self.subTest(kind=kind):
                result = self.evaluate((self.event("ep-now", kind),), user_reopened=True)
                self.assertEqual(result.action, "stay_silent")
                self.assertEqual(result.feedback_count, 0)

    def test_conflicting_revisions_do_not_train_the_context(self) -> None:
        first = self.event("ep-1")
        result = self.evaluate((first, replace(first, kind="confirmed_relevant")))
        self.assertEqual(result.feedback_count, 0)


class AfterSchoolCheckInReplayTests(unittest.TestCase):
    def test_different_sources_and_profiles_preserve_uncertainty(self) -> None:
        from scripts.replay_wearable_episode_review import build_episode_check_ins

        decisions = build_episode_check_ins()
        for state in ("before_sync", "after_sync", "confirm_recovery"):
            self.assertIsNone(decisions[f"{state}:new:calm"]["question"])
        self.assertIsNone(decisions["confirm_rest:new:not_shared"]["question"])
        early = decisions["confirm_rest:new:calm"]
        familiar = decisions["confirm_rest:familiar:calm"]
        self.assertEqual(early["evidence"], "clarification_candidate")
        self.assertEqual(early["action"], "offer_check_in")
        self.assertNotEqual(early["question"], familiar["question"])
        self.assertEqual(decisions["before_sync:new:wants_support"]["action"], "user_led_support")


if __name__ == "__main__":
    unittest.main()

