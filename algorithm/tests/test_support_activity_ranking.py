"""核对双估计、情境隔离、可撤回反馈和自愿探索条件。"""
from dataclasses import replace
import unittest

from intervention.support_activity_ranking import rank_support_activities
from scripts.replay_support_activity_ranking import build_activity_replay
from shared import SupportActivityEstimate, SupportActivityFeedback, SupportActivityOption, SupportActivityRequest


class SupportActivityRankingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.request = SupportActivityRequest("u", "synthetic", "home", 1000, 12)
        self.options = (
            SupportActivityOption("walk", "走一会儿", 8, ("home",)),
            SupportActivityOption("music", "听音乐", 4, ("home", "school")),
            SupportActivityOption("draw", "画画", 10, ("home", "school")),
        )

    def event(self, outcome: str, attempt: str = "one") -> SupportActivityFeedback:
        return SupportActivityFeedback("u", "synthetic", attempt, "music", "home", 850, 950, outcome)

    def estimate(self, *feedback: SupportActivityFeedback) -> SupportActivityEstimate:
        return next(item for item in rank_support_activities(self.request, self.options, feedback).ranked
                    if item.activity.activity_id == "music")

    def test_no_time_does_not_penalize_usefulness(self) -> None:
        initial = self.estimate()
        unavailable = self.estimate(self.event("unavailable"))
        self.assertLess(unavailable.feasibility, initial.feasibility)
        self.assertEqual(unavailable.helpfulness_after_completion, initial.helpfulness_after_completion)
        self.assertEqual((unavailable.feasibility_count, unavailable.helpfulness_count), (1, 0))

    def test_completed_feedback_updates_both_dimensions_and_skip_updates_neither(self) -> None:
        outcomes = {"completed_helpful": (2/3, 2/3, 1, 1),
                    "completed_unhelpful": (2/3, 1/3, 1, 1),
                    "completed_unrated": (2/3, 1/2, 1, 0),
                    "skipped": (1/2, 1/2, 0, 0)}
        for outcome, expected in outcomes.items():
            with self.subTest(outcome=outcome):
                result = self.estimate(self.event(outcome))
                self.assertEqual((result.feasibility, result.helpfulness_after_completion,
                                  result.feasibility_count, result.helpfulness_count), expected)
                self.assertAlmostEqual(result.joint_score, expected[0] * expected[1])

    def test_same_person_changes_top_option_in_new_context(self) -> None:
        cases = build_activity_replay()
        self.assertEqual(cases["home:12:0"]["featured"], "walk")
        self.assertEqual(cases["school:12:0"]["featured"], "music")
        self.assertEqual(cases["home:5:0"]["featured"], "music")

    def test_filters_time_location_and_exclusions_before_ranking(self) -> None:
        request = replace(self.request, context="school", minutes_available=5, excluded=("music",))
        result = rank_support_activities(request, self.options, (self.event("completed_helpful"),))
        self.assertEqual(result.ranked, ())

    def test_attempt_corrections_replace_history_before_context_filtering(self) -> None:
        earlier = self.event("completed_helpful")
        moved = replace(earlier, context="school", known_at=980)
        future = replace(earlier, outcome="completed_unhelpful", known_at=1001)
        self.assertEqual(self.estimate(earlier, earlier).helpfulness_count, 1)
        self.assertEqual(self.estimate(earlier, moved).helpfulness_count, 0)
        self.assertEqual(self.estimate(earlier, future).helpfulness_after_completion, 2/3)
        conflict = replace(earlier, outcome="completed_unhelpful")
        self.assertEqual(self.estimate(earlier, conflict), self.estimate(conflict, earlier))
        self.assertEqual(self.estimate(conflict, earlier).helpfulness_count, 0)

    def test_independent_user_source_and_context_cannot_influence_scores(self) -> None:
        origin = self.event("completed_helpful")
        alternatives = (
            replace(origin, user_id="someone"), replace(origin, provenance="self_report"),
            replace(origin, context="school"), replace(origin, offered_at=origin.known_at + 1),
        )
        self.assertTrue(all(self.estimate(item) == self.estimate() for item in alternatives))

    def test_exploration_requires_opt_in_and_never_displaces_first_choice(self) -> None:
        request = replace(self.request, interests=("music", "draw"))
        feedback = (self.event("completed_helpful"),)
        initial = rank_support_activities(request, self.options, feedback)
        enabled = rank_support_activities(replace(request, allow_exploration=True), self.options, feedback)
        self.assertEqual(enabled.ranked, initial.ranked)
        self.assertIsNone(initial.exploration_id)
        self.assertEqual(enabled.exploration_id, "draw")
        unsuitable = replace(self.event("unavailable", "draw-attempt"), activity_id="draw")
        self.assertIsNone(rank_support_activities(
            replace(request, allow_exploration=True), self.options, (*feedback, unsuitable)
        ).exploration_id)

    def test_repeat_willingness_changes_only_the_opted_in_interest_suggestion(self) -> None:
        cases = build_activity_replay(include_trials=True)
        walk = cases["home:12:1"]["trials"]["walk"]
        yes = walk["completed_helpful:yes"]
        no = walk["completed_helpful:no"]
        self.assertEqual((yes["interest_id"], no["interest_id"]), ("walk", "music"))
        self.assertEqual(no["ranked"][0]["activity"]["activity_id"], "walk")
        self.assertEqual(yes["ranked"][0]["joint_score"], no["ranked"][0]["joint_score"])
        self.assertEqual(no["ranked"][0]["willingness_count"], 1)

    def test_skipped_and_unavailable_attempts_do_not_count_as_willingness(self) -> None:
        for outcome in ("skipped", "unavailable"):
            estimate = self.estimate(replace(self.event(outcome), wants_to_repeat=False))
            self.assertIsNone(estimate.willingness_to_repeat)
            self.assertEqual(estimate.willingness_count, 0)

    def test_correcting_a_completed_attempt_replaces_willingness(self) -> None:
        completed = replace(self.event("completed_unrated"), wants_to_repeat=True)
        corrected = replace(completed, wants_to_repeat=False, known_at=960)
        result = self.estimate(completed, corrected)
        self.assertEqual((result.willingness_to_repeat, result.willingness_count), (1/3, 1))
        self.assertEqual(result.helpfulness_count, 0)

    def test_self_selected_goal_scopes_original_and_updated_suggestions(self) -> None:
        for goal, expected in (("unwind", "music"), ("express", "write")):
            with self.subTest(goal=goal):
                trial = build_activity_replay(include_trials=True, goal=goal)["school:5:1"]
                ranked_ids = [item["activity"]["activity_id"] for item in trial["before"]["ranked"]]
                self.assertEqual(ranked_ids, [expected])
                updated = trial["trials"][expected]["completed_helpful:no"]
                self.assertIsNone(updated["interest_id"])
                self.assertEqual(updated["ranked"][0]["activity"]["activity_id"], expected)

    def test_disallows_duplicate_catalog_and_invalid_time_budget(self) -> None:
        with self.assertRaises(ValueError):
            rank_support_activities(self.request, self.options + self.options)
        with self.assertRaises(ValueError):
            rank_support_activities(replace(self.request, minutes_available=True), self.options)


if __name__ == "__main__":
    unittest.main()

