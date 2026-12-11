"""覆盖延迟同步、本人更正、隐私和片段边界。"""
from collections.abc import Callable, Iterator
from dataclasses import replace
import unittest

from assessment.wearable_episode_review import build_wearable_episode_review
from scripts.replay_wearable_episode_review import (
    _AS_OF, _CONTEXTS, _EPISODE, _IDENTITY, _REVIEW_AT, _SYNC_AT, episode_observations,
)
from shared import WearableCheckIn, WearableEpisodeCorrection, WearableEpisodeReview, WearableObservation


class WearableEpisodeReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.opportunity = WearableCheckIn(
            episode_id=_EPISODE, as_of=_AS_OF, self_report=None, rqi=None,
            check_in_enabled=True, **_IDENTITY
        )
        self.observations = episode_observations()

    def review(
        self, observations: tuple[WearableObservation, ...] | None = None,
        **kwargs: object
    ) -> WearableEpisodeReview:
        options = {"review_at": _REVIEW_AT, "opened_by_user": True, "review_authorized": True, **kwargs}
        return build_wearable_episode_review(
            self.opportunity,
            self.observations if observations is None else observations,
            _CONTEXTS, **options
        )

    def correction(self) -> WearableEpisodeCorrection:
        return WearableEpisodeCorrection(
            episode_id=_EPISODE, confirmed_at=_REVIEW_AT, activity="rest", **_IDENTITY
        )

    def test_late_sync_changes_only_reconstructed_view(self) -> None:
        before = self.review(review_at=_SYNC_AT - 1)
        after = self.review()
        self.assertEqual(before.original, after.original)
        self.assertEqual(after.original.status, "insufficient_evidence")
        self.assertEqual(before.reconstructed.status, "insufficient_evidence")
        self.assertEqual(after.reconstructed.status, "context_changes_result")
        self.assertEqual((before.late_new_samples, after.late_new_samples), (0, 3))

    def test_user_correction_changes_only_confirmed_view(self) -> None:
        correction = self.correction()
        rest = self.review(correction=correction)
        revised = self.review(correction=replace(correction, activity="recovery"))
        self.assertEqual(rest.original, revised.original)
        self.assertEqual(rest.reconstructed, revised.reconstructed)
        self.assertEqual(rest.confirmed.status, "sustained_elevation")
        self.assertEqual(revised.confirmed.status, "no_sustained_elevation")
        self.assertEqual(correction.activity, "rest")

    def test_read_is_gated_by_explicit_open_and_permission(self) -> None:
        def forbidden() -> tuple[WearableObservation, ...]:
            raise AssertionError("不得读取没有授权的观察")
        for opened, allowed in ((False, True), (True, False)):
            with self.subTest(opened=opened, allowed=allowed):
                result = build_wearable_episode_review(
                    self.opportunity, forbidden_deferred(forbidden),
                    _CONTEXTS, review_at=_REVIEW_AT, opened_by_user=opened, review_authorized=allowed,
                )
                self.assertEqual(result, WearableEpisodeReview("review_not_available"))

    def test_wrong_scope_or_future_correction_is_rejected(self) -> None:
        base = self.correction()
        for change in (
            {"user_id": "other"}, {"episode_id": "different"}, {"source_id": "another-watch"},
            {"provenance": "device"}, {"confirmed_at": _REVIEW_AT + 1}, {"confirmed_at": _AS_OF},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.review(correction=replace(base, **change))

    def test_later_events_future_arrivals_and_other_devices_do_not_enter_review(self) -> None:
        sample = self.observations[-1]
        unrelated = (
            replace(sample, observed_at=_AS_OF + 10, known_at=_AS_OF + 10),
            replace(sample, observed_at=_AS_OF, known_at=_REVIEW_AT + 1),
            replace(sample, observed_at=_AS_OF, source_id="other"),
        )
        self.assertEqual(self.review(), self.review(self.observations + unrelated))

    def test_repeat_sync_does_not_inflate_arrivals(self) -> None:
        self.assertEqual(self.review(self.observations * 2).late_new_samples, 3)

    def test_reverse_time_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.review(review_at=_AS_OF - 1)


def forbidden_deferred(read_records: Callable[[], tuple[WearableObservation, ...]]) -> Iterator[WearableObservation]:
    yield from read_records()


if __name__ == "__main__":
    unittest.main()

