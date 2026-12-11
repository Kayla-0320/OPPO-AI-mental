"""覆盖穿戴时序参考的情境区分、数据边界和回放条件。"""
from dataclasses import replace
import unittest

from assessment.wearable_context import assess_wearable_trace
from shared import WearableObservation, WearableTrace


class WearableContextTests(unittest.TestCase):
    as_of = 100_000.0

    def sample(self, offset: float, bpm: float, activity: str = "rest") -> WearableObservation:
        timestamp = self.as_of + offset
        return WearableObservation("u", "watch", "synthetic", timestamp, timestamp, activity, bpm, True)

    def history(self, activity: str = "rest", center: float = 75) -> list[WearableObservation]:
        return [self.sample(-600 - i * 600, center + i % 3 - 1, activity) for i in range(8)]

    def recent(self, activity: str = "rest") -> list[WearableObservation]:
        return [self.sample(offset, 104, activity) for offset in (-130, -70, -10)]

    def assess(self, samples: list[WearableObservation]) -> WearableTrace:
        return assess_wearable_trace(
            samples, user_id="u", source_id="watch", provenance="synthetic", as_of=self.as_of
        )

    def test_same_readings_have_different_results_by_activity(self) -> None:
        history = self.history() + self.history("recovery", 105)
        # 每个设备每个观测时刻只允许有一种活动情境。
        history = history[:8] + [
            replace(sample, observed_at=sample.observed_at - 60, known_at=sample.known_at - 60)
            for sample in history[8:]
        ]
        rest = self.assess(history + self.recent())
        recovery = self.assess(history + self.recent("recovery"))
        self.assertEqual((rest.status, rest.consecutive_elevated), ("sustained_elevation", 3))
        self.assertEqual(recovery.status, "no_sustained_elevation")

    def test_late_arrivals_and_other_sources_cannot_build_reference(self) -> None:
        history = self.history()
        excluded = [
            {"known_at": self.as_of + 1}, {"user_id": "other"},
            {"provenance": "device"}, {"source_id": "another-watch"},
        ]
        for change in excluded:
            with self.subTest(change=change):
                trace = self.assess([replace(s, **change) for s in history] + self.recent())
                self.assertEqual((trace.reason, trace.reference_windows), ("insufficient_context_history", 0))

    def test_missing_or_stale_current_samples(self) -> None:
        sample = self.recent()[-1]
        self.assertEqual(self.assess(self.history() + [replace(sample, worn=False)]).reason, "latest_sample_unavailable")
        self.assertEqual(self.assess(self.history() + [self.sample(-100, 104)]).reason, "no_recent_sample")

    def test_bad_device_quality_or_bpm_cannot_produce_elevation(self) -> None:
        for change in ({"bpm": 9999}, {"quality_valid": False}, {"bpm": float("inf")}, {"bpm": True}):
            with self.subTest(change=change):
                sample = replace(self.recent()[-1], **change)
                result = self.assess(self.history() + self.recent()[:-1] + [sample])
                self.assertEqual(result.reason, "latest_sample_unavailable")

    def test_gap_or_activity_switch_breaks_continuity(self) -> None:
        history = self.history()
        trace = self.assess(history + [self.sample(-250, 104), *self.recent()[-2:]])
        self.assertEqual(trace.reason, "insufficient_contiguous_samples")
        recent = self.recent()
        trace = self.assess(history + [recent[0], replace(recent[1], activity="active"), recent[-1]])
        self.assertEqual(trace.contiguous_samples, 1)

    def test_duplicate_uploads_are_idempotent_and_conflicts_abstain(self) -> None:
        samples = self.history() + self.recent()
        reference = self.assess(samples)
        self.assertEqual(self.assess(samples + samples), reference)
        self.assertEqual(self.assess(samples + [replace(samples[-1], bpm=90)]).reason, "latest_sample_unavailable")

    def test_dense_samples_do_not_count_as_sustained(self) -> None:
        samples = [self.sample(offset, 104) for offset in (-12, -11, -10)]
        trace = self.assess(self.history() + samples)
        self.assertEqual(trace.reason, "insufficient_contiguous_samples")

    def test_a_recent_normal_sample_stops_the_elevation_run(self) -> None:
        samples = self.history() + self.recent() + [self.sample(0, 75)]
        self.assertEqual(self.assess(samples).status, "no_sustained_elevation")

    def test_latest_unknown_context_does_not_fall_back_to_old_reading(self) -> None:
        samples = self.history() + self.recent() + [self.sample(0, 75, "unknown")]
        self.assertEqual(self.assess(samples).reason, "latest_sample_unavailable")


if __name__ == "__main__":
    unittest.main()

