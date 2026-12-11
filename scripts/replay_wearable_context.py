"""用合成记录回放同一心率序列在不同活动情境下的判断。"""
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithm"))

from assessment.wearable_context import assess_wearable_trace
from shared import WearableObservation

_AS_OF = 1_800_000_000


def demo_cases() -> dict[str, list[WearableObservation]]:
    """生成三个明确标注为 synthetic 的工程验证场景。"""
    history = [
        _sample(-3600 - index * 600, bpm, activity)
        for index, (activity, bpm) in enumerate(
            [("rest", value) for value in (73, 75, 74, 76, 75, 74, 76, 75)]
            + [("recovery", value) for value in (103, 107, 104, 106, 105, 104, 106, 105)]
        )
    ]
    values = ((-130, 106), (-70, 105), (-10, 104))
    return {
        "after_exercise": history + [_sample(offset, bpm, "recovery") for offset, bpm in values],
        "while_resting": history + [_sample(offset, bpm, "rest") for offset, bpm in values],
        "missing_signal": history + [_sample(-10, 104, "rest", worn=False)],
    }


def _sample(offset: int, bpm: float, activity: str, *, worn: bool = True) -> WearableObservation:
    timestamp = _AS_OF + offset
    return WearableObservation(
        user_id="demo",
        source_id="demo-watch",
        provenance="synthetic",
        observed_at=timestamp,
        known_at=timestamp,
        activity=activity,
        bpm=bpm,
        worn=worn,
    )


def main() -> None:
    """输出供初赛回放和自动验证使用的 JSON。"""
    result = {
        name: asdict(assess_wearable_trace(
            samples, user_id="demo", source_id="demo-watch", provenance="synthetic", as_of=_AS_OF
        ))
        for name, samples in demo_cases().items()
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

