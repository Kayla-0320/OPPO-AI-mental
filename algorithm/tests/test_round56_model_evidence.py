"""检查模型任务绑定、历史截断和记忆选择的行为。"""
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from assessment.longitudinal_memory import EventMemoryStore, memory_for_reply
from experiments.round56_adaptive_days import predict_member
from perception.turn_polarity import LABELS, reference, weights
from shared import InnovationObservation, PersonalEventMemory


def test_turn_reference_is_bounded_to_current_model_and_three_completed_turns() -> None:
    meta, _, _ = weights()
    base = InnovationObservation(available=True, probabilities=[.2,.5,.3], labels=LABELS,
                                observed_modalities=["text"], model_id=meta["base_weights"])
    args = ["之前的问题", "准备比赛", "后来做完", "今天休息"]
    original = reference("我做到了", args, base)
    assert original["available"] and original["history_count"] == 3
    assert original == reference("我做到了", args[1:], base)
    assert original["probabilities"] != reference("我做到了", [], base)["probabilities"]
    base.model_id = "incompatible"
    assert reference("我做到了", args, base)["reason"] == "base_model_mismatch"


def test_cpu_model_fallback_preserves_abstention_for_disabled_and_missing_text() -> None:
    base = InnovationObservation(reason="model_unavailable_or_artifact_mismatch")
    result = reference("我做到了", ["准备比赛"], base)
    assert result["available"] and result["mode"] == "text_only_fallback"
    assert result["history_count"] == 1
    assert abs(sum(result["probabilities"])-1) < 1e-9
    for reason in ("disabled", "no_linguistic_evidence", "experts_abstained"):
        base.reason = reason
        assert not reference("我做到了", ["准备比赛"], base)["available"]


def test_memory_ranking_within_current_versions_and_withdrawal(tmp_path: Path) -> None:
    store = EventMemoryStore(tmp_path / "ledger.sqlite")
    store.consent("student",True)
    now = time.time() - 100
    for i in range(7):
        fact = "汇报时负责开场介绍" if i==0 else f"汇报时负责分发第{i}组资料"
        event = PersonalEventMemory(str(i),"student",fact,"小组汇报",now+i,now+i,"s"+str(i),fact,
                                    hashlib.sha256(fact.encode()).hexdigest())
        store.record(event,0)
    query = "小组汇报时负责开场介绍，我准备先练习一遍。"
    ranked, _ = memory_for_reply(store,"student",query)
    assert len(ranked.items)==5 and ranked.items[0].event_id=="0"
    assert not memory_for_reply(store,"student","只看这轮，"+query)[0].items
    store.delete("student","0")
    assert all(x.event_id!="0" for x in memory_for_reply(store,"student",query)[0].items)
    store.consent("student",False)
    assert not memory_for_reply(store,"student",query)[0].items


def test_calendar_mixture_is_invariant_to_future_and_missing_targets() -> None:
    days = np.delete(np.arange(48), [4,13,15,22])
    panel = pd.DataFrame({"day":days,"value":(days % 8)/7})
    for horizon in (1,3,7):
        full = pd.DataFrame(predict_member(panel,horizon))
        short = pd.DataFrame(predict_member(panel[panel.day<=31],horizon))
        pd.testing.assert_frame_equal(full[full.day<=31].reset_index(drop=True),short)
        assert full.radius.iloc[:9].isna().all()
