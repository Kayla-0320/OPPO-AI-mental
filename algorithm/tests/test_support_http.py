"""真实 HTTP / SSE 路由回归；LLM、感知与长期记忆为可控替身，不模拟用户研究。"""
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.intervention as iv


@pytest.fixture
def harness(monkeypatch):
    captured = []
    emotion = lambda: SimpleNamespace(text_emotion_probs=[.1, .05, .02, .03, .8],
                                     confidence=.8, evidence=[], crisis_keywords=[])
    monkeypatch.setattr(iv, "get_perception_service", lambda: SimpleNamespace(analyze_text=lambda _: emotion()))
    monkeypatch.setattr(iv, "map_all", lambda _: {})
    monkeypatch.setattr(iv, "build_memory_context", lambda **_: "")
    monkeypatch.setattr(iv, "MemoryExtractor", lambda: SimpleNamespace(extract_and_store=lambda **_: None))
    monkeypatch.setattr(iv, "predict_distortion_safe", lambda _: None)
    monkeypatch.setattr(iv, "build_scene_context", lambda *_, **__: "")
    monkeypatch.setattr(iv, "_get_tamer", lambda _: SimpleNamespace(process=lambda **_: None))
    monkeypatch.setattr(iv, "_safety_loops", {})
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-only")

    class Response:
        ok, status_code = True, 200
        def json(self):
            return {"choices": [{"message": {"content": "嗯，我在听。"}}]}
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def iter_lines(self, **_):
            yield ("data: " + json.dumps({"choices": [{"delta": {"content": "嗯，我在听。"}}]}, ensure_ascii=False)).encode()
            yield b"data: [DONE]"

    def post(*_, **kwargs):
        captured.append(kwargs["json"])
        return Response()
    monkeypatch.setattr(iv.requests, "post", post)
    app = FastAPI()
    app.include_router(iv.router, prefix="/api/v1")
    return TestClient(app), captured


def payload(**updates):
    return {"user_id": "support-http", "session_id": "conv", "message_id": "user-1",
            "message": "今天朋友没有回消息，我觉得他不想理我，有点难过。", **updates}


def get_state(client):
    response = client.post("/api/v1/intervention/smart-chat", json=payload())
    assert response.status_code == 200 and not response.json()["fallback"]
    return response.json()["support_state"]


def test_correction_then_next_http_prompt_uses_saved_meaning(harness):
    client, captured = harness
    state = get_state(client)
    thought = next(item for item in state["items"] if item["slot"] == "thought")
    req = {"session_id": "conv", "state": state, "feedback_id": "correction",
           "expected_revision": state["revision"], "action": "correct", "item_id": thought["id"],
           "text": "我担心自己被忽视，不是觉得他讨厌我"}
    corrected = client.post("/api/v1/intervention/support-feedback", json=req)
    assert corrected.status_code == 200
    new_state = corrected.json()["support_state"]
    result = client.post("/api/v1/intervention/smart-chat", json=payload(
        message_id="user-2", message="我想一起理清这件事", support_state=new_state,
        conversation_history=[{"role": "user", "content": payload()["message"], "id": "user-1"}]))
    assert not result.json()["fallback"]
    assert result.json()["support_state"]["goal"] == "understand"
    assert any(item["quote"] == req["text"] for item in result.json()["support_state"]["items"])
    system = captured[-1]["messages"][0]["content"]
    assert req["text"] in system and "不得再把被否认的旧理解当事实" in system
    assert "不证明对外部事实的判断" in system
    assert state["items"] != new_state["items"]
    result = client.post("/api/v1/intervention/smart-chat", json=payload(
        message_id="user-2", message="我好难受啊", support_state=new_state,
        conversation_history=[{"role": "user", "content": payload()["message"], "id": "user-1"}]))
    assert not result.json()["fallback"]
    prompt = captured[-1]["messages"][0]["content"]
    assert "最近一条用户发言里的一个具体细节" in prompt and req["text"] in prompt


def test_sse_done_and_nonstream_share_support_contract(harness):
    client, captured = harness
    state = get_state(client)
    response = client.post("/api/v1/intervention/smart-chat/stream", json=payload())
    frames = response.text.split("\n\n")
    done = next(json.loads(line[6:]) for frame in frames if "event: done" in frame
                for line in frame.splitlines() if line.startswith("data: "))
    assert done["support_state"] == state and done["text"] == "嗯，我在听。"
    assert "本人可纠正的理解" in captured[-1]["messages"][0]["content"]


@pytest.mark.parametrize("path", ["/smart-chat", "/smart-chat/stream"])
@pytest.mark.parametrize("content_type", ["text", "voice"])
def test_chat_passes_recent_context_and_input_channel_to_generation(harness, path: str, content_type: str) -> None:
    client, captured = harness
    history = [
        {"role": "user", "content": "线性代数的矩阵那部分一直看不懂，越看越烦。", "id": "user-0"},
        {"role": "assistant", "content": "是卡在矩阵的步骤上，还是不知道它在算什么？"},
    ]
    response = client.post("/api/v1/intervention" + path, json=payload(
        message="我好难受啊", content_type=content_type, conversation_history=history,
    ))

    assert response.status_code == 200
    messages = captured[-1]["messages"]
    assert messages[1:] == [
        {"role": "user", "content": history[0]["content"]},
        history[1],
        {"role": "user", "content": "我好难受啊"},
    ]
    prompt = messages[0]["content"]
    if content_type == "text":
        assert "最近一条用户发言里的一个具体细节" in prompt
        assert "联系不明确时，温和地并列已知内容" in prompt
        assert "确需提问才核对这层联系" in prompt
        assert "别猜身体状态、音量或语调" in prompt
    else:
        assert "承接用户最近亲口说过的相关事情" in prompt
        assert "联系不明确时，把两者并列，不说成确定的因果" in prompt
        assert "别说自己听见了声音变化" in prompt
    assert ("当前轮是文字输入" in prompt) == (content_type == "text")
    assert ("本轮输入是语音转写，回复会朗读" in prompt) == (content_type == "voice")
    assert "这是语音通话" not in prompt


def test_context_followup_requires_user_context_and_a_feeling_without_a_new_event(harness) -> None:
    client, captured = harness
    prior = {"role": "user", "content": "线性代数的矩阵那部分一直看不懂。"}
    for message, history in [
        ("刚和朋友吵架了，我好难受啊", [prior]),
        ("我好难受啊", [{"role": "assistant", "content": "你是因为学矩阵难受吗？"}]),
    ]:
        response = client.post("/api/v1/intervention/smart-chat", json=payload(
            message=message, conversation_history=history,
        ))
        assert not response.json()["fallback"]
        prompt = captured[-1]["messages"][0]["content"]
        assert "最近一条用户发言里的一个具体细节" not in prompt
        assert "被纠正就按对方的说法继续" in prompt
        assert "用户换了话题就以本轮为准" in prompt


def test_business_innovation_in_both_chat_paths(harness, monkeypatch):
    from shared import InnovationObservation
    client, captured = harness
    service = iv.get_perception_service()
    service.analyze_innovation = lambda *args: InnovationObservation(available=True, probabilities=[.1, .2, .7])
    monkeypatch.setattr(iv, "get_perception_service", lambda: service)
    response = client.post("/api/v1/intervention/smart-chat", json=payload()).json()
    assert response["innovation"]["available"] and response["risk_level"] == "low"
    assert "本轮辅助情感参考" in captured[-1]["messages"][0]["content"]
    stream = client.post("/api/v1/intervention/smart-chat/stream", json=payload()).text
    done = next(json.loads(line[6:]) for frame in stream.split("\n\n") if "event: done" in frame
                for line in frame.splitlines() if line.startswith("data: "))
    assert done["innovation"] == response["innovation"]


@pytest.mark.parametrize("valid_capture", [False, True])
def test_voice_evidence_matches_http_and_sse(harness, monkeypatch, valid_capture: bool) -> None:
    """同一快照的证据状态经过两条真实算法入口，未核验时仍可继续正常聊天。"""
    from assessment.tamer_framework import TAMERFramework

    client, _ = harness
    monkeypatch.setattr(iv, "_get_tamer", lambda _: TAMERFramework())
    summary = {"energy": {"mean": -24}, "pitch": {"range": 40},
               "rate": {"speechRate": 4}, "pauses": {"ratio": .2}}
    if valid_capture:
        summary["capture"] = {"scope": "call_window_at_final", "sampled_at_ms": 1000, "finalized_at_ms": 1400}
    request_body = payload(voice_features=summary)
    nonstream = client.post("/api/v1/intervention/smart-chat", json=request_body)
    stream = client.post("/api/v1/intervention/smart-chat/stream", json=request_body)
    assert nonstream.status_code == stream.status_code == 200
    done = next(json.loads(line[6:]) for frame in stream.text.split("\n\n") if "event: done" in frame
                for line in frame.splitlines() if line.startswith("data: "))
    reference = nonstream.json()["tamer_result"]["speech_evidence"]
    assert done["tamer_result"]["speech_evidence"] == reference
    assert reference["status"] == ("available" if valid_capture else "unavailable")
    assert nonstream.json()["risk_level"] == done["risk_level"] == "low"


def test_memory_correction_and_revocation_reach_new_chat_turn(harness, monkeypatch, tmp_path):
    from hashlib import sha256
    from time import time
    from assessment.longitudinal_memory import EventMemoryStore
    from shared import PersonalEventMemory

    monkeypatch.setenv("LONGITUDINAL_MEMORY_DB", str(tmp_path / "memory.sqlite3"))
    store = EventMemoryStore()
    store.consent("support-http", True)

    def record(version: int, fact: str, event_id: str = "presentation") -> None:
        now = time()
        store.record(PersonalEventMemory(
            user_id="support-http", event_id=event_id, kind="event", topic="班级展示",
            fact=fact, source_id=f"explicit:{event_id}:{version}", source_text=fact,
            source_sha256=sha256(fact.encode()).hexdigest(), known_at=now, effective_at=now,
            version=version, status="active",
        ), version - 1)

    client, captured = harness
    prompt = "还是班级展示那件事，我有点担心。"
    old, corrected = "班级展示我负责开场", "班级展示我负责结尾"
    record(1, old)
    before = client.post("/api/v1/intervention/smart-chat", json=payload(message=prompt)).json()
    assert before["memory_references"] == [{"event_id": "presentation", "version": 1}]
    assert old in captured[-1]["messages"][0]["content"]

    record(2, corrected)
    stream = client.post("/api/v1/intervention/smart-chat/stream",
                         json=payload(message=prompt, session_id="new-chat", message_id="user-2")).text
    done = next(json.loads(line[6:]) for frame in stream.split("\n\n") if "event: done" in frame
                for line in frame.splitlines() if line.startswith("data: "))
    assert done["memory_references"] == [{"event_id": "presentation", "version": 2}]
    system = captured[-1]["messages"][0]["content"]
    assert corrected in system and old not in system
    assert "记录已明确回答的事实无需复问" in system

    captured_count = len(captured)
    monkeypatch.delenv("DASHSCOPE_API_KEY")
    question = "你还记得班级展示时，我负责哪个环节吗？"
    check = client.post("/api/v1/intervention/smart-chat", json=payload(message=question)).json()
    assert check["reply"] == f"你保存的记录写着「{corrected}」"
    check_stream = client.post("/api/v1/intervention/smart-chat/stream", json=payload(message=question)).text
    check_done = next(json.loads(line[6:]) for frame in check_stream.split("\n\n") if "event: done" in frame
                      for line in frame.splitlines() if line.startswith("data: "))
    assert check_done["text"] == check["reply"]
    assert len(captured) == captured_count

    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-only")
    with monkeypatch.context() as turn:
        turn.setattr(EventMemoryStore, "active_at", lambda *_: pytest.fail("本人要求本轮跳过记录时不应读出正文"))
        excluded = client.post("/api/v1/intervention/smart-chat", json=payload(
            message="班级展示这件事，只根据本轮我说的内容回应。")).json()
    assert excluded["memory_references"] == []
    assert corrected not in captured[-1]["messages"][0]["content"]
    unrelated = client.post("/api/v1/intervention/smart-chat",
                            json=payload(message="和朋友聊天被打断了，先听我说说。")).json()
    assert unrelated["memory_references"] == []
    assert corrected not in captured[-1]["messages"][0]["content"]
    record(1, "班级展示我需要带海报", "poster")
    ambiguous = client.post("/api/v1/intervention/smart-chat", json=payload(message=question)).json()
    assert ambiguous["memory_references"] == []
    assert "多条记录" in ambiguous["reply"]

    for fragment, expected in (("结尾", [{"event_id": "presentation", "version": 2}]),
                               ("带海报", [{"event_id": "poster", "version": 1}]),
                               ("班级展示", []), ("开场", [])):
        specific = client.post("/api/v1/intervention/smart-chat", json=payload(
            message=f"请核对班级展示里包含「{fragment}」的记录。")).json()
        assert specific["memory_references"] == expected
        if expected:
            assert fragment in specific["reply"]
        else:
            assert "多条记录" in specific["reply"] or "没有找到" in specific["reply"]

    store.consent("support-http", False)
    after = client.post("/api/v1/intervention/smart-chat",
                        json=payload(message=prompt, session_id="after-revoke", message_id="user-3")).json()
    assert after["memory_references"] is None
    assert corrected not in captured[-1]["messages"][0]["content"]
    missing = client.post("/api/v1/intervention/smart-chat", json=payload(
        message=question, conversation_history=[{"role": "assistant", "content": check["reply"]}])).json()
    assert "没有找到" in missing["reply"] and corrected not in missing["reply"]


def test_live_context_models_through_http_and_sse(harness, monkeypatch, tmp_path):
    """真实上下文权重经业务路由返回；替身感知/LLM，不作为用户研究。"""
    from assessment.longitudinal_memory import EventMemoryStore
    from assessment.longitudinal_collection import LongitudinalCollection
    from shared import InnovationObservation
    monkeypatch.setenv('LONGITUDINAL_MEMORY_DB',str(tmp_path/'http.sqlite3'))
    store=EventMemoryStore();store.consent('support-http',True)
    LongitudinalCollection(store).collection_consent('support-http',True,'test-epoch')
    client,captured=harness;service=iv.get_perception_service()
    service.analyze_innovation=lambda *args: InnovationObservation(available=True,probabilities=[.6,.3,.1],observed_modalities=['text'])
    monkeypatch.setattr(iv,'get_perception_service',lambda:service)
    first=client.post('/api/v1/intervention/smart-chat',json=payload(message_id='ctx1')).json()
    assert first['innovation']['context_reference']['reason']=='insufficient_same_task_history'
    second=client.post('/api/v1/intervention/smart-chat',json=payload(message_id='ctx2')).json()
    reference=second['innovation']['context_reference']
    assert reference['available'] and reference['history_count']==1 and len(reference['forecasts'])==2
    assert 'round21' not in captured[-1]['messages'][0]['content']
    stream=client.post('/api/v1/intervention/smart-chat/stream',json=payload(message_id='ctx3')).text
    done=next(json.loads(line[6:]) for frame in stream.split('\n\n') if 'event: done' in frame for line in frame.splitlines() if line.startswith('data: '))
    assert done['innovation']['context_reference']['history_count']==2
    assert not client.post('/api/v1/intervention/smart-chat',json=payload(session_id='other',message_id='ctx4')).json()['innovation']['context_reference']['available']


def test_high_risk_does_not_call_auxiliary_experts(harness, monkeypatch):
    client, _ = harness
    service = iv.get_perception_service()
    service.analyze_innovation = lambda *args: pytest.fail("高风险必须先走原有升级")
    monkeypatch.setattr(iv, "get_perception_service", lambda: service)
    response = client.post("/api/v1/intervention/smart-chat", json=payload(message="我想自杀")).json()
    assert response["risk_level"] in ("high", "crisis")
    assert response["requires_escalation"] and response["innovation"] is None


@pytest.mark.parametrize("change,status", [({"session_id": "foreign"}, 409),
    ({"expected_revision": 999}, 409), ({"expected_revision": "1"}, 422), ({"action": "diagnose"}, 409)])
def test_http_rejects_foreign_stale_and_invalid_feedback(harness, change, status):
    client, _ = harness
    state = get_state(client)
    response = client.post("/api/v1/intervention/support-feedback", json={
        "session_id": "conv", "state": state, "feedback_id": "x", "expected_revision": state["revision"],
        "action": "set_goal", "goal": "listen", **change})
    assert response.status_code == status


def test_invalid_previous_state_cannot_enter_prompt(harness):
    client, captured = harness
    state = get_state(client)
    state["session_id"] = "foreign"
    response = client.post("/api/v1/intervention/smart-chat", json=payload(support_state=state))
    assert response.status_code == 200 and response.json()["support_state"] is None
    assert "本人可纠正的理解" not in captured[-1]["messages"][0]["content"]


@pytest.mark.parametrize("risk", ["high", "crisis"])
def test_support_never_overrides_existing_high_risk_escalation(harness, monkeypatch, risk):
    # ⚠️ 比赛 Demo 为模拟实现，生产环境需接入真实危机干预流程
    client, captured = harness
    import escalation.crisis as crisis
    escalations = []
    def escalate(alert):
        escalations.append(alert)
        return SimpleNamespace(status=SimpleNamespace(value="test-recorded"), alert_id="test")
    monkeypatch.setattr(crisis, "escalate", escalate)
    if risk == "high":
        monkeypatch.setattr(iv, "map_all", lambda _: {"test": SimpleNamespace(severity="重度")})
    else:
        monkeypatch.setattr(iv, "_detect_crisis", lambda _: True)
    response = client.post("/api/v1/intervention/smart-chat", json=payload())
    body = response.json()
    assert body["risk_level"] == risk and body["requires_escalation"] and not body["fallback"]
    assert body["support_state"] is None and escalations
    assert "本人可纠正的理解" not in captured[-1]["messages"][0]["content"]
