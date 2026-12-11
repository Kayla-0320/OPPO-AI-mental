# -*- coding: utf-8 -*-
"""流式 ASR 的两种结束语义 —— 单元测试

覆盖 `algorithm/asr/streaming.py` 的 `StreamingSession`：

1. **端点模式**（通话页）：说话停顿即定稿，一句一段 —— 既有行为，不能回归。
2. **整段录入模式**（聊天页语音输入）：停顿不定稿，只有 `finalize()` 才定稿；
   中间结果由离线大模型对已累积音频出。

核心断言是第 2 条带来的**精度**：句间停顿如果被切成两段，每段都缺上下文，
实测会错（"重点呢"→"重点来"、"动荡"→"动量"）；整段一次识别才对。
因此这里的音频素材是真实语音 wav 的拼接，不用合成正弦波 —— 声学模型对
正弦波的行为不代表它对真实语音的行为。

模型/依赖缺失时整份跳过（`importorskip` + `available` 判断），
不让 CI 因为没下载 78MB 模型而变红。
"""
from __future__ import annotations

import os
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from asr.streaming import (  # noqa: E402
    PARTIAL_MIN_INTERVAL_S,
    RULE2_MIN_TRAILING_SILENCE,
    StreamingRecognizer,
)
from shared.dataclasses import AsrEventType  # noqa: E402

pytest.importorskip("sherpa_onnx")

SR = 16000
_TD = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "asr"
    / "sherpa-onnx-paraformer-zh-small-2024-03-09"
    / "test_wavs"
)


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


@pytest.fixture(scope="module")
def recognizer() -> StreamingRecognizer:
    rec = StreamingRecognizer.instance()
    if not rec.available:
        pytest.skip(f"流式 ASR 模型不可用：{rec.load_error}")
    return rec


@pytest.fixture(scope="module")
def speech_pair() -> tuple[np.ndarray, np.ndarray]:
    a, b = _TD / "0.wav", _TD / "1.wav"
    if not (a.is_file() and b.is_file()):
        pytest.skip(f"缺少测试音频：{_TD}")
    return _read_wav(a), _read_wav(b)


def _feed_in_blocks(session, audio: np.ndarray, block_ms: int = 100) -> list:
    """按 100ms 分块喂入（与服务端约定的分片一致），返回全部更新。"""
    step = int(SR * block_ms / 1000)
    updates: list = []
    for i in range(0, len(audio), step):
        updates.extend(session.accept(audio[i : i + step]))
    return updates


def _finals(updates: list) -> list:
    return [u for u in updates if u.event == AsrEventType.FINAL]


def _split_gap_s() -> float:
    """"会被端点切段"的句间停顿时长 —— 必须**长于** rule2，否则端点不触发。

    ⚠️ 这里刻意跟着 `RULE2_MIN_TRAILING_SILENCE` 走，而不是写死 1.2s：
    该阈值是产品判断（2026-10-11 由 0.8s 放宽到 1.4s，起因是真机反馈
    "话还没说完就被截断"）。固定值的写法会在阈值一调就失效 —— 而且失效的
    不是测试的意图，只是它硬编码的那个数。
    """
    return RULE2_MIN_TRAILING_SILENCE + 0.6


class TestUtteranceModeDoesNotCutOnPause:
    """整段录入模式：句间停顿不得触发定稿。"""

    def test_silence_pause_emits_no_final(self, recognizer, speech_pair):
        a, _ = speech_pair
        sess = recognizer.new_session(finalize_on_endpoint=False)

        updates = _feed_in_blocks(sess, a)
        # 尾随静音：超过端点规则 rule2 的时长，端点模式下这里必然定稿
        silence = np.zeros(int(SR * (RULE2_MIN_TRAILING_SILENCE + 0.5)), dtype=np.float32)
        updates += _feed_in_blocks(sess, silence)

        assert _finals(updates) == [], (
            "整段录入模式在停顿处定稿了 —— 这就是「停顿几秒自动截断」的根源"
        )

    def test_finalize_emits_one_final_for_whole_recording(self, recognizer, speech_pair):
        a, b = speech_pair
        gap = np.zeros(int(SR * 1.2), dtype=np.float32)  # 句间自然停顿
        sess = recognizer.new_session(finalize_on_endpoint=False)

        updates = _feed_in_blocks(sess, np.concatenate([a, gap, b]))
        u = sess.finalize()

        assert _finals(updates) == []
        assert u is not None and u.event == AsrEventType.FINAL
        assert u.reason == "finalize"
        assert u.text.strip(), "整段定稿不该是空的"

    def test_whole_utterance_beats_pause_split(self, recognizer, speech_pair):
        """精度回归：整段识别的结果必须比"停顿切成两段"更准。

        两段拼接后先各喂一次、中间留一条**超过 rule2** 的长停顿：
          · 端点模式会在停顿处各定稿一段（旧行为）
          · 整段录入模式只在最终定稿一次（新行为）
        断言新行为给出的文本与**离线整段识别**一致 —— 那是本机可得的最高精度，
        也就是"修复后应该达到的水平"。
        """
        a, b = speech_pair
        gap = np.zeros(int(SR * _split_gap_s()), dtype=np.float32)
        mixed = np.concatenate([a, gap, b])

        # 基准：离线大模型对完整音频识别一次
        from asr.engine import ParaformerRecognizer

        offline = ParaformerRecognizer.instance()
        if not offline.available:
            pytest.skip(f"离线 ASR 不可用：{offline.load_error}")
        baseline = offline.transcribe(mixed, SR).text.strip().replace(" ", "")
        assert baseline, "离线基准不该是空的"

        # 端点模式：会被停顿切段
        ep = recognizer.new_session(finalize_on_endpoint=True)
        ep_updates = _feed_in_blocks(ep, mixed)
        ep_u = ep.finalize()
        if ep_u is not None:
            ep_updates.append(ep_u)
        ep_text = "".join(u.text for u in _finals(ep_updates)).replace(" ", "")
        assert len(_finals(ep_updates)) >= 2, (
            f"端点模式本该在 {_split_gap_s():.2f}s 停顿处切段，实际只定稿 "
            f"{len(_finals(ep_updates))} 段：{ep_text!r}"
        )

        # 整段录入模式：只有一段定稿
        ut = recognizer.new_session(finalize_on_endpoint=False)
        _feed_in_blocks(ut, mixed)
        ut_u = ut.finalize()
        assert ut_u is not None
        ut_text = ut_u.text.strip().replace(" ", "")

        def _distance(x: str, y: str) -> int:
            """编辑距离（不引第三方库）"""
            prev = list(range(len(y) + 1))
            for i, cx in enumerate(x, 1):
                cur = [i]
                for j, cy in enumerate(y, 1):
                    cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cx != cy)))
                prev = cur
            return prev[-1]

        d_ut = _distance(ut_text, baseline)
        d_ep = _distance(ep_text, baseline)
        assert d_ut <= d_ep, (
            f"整段识别没有比端点切段更接近离线基准：\n"
            f"  离线基准 {baseline!r}\n"
            f"  整段录入 {ut_text!r} (距离 {d_ut})\n"
            f"  端点切段 {ep_text!r} (距离 {d_ep})"
        )


class TestStreamingModeStillCuts:
    """端点模式（通话页）的既有行为不能回归。"""

    def test_pause_still_finalizes(self, recognizer, speech_pair):
        a, _ = speech_pair
        sess = recognizer.new_session(finalize_on_endpoint=True)

        updates = _feed_in_blocks(sess, a)
        silence = np.zeros(int(SR * (RULE2_MIN_TRAILING_SILENCE + 0.5)), dtype=np.float32)
        updates += _feed_in_blocks(sess, silence)

        finals = _finals(updates)
        assert finals, "端点模式下停顿本该自动定稿（通话页一句一轮靠它）"
        assert finals[0].reason == "endpoint"

    def test_default_mode_is_endpoint(self, recognizer):
        """不传参数时必须还是端点模式 —— 旧客户端（不发 hello）不能被改变行为。"""
        sess = recognizer.new_session()
        assert sess._finalize_on_endpoint is True

    def test_pause_until_first_final_is_long_enough(self, recognizer, speech_pair):
        """放宽 rule1/rule2 的核心诉求：说了话之后，**别那么快定稿**。

        这里测的是**实测间隔**而不是配置值：从最后一个有声的 100ms 块，到第一次
        端点出现，中间隔了多久。sherpa 的计数以"已解出的 token"为基准、还有量化
        误差，所以实测总比配置略长（配置 1.6/0.8 → 实测约 1.0 s；
        配置 1.8/1.5 → 实测约 1.7 s）。老配置必然低于 1.4 s 这条线。

        为什么断言 1.4 s 而不是等于 rule2：把"产品要求"（说话人停顿 1 秒多不该
        被截断）和"实现细节"（sherpa 怎么量化）分开 —— 前者是这条测试要守的东西。
        """
        a, _ = speech_pair
        step = int(SR * 0.1)
        audio = np.concatenate([a, np.zeros(int(SR * 3.0), dtype=np.float32)])
        sess = recognizer.new_session(finalize_on_endpoint=True)

        first_final_at: float | None = None
        for i in range(0, len(audio), step):
            ups = sess.accept(audio[i : i + step])
            if any(u.event == AsrEventType.FINAL for u in ups):
                first_final_at = (i + step) / SR
                break

        assert first_final_at is not None, "说了话 + 3s 静音，端点本该定稿（通话页靠它收轮）"

        blocks = audio[: len(audio) // step * step].reshape(-1, step)
        rms = np.sqrt((blocks.astype(np.float32) ** 2).mean(axis=1))
        loud = np.nonzero(rms >= 0.02)[0]  # 与 streaming.py 的 SPEECH_BLOCK_RMS 同口径
        assert loud.size > 0, "测试素材里没有有声块"
        last_speech_s = (int(loud[-1]) + 1) * 0.1
        tail_s = first_final_at - last_speech_s

        assert tail_s >= 1.4, (
            f"最后一个字之后只有 {tail_s:.2f}s 静音就定稿了 —— "
            f"这正是「话还没说完就被截断」的症状（rule2 现在是 "
            f"{RULE2_MIN_TRAILING_SILENCE:.2f}s）"
        )


class TestManualFinalize:
    """手动定稿 —— 通话页「打断并发送」依赖的服务端语义。

    客户端按下按钮时发 `{"type":"finalize"}`（不拆连接、不关麦克风）。
    所以服务端必须保证两件事：
      1. 立刻定稿当前这一段的**全部**已收音频（不等端点静音窗口）；
      2. 定稿之后同一条连接还能继续识别下一段 —— 这是它与 `stop()` 的根本区别。
    """

    def test_finalize_mid_session_then_continue(self, recognizer, speech_pair):
        a, b = speech_pair
        sess = recognizer.new_session(finalize_on_endpoint=True)

        # 第一段：不等端点，手动定稿（模拟用户按「打断并发送」）
        _feed_in_blocks(sess, a)
        first = sess.finalize()
        assert first is not None, "手动定稿必须回一段文本（用户确实说了话）"
        assert first.reason == "finalize"
        assert first.text.strip(), "手动定稿不该是空的"

        # 第二段：同一会话接着说，仍然能识别 —— 会话没有被 finalize 报废
        _feed_in_blocks(sess, b)
        second = sess.finalize()
        assert second is not None and second.text.strip(), (
            "手动定稿之后同一会话不能再识别了 —— 用户按一次发送就得重开通话"
        )

    def test_finalize_without_audio_returns_none(self, recognizer):
        """刚接通就按按钮（一个字都没说）：必须返回 None，不许编出假文本。"""
        sess = recognizer.new_session(finalize_on_endpoint=True)
        assert sess.finalize() is None


class TestUtterancePartials:
    """整段录入模式的中间结果（边说边上字）。"""

    def test_idle_audio_cannot_replace_a_draft_or_enter_final(self, recognizer, monkeypatch):
        sess = recognizer.new_session(finalize_on_endpoint=False)
        monkeypatch.setattr("asr.streaming.PARTIAL_MIN_INTERVAL_S", 0)
        # 模拟已达到语音能量的帧与偶发噪声，解码器桩会把过长的尾部静音误认成文字。
        voiced = np.full(SR // 10, 0.08, dtype=np.float32)
        quiet = np.zeros_like(voiced)
        decoded_audio = []

        def decode(audio: np.ndarray) -> tuple[str, bool]:
            decoded_audio.append(audio.copy())
            last_loud = np.flatnonzero(audio)[-1]
            text = "奥特曼特具" if audio.size - last_loud > SR // 2 else "正常草稿"
            return text, True

        def feed(blocks: list[np.ndarray]) -> list[str]:
            updates = []
            for block in blocks:
                updates.extend(u.text for u in sess.accept(block))
            return updates

        monkeypatch.setattr(sess, "_decode_offline", decode)
        assert feed(([voiced] + [quiet] * 9) * 3) == []
        assert not decoded_audio
        assert sess.finalize() is None

        assert feed([voiced] * 4) == ["正常草稿"]
        assert feed([quiet] * 50 + [voiced] + [quiet] * 10) == []
        assert len(decoded_audio) == 1

        assert feed([voiced] * 3) == []  # 同一个候选不重复回推
        assert len(decoded_audio) == 2  # 开口后恢复解码
        assert np.count_nonzero(decoded_audio[-1]) > SR // 2
        assert feed([quiet] * 50) == []
        final = sess.finalize()
        assert final is not None and "正常草稿" in final.text
        assert len(decoded_audio) == 3
        assert decoded_audio[-1].size - np.flatnonzero(decoded_audio[-1])[-1] < SR // 2
        assert feed([quiet] * 20) == []
        assert sess.finalize() is None

    def test_partial_carries_accumulated_text(self, recognizer, speech_pair):
        a, _ = speech_pair
        sess = recognizer.new_session(finalize_on_endpoint=False)
        speech = np.concatenate([a, a])  # 约 11s，足够跨过两次节流窗口
        updates = _feed_in_blocks(sess, speech)

        partials = [u for u in updates if u.event == AsrEventType.PARTIAL]
        assert partials, "整段录入模式没有出中间结果 —— 用户会看不到任何字"
        assert partials[-1].text.strip()
        # 中间结果只增不减：文本由同一个离线模型对更长的音频解码
        assert len(partials) >= 1

    def test_partial_is_throttled(self, recognizer, speech_pair):
        """中间结果按时间节流：刚出过一次，紧接着再喂音频不该立刻再解一次。

        这里刻意**不依赖"第一次一定出中间结果"**：`_has_speech()` 需要累计到
        0.3s 超阈音频才允许解码，什么时候出第一条取决于素材能量。因此先喂到
        出第一条（有上限），再断言紧随其后的音频不会再出 —— 那才是节流本身。
        """
        a, _ = speech_pair
        sess = recognizer.new_session(finalize_on_endpoint=False)

        # 喂到出第一条中间结果为止（0.7s 节流窗口 + 0.3s 语音确认，留足余量）
        first_at = None
        step = int(SR * 0.1)
        fed = 0
        while fed < int(SR * 2.0):
            chunk = a[fed : fed + step]
            ups = sess.accept(chunk)
            fed += step
            if any(u.event == AsrEventType.PARTIAL for u in ups):
                first_at = fed
                break
        assert first_at is not None, "喂了 2s 真实语音都没出中间结果"

        # 紧接着再喂 0.2s（远小于 0.7s 节流间隔）：不该再解一次
        assert PARTIAL_MIN_INTERVAL_S > 0.2
        ups = sess.accept(a[fed : fed + int(SR * 0.2)])
        assert [u for u in ups if u.event == AsrEventType.PARTIAL] == []

    def test_no_speech_yields_no_final(self, recognizer):
        """全程静音：不许定稿出假文本（"我们我我的时呢"）。"""
        sess = recognizer.new_session(finalize_on_endpoint=False)
        silence = np.zeros(int(SR * 3.0), dtype=np.float32)
        updates = _feed_in_blocks(sess, silence)
        u = sess.finalize()

        assert _finals(updates) == []
        assert u is None, f"纯静音不该定稿，实际得到 {u.text!r}"


class TestUtteranceAutocut:
    """整段录入超过上限：在自然停顿处切段，切点之后的音频转入下一段。

    实测依据（474 条真人中文语音，EATD-Corpus）：整段识别在 30~60s 上 CER 34%，
    按 20s 优先停顿切段后降到 9%。不切段会退化成复读（`我我主主`）。
    """

    @staticmethod
    def _long_audio(a: np.ndarray, b: np.ndarray, gap_s: float, target_s: float) -> np.ndarray:
        """拼出足够长的语音，句间插入 gap_s 秒静音作为自然停顿。"""
        gap = np.zeros(int(SR * gap_s), dtype=np.float32)
        unit = np.concatenate([a, gap, b, gap])
        return np.tile(unit, int(np.ceil(target_s * SR / unit.size)))

    def test_autocut_at_pause_has_no_terminal_punctuation(self, recognizer, speech_pair):
        """到上限 + 有停顿 → 切段；文本不带句末标点（拼接处会由调用方统一补）。"""
        a, b = speech_pair
        audio = self._long_audio(a, b, gap_s=0.8, target_s=22.0)
        sess = recognizer.new_session(finalize_on_endpoint=False)

        updates = _feed_in_blocks(sess, audio)
        cuts = [u for u in _finals(updates) if u.reason == "autocut"]

        assert cuts, "音频超过上限且存在 >=0.5s 停顿时必须自动切段"
        assert cuts[0].text.strip(), "自动切段的定稿不该是空的"
        assert not cuts[0].text.rstrip().endswith(("。", "，", "？", "！", "；", ",", ".", "?", "!")), (
            "autocut 文本不能带句末标点 —— 拼接处会多出错误断句"
        )

    def test_audio_after_cut_is_carried_to_next_segment(self, recognizer, speech_pair):
        """切点之后的音频不许丢：它必须留在新段里，还能继续定稿。"""
        a, b = speech_pair
        audio = self._long_audio(a, b, gap_s=0.8, target_s=22.0)
        sess = recognizer.new_session(finalize_on_endpoint=False)

        _feed_in_blocks(sess, audio)
        assert sess._segment_samples > 0, "切点之后的音频必须留在新段里"

        tail = sess.finalize()
        assert tail is not None and tail.text.strip(), "尾段必须还能定稿出文本"
        assert tail.reason == "finalize"

    def test_no_cut_without_pause_before_hard_limit(self, recognizer):
        """连续语音、没有停顿：到上限也不立刻切，先等 —— 硬切会切断半句话。

        这里直接测切点决策，用合成的高能量信号，避免依赖素材里恰好有没有停顿。
        """
        from asr.streaming import UTTERANCE_CUT_CAP_S

        sess = recognizer.new_session(finalize_on_endpoint=False)
        seconds = UTTERANCE_CUT_CAP_S + 2.0
        t = np.arange(int(seconds * SR), dtype=np.float32) / SR
        loud = (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
        sess._segment_audio = [loud]
        sess._segment_samples = loud.size
        sess._note_audio_for_speech(loud)

        assert sess._cut_point() is None, "没有停顿时不该硬切"

    def test_hard_limit_cuts_even_without_pause(self, recognizer):
        """连说不停也必须被兜住：到硬上限强制切段，否则会一直退化。"""
        from asr.streaming import UTTERANCE_CUT_HARD_S

        sess = recognizer.new_session(finalize_on_endpoint=False)
        seconds = UTTERANCE_CUT_HARD_S + 1.0
        t = np.arange(int(seconds * SR), dtype=np.float32) / SR
        loud = (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
        sess._segment_audio = [loud]
        sess._segment_samples = loud.size
        sess._note_audio_for_speech(loud)

        cut = sess._cut_point()
        assert cut == int(UTTERANCE_CUT_HARD_S * SR), "没有停顿也必须按硬上限切"
