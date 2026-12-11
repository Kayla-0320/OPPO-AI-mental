# -*- coding: utf-8 -*-
"""本地流式语音识别 —— sherpa-onnx streaming zipformer（中文，CPU）

与 `engine.py`（离线整段 Paraformer）的分工：
    engine.py     整段识别：VAD 攒完一句再送，延迟 = 句末 + ~40ms，准一点
    本模块         流式识别：边说边出字，延迟 ~200-300ms，像手机语音输入

为什么换流式：非流式模型（OfflineRecognizer）物理上出不了中间结果 ——
必须先攒完整段才能解码。要做到"边说边出字"，模型本身必须是 Online 的。

模型选择：
    `sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23`，共 25.8 MB，中文专用。
    对比 streaming-paraformer-bilingual-zh-en（226 MB）与
    streaming-zipformer-bilingual-zh-en（189 MB），这个体积小一个数量级，
    实测每 100ms 音频块解码 1.6 ms（RTF≈0.016），完全跟得上实时。

端点检测（定稿时机）：
    sherpa-onnx 内置三条规则，构造时配置：
        rule1  一直没有语音时，静音多久算一段        → 2.0s
        rule2  说过话之后，静音多久定稿              → 1.8s
        rule3  单段最长，防止无限增长                → 15s
    实测（1.6/0.8 那一版）：5.15s 语音 + 尾部静音，端点在 5.90s 触发，
    即静音 0.75s 后定稿 —— 就是这个"太快"促成了现在的放宽。
    rule1/rule2 从 1.6/0.8 放宽到 2.0/1.8 的原因、以及"有效阈值 ≈
    `min(rule1, rule2)`"这条实测结论，见 `RULE2_MIN_TRAILING_SILENCE` 的注释；
    两条都可用 `ASR_RULE{1,2}_SILENCE_S` 环境变量覆盖，便于真机调手感，
    复测用 `algorithm/tools/measure_endpoint_rules.py`。
    端点只对**端点模式**（通话页）生效，聊天页的整段录入不看它。

线程模型：
    每个 WebSocket 连接一个 `StreamingSession`（各持一条 OnlineStream）；
    `OnlineRecognizer` 进程内共享。onnxruntime 的会话对并发 Run() 是安全的，
    per-stream 状态在 stream 对象里，因此不同会话可以并发解码，不需要全局锁。
    模型加载本身加锁（只做一次）。
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np

from asr.engine import ParaformerRecognizer
from asr.punctuation import PunctuationRestorer
from shared.dataclasses import AsrEngine, AsrEventType, StreamingAsrUpdate

logger = logging.getLogger(__name__)

# ── 模型 ────────────────────────────────────────────────────────────────────
STREAMING_MODEL_NAME = "sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23"
ENCODER_FILE = "encoder-epoch-99-avg-1.int8.onnx"
DECODER_FILE = "decoder-epoch-99-avg-1.int8.onnx"
JOINER_FILE = "joiner-epoch-99-avg-1.int8.onnx"
TOKENS_FILE = "tokens.txt"

STREAMING_REQUIRED_FILES = (ENCODER_FILE, DECODER_FILE, JOINER_FILE, TOKENS_FILE)

SAMPLE_RATE = 16000
FEATURE_DIM = 80

#: 定稿纠错的最短音频：太短的片段复识别收益低，还白付一次推理
MIN_REFINE_SAMPLES = int(SAMPLE_RATE * 0.5)

# ── 端点规则（秒）────────────────────────────────────────────────────────────
def _env_float(name: str, default: float) -> float:
    """从环境变量读一个正浮点数；缺失/非法/非正时回落默认值（并留一条日志）。

    只给端点规则用：通话的手感（"停顿多久才算说完"）必须在**真机上调**，
    而调一次就改代码、重启、重测的循环太慢。非法值不抛异常 ——
    一个打错的环境变量不该让整个 ASR 服务起不来。
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("[ASR:stream] %s=%r 不是数字，用默认值 %.2fs", name, raw, default)
        return default
    if value <= 0:
        logger.warning("[ASR:stream] %s=%r 非正数，用默认值 %.2fs", name, raw, default)
        return default
    logger.info("[ASR:stream] %s=%s（覆盖默认 %.2fs）", name, value, default)
    return value


RULE1_MIN_TRAILING_SILENCE = _env_float("ASR_RULE1_SILENCE_S", 2.0)  # 一直没有语音：静音多久算一段
#: 说过话之后：静音多久定稿。**通话页唯一的"说完了一句"判据**。
#:
#: ## 为什么从 0.8 s 放到 1.8 s
#:
#: 真机反馈是"话还没说完就被截断了"。实测（`algorithm/tools/measure_endpoint_rules.py`，
#: sherpa-onnx 1.13 + 本机 streaming-zipformer-zh-14M，真实语音 wav 逐 100 ms 喂入）：
#:
#: ```
#:   rule1/rule2 = 1.6/0.8  →  尾随静音 1.00 s 定稿；句中停 0.8 s 被切开  ← 改之前
#:   rule1/rule2 = 1.8/1.5  →  尾随静音 1.70 s 定稿；句中停 0.8 s 仍被切开
#:   rule1/rule2 = 2.0/1.8  →  尾随静音 2.00 s 定稿；句中停 0.8 s 保住了  ← 现在这组
#: ```
#:
#: ⚠️ **有效阈值 ≈ `min(rule1, rule2)`**（这一版 sherpa 里两条规则在"说过话之后"
#: 都会生效）：只把 rule2 调到 2.4、rule1 留在 1.6，实测仍然只有 1.7 s。
#: 所以两条必须一起定，改的时候别只看 rule2 —— 上一轮就是只调了 rule2。
#:
#: ## 代价，以及为什么可以接受
#:
#: 用户说完之后要等约 2 s 才开始接话（端点定稿 → 送 SSE），
#: 加上 LLM/TTS 的首声预算，整段轮次间隔因此比 `voice_call_research.md` §3
#: 建议的 300~600 ms 长得多 —— 这是**产品判断，刻意压过了研究文档的建议**：
#: 中文口语里"我想想……然后……"式的思考停顿普遍 0.6~1.2 s，把它判成句末会让
#: 用户当场重复一遍，而"被截断"比"被多等半秒"更伤"我在被听见"的体验。
#:
#: **急着说下一句的人有「打断并发送」按钮**（通话页控制栏）：它立刻停播 +
#: 立刻定稿，完全跳过这条等待。自动判停因此可以保守，不必为了快而牺牲完整。
#:
#: 可用 `ASR_RULE2_SILENCE_S`（秒）在不改代码的前提下继续调手感 —— 改完
#: 用 `algorithm/tools/measure_endpoint_rules.py` 复测，别凭感觉。
#: 注意：它只影响**端点模式**（通话页，`finalize_on_endpoint=True`）；
#: 聊天页的整段录入模式从不看端点（见 `accept()` 的分支）。
RULE2_MIN_TRAILING_SILENCE = _env_float("ASR_RULE2_SILENCE_S", 1.8)
RULE3_MIN_UTTERANCE_LENGTH = 15.0  # 单段最长

# ── 整段录入模式（聊天页语音输入）────────────────────────────────────────────
#: 中间结果（边说边上字）的最小刷新间隔
PARTIAL_MIN_INTERVAL_S = 0.7
#: 两次中间结果之间至少要新增这么多音频，避免同一段音频反复解码
PARTIAL_MIN_NEW_AUDIO_S = 0.4
#: 中间结果最多解码到多长：更长的音频中间结果收益低，纯烧 CPU
PARTIAL_MAX_AUDIO_S = 30.0
#: 一次定稿最多解码多长音频（超出只取尾部，避免异常长的连接把内存吃光）
FINALIZE_MAX_AUDIO_S = 300.0
#: 判定"这段音频里确实有人在说话"的单块能量阈值（100ms 块 RMS）
SPEECH_BLOCK_RMS = 0.02
#: 需要多少个 100ms 块超阈才算有语音（0.3s）
SPEECH_MIN_BLOCKS = 3
#: 块长（样本数）：16kHz × 100ms，与前端 worklet 一致
SPEECH_BLOCK_SAMPLES = SAMPLE_RATE // 10
#: 聊天录入中，超阈块须集中在半秒内，避免零散的碰麦声累计成语音。
UTTERANCE_SPEECH_WINDOW_SAMPLES = 5 * SPEECH_BLOCK_SAMPLES
#: 末尾保留少量低能量音频，避免把轻声尾音和辅音一并裁掉。
UTTERANCE_TAIL_SAMPLES = SAMPLE_RATE // 4

# ── 整段录入的自动切段（长句退化治理）────────────────────────────────────────
#: 单段音频的上限（秒）。到达这个长度就找停顿切段，切点之后的音频转入下一段。
#:
#: 为什么需要它：离线 Paraformer 在长输入上会整句丢失甚至复读退化
#: （实测 51s 英文段输出 `the the the the mat mat`、49s 中文段输出 `我我主主`）。
#: 在 474 条真人中文语音（EATD-Corpus）上的对照实验：
#:
#:   时长        整段 CER   20s 切段（优先停顿）
#:   20–30s      14.16%     9.78%
#:   30–60s      33.97%     8.98%
#:   ≥60s        30.95%     6.22%
#:   全部        19.08%     8.76%
#:
#: 以"CER > 15%（用户会觉得这句明显错了）"的条数计，从 123 条降到 96 条。
#: 代价：被切的 126 条里 16 条变差超过 2 个百分点，中位 +3.4 —— 且这些样本
#: 原本 CER 中位只有 5.5%，属于"本来就不错、切了略退"；收益侧最大的一条降了 98 点。
#:
#: 可用 `ASR_UTTERANCE_CUT_S` 覆盖（秒）；设为 0 或负数即关闭自动切段。
UTTERANCE_CUT_CAP_S = _env_float("ASR_UTTERANCE_CUT_S", 20.0)
#: 切段时回看多久找自然停顿（秒）。只在最后这几秒里挑切点，更早的停顿
#: 意味着要多丢一点音频，不值当。
UTTERANCE_CUT_LOOKBACK_S = 3.0
#: 判为"停顿"所需的最短静音（秒）。取 0.5s：中文口语的换气/思考停顿多在
#: 0.3~0.6s，太短会被句中停顿骗到，太长则常常找不到。
UTTERANCE_CUT_MIN_PAUSE_S = 0.5
#: 找不到停顿时的硬上限（秒）。**兜底用，不是首选**。
#:
#: 没有它就存在一个死结：`_accumulated()` 会把尾部静音裁到只剩 0.25s，所以
#: "刚停下来的那段静音"本身凑不满 0.5s 的停顿判据 —— 停顿必须后面又接上语音
#: 才看得见。如果用户连说不停，就永远等不到切点，长句退化照样发生。
#: 到这条线就硬切，虽会切断半句，但总好过整段崩成复读。
UTTERANCE_CUT_HARD_S = 30.0
#: 切点扫描的帧长（样本）：20ms，比 100ms 块更细，切点能落在停顿中段。
CUT_FRAME_SAMPLES = SAMPLE_RATE // 50

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_MODEL_ROOT = _REPO_ROOT / "algorithm" / "models" / "asr"


def _usable(d: Path) -> bool:
    """目录是否含全部必需文件"""
    return d.is_dir() and all((d / f).is_file() for f in STREAMING_REQUIRED_FILES)


def resolve_streaming_model_dir(explicit: Optional[str | Path] = None) -> Optional[Path]:
    """定位流式模型目录。

    查找顺序：
        1. 显式传入
        2. 环境变量 ``ASR_STREAMING_MODEL_DIR``
        3. ``<repo>/algorithm/models/asr/<STREAMING_MODEL_NAME>``
        4. ``<repo>/algorithm/models/asr/`` 下第一个含全部必需文件的子目录

    Returns:
        可用目录；找不到返回 None（调用方据此上报「不可用」，不静默降级）。
    """
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("ASR_STREAMING_MODEL_DIR")
    if env:
        candidates.append(Path(env))
    candidates.append(_DEFAULT_MODEL_ROOT / STREAMING_MODEL_NAME)

    for c in candidates:
        if _usable(c):
            return c

    root = _DEFAULT_MODEL_ROOT
    if root.is_dir():
        for sub in sorted(root.iterdir()):
            if _usable(sub):
                return sub
    return None


class StreamingRecognizer:
    """`OnlineRecognizer` 的进程级单例（懒加载）"""

    _instance: Optional["StreamingRecognizer"] = None
    _instance_lock = threading.Lock()

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self.model_dir = model_dir if model_dir is not None else resolve_streaming_model_dir()
        self._recognizer = None
        self._load_error: str = ""

    @classmethod
    def instance(cls) -> "StreamingRecognizer":
        """取得进程级单例"""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @property
    def available(self) -> bool:
        """模型目录存在且引擎可加载"""
        if self.model_dir is None:
            return False
        return self.load()

    @property
    def load_error(self) -> str:
        """最近一次加载失败原因"""
        return self._load_error

    @property
    def engine(self) -> AsrEngine:
        """当前实际可用的引擎标识"""
        return AsrEngine.ZIPFORMER_STREAMING if self.available else AsrEngine.UNAVAILABLE

    def load(self) -> bool:
        """懒加载模型；返回是否可用"""
        if self._recognizer is not None:
            return True
        with self._instance_lock:
            if self._recognizer is not None:
                return True
            if self.model_dir is None:
                self._load_error = (
                    f"未找到流式 ASR 模型目录。请运行 "
                    f"`python algorithm/tools/download_asr_model.py "
                    f"--preset streaming-zipformer-zh-14m`，"
                    f"或设置 ASR_STREAMING_MODEL_DIR 指向含 {STREAMING_REQUIRED_FILES} 的目录。"
                )
                logger.warning("[ASR:stream] %s", self._load_error)
                return False
            try:
                import sherpa_onnx  # 延迟导入：未装 sherpa-onnx 时服务仍可启动
            except ImportError as exc:
                self._load_error = f"未安装 sherpa-onnx：{exc}"
                logger.warning("[ASR:stream] %s", self._load_error)
                return False

            try:
                t0 = time.perf_counter()
                md = self.model_dir
                self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                    tokens=str(md / TOKENS_FILE),
                    encoder=str(md / ENCODER_FILE),
                    decoder=str(md / DECODER_FILE),
                    joiner=str(md / JOINER_FILE),
                    num_threads=min(4, os.cpu_count() or 2),
                    sample_rate=SAMPLE_RATE,
                    feature_dim=FEATURE_DIM,
                    enable_endpoint_detection=True,
                    rule1_min_trailing_silence=RULE1_MIN_TRAILING_SILENCE,
                    rule2_min_trailing_silence=RULE2_MIN_TRAILING_SILENCE,
                    rule3_min_utterance_length=RULE3_MIN_UTTERANCE_LENGTH,
                    decoding_method="greedy_search",
                    provider="cpu",
                )
                logger.info(
                    "[ASR:stream] 流式 zipformer 加载完成（%.0f ms）：%s",
                    (time.perf_counter() - t0) * 1000,
                    md.name,
                )
                self._load_error = ""
                return True
            except Exception as exc:  # noqa: BLE001 —— 加载失败必须可诊断
                self._recognizer = None
                self._load_error = f"流式 zipformer 加载失败：{exc}"
                logger.exception("[ASR:stream] %s", self._load_error)
                return False

    def new_session(self, finalize_on_endpoint: bool = True) -> Optional["StreamingSession"]:
        """为一条新连接创建会话；引擎不可用时返回 None

        Args:
            finalize_on_endpoint: True = 说话停顿即自动定稿（通话页，一句一轮）；
                False = 整段录入（聊天页语音输入），只有用户主动结束才定稿。
        """
        if not self.load():
            return None
        return StreamingSession(
            self._recognizer, self.engine, finalize_on_endpoint=finalize_on_endpoint
        )

    def status(self) -> dict[str, object]:
        """供 /asr/status 与调试端点使用的状态摘要"""
        ok = self.load() if self.model_dir is not None else False
        return {
            "available": ok,
            "engine": self.engine.value,
            "model_dir": str(self.model_dir) if self.model_dir else None,
            "model_name": self.model_dir.name if self.model_dir else None,
            "sample_rate": SAMPLE_RATE,
            "endpoint_rules": {
                "rule1_trailing_silence_s": RULE1_MIN_TRAILING_SILENCE,
                "rule2_trailing_silence_s": RULE2_MIN_TRAILING_SILENCE,
                "rule3_max_utterance_s": RULE3_MIN_UTTERANCE_LENGTH,
            },
            "error": self._load_error,
        }


class StreamingSession:
    """一条流式识别会话 —— 对应一个 WebSocket 连接。

    两种结束语义（由 `finalize_on_endpoint` 选择）：

    **端点模式**（`finalize_on_endpoint=True`，通话页）
        说话停顿即自动定稿，一句一轮。用法：
            sess = recognizer.new_session()
            for chunk in mic_chunks:
                for upd in sess.accept_pcm16(chunk):
                    push_to_client(upd)
            upd = sess.finalize()             # 挂断时的残余

    **整段录入模式**（`finalize_on_endpoint=False`，聊天页语音输入）
        说话停顿**不定稿**，整段音频一直累积；中间结果改由离线大模型对已累积的
        音频周期性解码（边说边上字），只有用户主动结束才定稿。
        为什么：12s、句间停顿 1.2s 的实测里，端点切段的每一段都错
        （"重点呢"→"重点来"、"动荡"→"动量"），整段识别则全对 —— 见
        `tools/_probe_asr_mode.py`。断句不是识别需求，只是通话页的交互需求。
    """

    def __init__(
        self,
        recognizer,
        engine: AsrEngine = AsrEngine.ZIPFORMER_STREAMING,
        *,
        finalize_on_endpoint: bool = True,
    ) -> None:
        self._rec = recognizer
        self._engine = engine
        self._finalize_on_endpoint = finalize_on_endpoint
        self._stream = None
        self._last_text = ""
        self._segment_samples = 0   # 当前这一段已喂入的样本数（端点后归零）
        self._total_samples = 0     # 本次连接累计
        # 当前这一段的原始波形，用于定稿时交给离线大模型复识别。
        # 端点模式下每个端点后清空；整段录入模式下从开始累积到结束。
        # 内存代价：60s × 16kHz × float32 ≈ 3.8 MB/连接，可接受。
        self._segment_audio: list[np.ndarray] = []

        # ── 整段录入模式的中间结果节流 ──
        self._last_partial_at = 0.0
        self._partial_audio_samples = 0
        self._partial_speech_end = 0
        self._speech_blocks = 0
        self._rms_carry = np.zeros(0, dtype=np.float32)
        self._recent_loud_blocks: deque[int] = deque(maxlen=SPEECH_MIN_BLOCKS)
        self._speech_end_sample = 0
        #: 上一次中间结果文本来自离线模型，因此 `self._stream` 的上下文是"另一条路"，
        #: 定稿时必须用离线结果，否则会回退到较差的流式文本。
        self._prefer_offline = False

    # ---- 内部 ----
    def _ensure_stream(self):
        """确保本段有流。**不清音频缓冲** —— 见 `_start_new_segment`。"""
        if self._stream is None:
            self._stream = self._rec.create_stream()
            self._last_text = ""
            self._prefer_offline = False
            self._last_partial_at = 0.0
            self._partial_audio_samples = 0
            self._partial_speech_end = 0
        return self._stream

    def _start_new_segment(self) -> None:
        """开一段全新的音频：清空这一段的波形与计数（端点定稿后调用）。

        ⚠️ 与 `_ensure_stream` 分开是必须的：整段录入模式下音频是**先 append
        再建流**，若建流顺带清缓冲，第一块音频会被当场抹掉。
        """
        self._stream = None
        self._last_text = ""
        self._segment_samples = 0
        self._segment_audio = []
        self._prefer_offline = False
        self._speech_blocks = 0
        self._rms_carry = np.zeros(0, dtype=np.float32)
        self._recent_loud_blocks.clear()
        self._speech_end_sample = 0

    def _decode_offline(self, audio: np.ndarray) -> tuple[str, bool]:
        """用离线大模型解码一段音频。

        Returns:
            (文本, 本次是否真的用上了离线模型)。
            区分这两种失败很重要：不可用时要回落流式结果并留痕，而"模型在、
            只是这段没解出字"不该被当成模型缺失。
        """
        try:
            rec = ParaformerRecognizer.instance()
        except Exception:  # noqa: BLE001 —— 离线模型不可用不应影响识别链路
            return "", False
        if not rec.available:
            return "", False
        try:
            result = rec.transcribe(audio, SAMPLE_RATE)
        except Exception:  # noqa: BLE001 —— 解码异常不能让整条链路失败
            logger.exception("[ASR:stream] 离线解码异常")
            return "", False
        if result.error:
            logger.info("[ASR:stream] 离线解码失败：%s", result.error)
            return "", False
        return (result.text or ""), True

    def _refine(self, stream_text: str) -> tuple[str, AsrEngine, bool]:
        """定稿后处理流水线：离线复识别纠错 → 标点恢复。

        两段都可失败而不影响定稿：
          * 离线模型缺失 → 保留流式文本
          * 标点模型缺失 → 保留无标点文本
        任一环节都不会把文本变成空。
        """
        text, engine, refined = self._refine_asr(stream_text)
        # 两个 ASR 模型都不输出标点，定稿时补一次（实测 1~5 ms）
        return PunctuationRestorer.instance().restore(text), engine, refined

    def _refine_asr(self, stream_text: str) -> tuple[str, AsrEngine, bool]:
        """定稿纠错：把整段音频交给离线大模型（78 MB Paraformer）重新识别。

        为什么值得做：流式用的是 14M 小模型（低延迟的代价是精度），离线用的是
        78 MB 模型，实测同一段音频后者更准，而且整段一次性解码能保住被停顿切开
        会丢掉的上下文（"动荡"→"动量"）。两个模型都已加载，纠错只是多一次
        RTF≈0.008 的推理（12 秒音频约 90 ms），发生在定稿那一刻。

        `_prefer_offline`：中间结果已经用离线模型出过文本时，即使这次离线解码
        失败也不能回落到流式文本 —— 那会让用户看到刚上屏的字被换成另一句。

        Returns:
            (文本, 实际产出该文本的引擎, 是否用上了离线模型)。
        """
        if self._segment_samples < MIN_REFINE_SAMPLES:
            return stream_text, self._engine, self._prefer_offline

        # 没有人说话就不要解码：纯静音会被模型编出一句流利的假话
        # （实测 3s 数字静音 →「我们我我的我啊。」），绝不能让它进输入框
        if not self._has_speech():
            logger.info("[ASR:stream] 本段未检测到语音（%.2fs），跳过识别",
                        self._segment_samples / SAMPLE_RATE)
            return "", AsrEngine.PARAFORMER, True

        audio = self._accumulated()
        if audio is None:
            return stream_text, self._engine, self._prefer_offline

        limit = int(FINALIZE_MAX_AUDIO_S * SAMPLE_RATE)
        if audio.size > limit:
            logger.warning(
                "[ASR:stream] 本段音频 %.1fs 超过上限 %.0fs，只取尾部解码",
                audio.size / SAMPLE_RATE,
                FINALIZE_MAX_AUDIO_S,
            )
            audio = audio[-limit:]

        text, used_offline = self._decode_offline(audio)
        if not used_offline:
            # 离线不可用：如实回落，并在日志里留痕
            logger.info("[ASR:stream] 离线复识别不可用，使用流式结果")
            return stream_text, self._engine, self._prefer_offline
        if not text:
            # 模型在、但整段没解出字。若中间结果也是离线出的，说明流式那条路
            # 根本没收过音频（整段录入模式不喂流式模型），此时回落到 `stream_text`
            # 等于把用户说的话整段丢掉 —— 宁可返回空（前端会当成"没说话"）。
            if self._prefer_offline:
                return "", AsrEngine.PARAFORMER, True
            return stream_text, self._engine, False

        if text != stream_text:
            logger.debug("[ASR:stream] 定稿纠错: %r -> %r", stream_text, text)
        return text, AsrEngine.PARAFORMER, True

    def _drain(self) -> float:
        """把当前可解码的帧全部解掉，返回耗时（毫秒）"""
        t0 = time.perf_counter()
        stream = self._stream
        while self._rec.is_ready(stream):
            self._rec.decode_stream(stream)
        return (time.perf_counter() - t0) * 1000.0

    def _accumulated(self, max_seconds: float | None = None) -> np.ndarray | None:
        """取用于解码的波形，聊天录入保留句间音频并限制尾部静音。"""
        if not self._segment_audio:
            return None
        try:
            audio = np.concatenate(self._segment_audio)
        except ValueError:
            return None
        if not self._finalize_on_endpoint:
            audio = audio[: self._speech_end_sample + UTTERANCE_TAIL_SAMPLES]
        if max_seconds is not None:
            limit = int(max_seconds * SAMPLE_RATE)
            if audio.size > limit:
                audio = audio[-limit:]
        return audio

    def _has_speech(self) -> bool:
        """本段是否达到语音能量门限（至少 SPEECH_MIN_BLOCKS 个 100ms 块超阈）。

        为什么需要它：声学模型**不是**"有没有人说话"的判别器 —— 把纯静音喂给
        离线 Paraformer，它会解码出一句流利的假话（实测 3s 数字静音 →
        「我们我我的我啊。」）。整段录入模式下音频是由用户点结束才定稿的，
        误点/开麦不说话都会走到这里，所以定稿前必须自己判一次有没有语音，
        不能指望模型吐空串。

        阈值标定见 `tools/_probe_asr_energy.py`：真人语音块 RMS 峰值 0.20~0.23、
        -35dBFS 白噪 0.018，取 0.02 作单块阈值并要求 3 块（0.3s）超阈 ——
        随机底噪不会连着 3 块超阈，而真实语音有 10 倍余量。
        """
        if self._finalize_on_endpoint:
            return self._speech_blocks >= SPEECH_MIN_BLOCKS
        return self._speech_end_sample > 0

    def _note_audio_for_speech(self, samples: np.ndarray) -> None:
        """通话累计超阈块，聊天录入记录最近确认有语音的位置。"""
        if samples.size:
            self._rms_carry = np.concatenate([self._rms_carry, samples])
        n_blocks = self._rms_carry.size // SPEECH_BLOCK_SAMPLES
        if n_blocks == 0:
            return
        blocks = self._rms_carry[: n_blocks * SPEECH_BLOCK_SAMPLES].reshape(
            n_blocks, SPEECH_BLOCK_SAMPLES
        )
        rms = np.sqrt((blocks.astype(np.float32) ** 2).mean(axis=1))
        loud = rms >= SPEECH_BLOCK_RMS
        if self._finalize_on_endpoint:
            self._speech_blocks += int(loud.sum())
        else:
            block_start = self._segment_samples - self._rms_carry.size
            for index in np.flatnonzero(loud):
                end = block_start + (int(index) + 1) * SPEECH_BLOCK_SAMPLES
                self._recent_loud_blocks.append(end)
                if (
                    len(self._recent_loud_blocks) == SPEECH_MIN_BLOCKS
                    and end - self._recent_loud_blocks[0] < UTTERANCE_SPEECH_WINDOW_SAMPLES
                ):
                    self._speech_end_sample = end
        self._rms_carry = self._rms_carry[n_blocks * SPEECH_BLOCK_SAMPLES :].copy()

    def _utterance_partials(self) -> list["StreamingAsrUpdate"]:
        """整段录入模式：用离线大模型对已累积音频出中间结果（边说边上字）。

        刻意**不用**流式模型出中间结果：一是要 25MB 的 zipformer 与 78MB 的
        Paraformer 同时常驻（本机实测会撞上 OpenBLAS 内存分配失败），二是长停顿会
        把流式解码状态原地拖坏。离线模型对 12s 音频只要 ~90ms，节流到 0.7s 一次
        完全跟得上，而且中间结果与最终定稿出自同一个模型，上屏的字不会在定稿时
        被整句换掉。
        """
        now = time.monotonic()
        # 只有新增的语音证据值得重解码，单独增加静音会让模型改写原有草稿。
        if self._speech_end_sample <= self._partial_speech_end:
            return []
        if now - self._last_partial_at < PARTIAL_MIN_INTERVAL_S:
            return []
        if self._segment_samples - self._partial_audio_samples < int(
            PARTIAL_MIN_NEW_AUDIO_S * SAMPLE_RATE
        ):
            return []

        audio = self._accumulated(PARTIAL_MAX_AUDIO_S)
        if audio is None:
            return []

        self._last_partial_at = now
        self._partial_audio_samples = self._segment_samples
        self._partial_speech_end = self._speech_end_sample
        text, decoded = self._decode_offline(audio)
        if not decoded:
            # 离线模型不可用：本会话不再重复尝试（每次都重新加载只会白烧 CPU）
            self._prefer_offline = False
            return []
        # 离线模型不出标点，但中间结果会随音频增长被整体替换，不值得每 0.7s 补一次标点
        if not text or text == self._last_text:
            return []
        self._last_text = text
        self._prefer_offline = True
        return [
            StreamingAsrUpdate(
                event=AsrEventType.PARTIAL,
                text=text,
                elapsed_ms=self._segment_samples / SAMPLE_RATE * 1000.0,
                latency_ms=0.0,
                engine=AsrEngine.PARAFORMER,
            )
        ]

    def _cut_point(self) -> Optional[int]:
        """在本段已累积的音频里挑一个自然停顿作为切点，返回段内样本索引。

        只在段长超过 :data:`UTTERANCE_CUT_CAP_S` 时才被调用。回看最后
        :data:`UTTERANCE_CUT_LOOKBACK_S` 秒，取**最靠后**且静音长度达到
        :data:`UTTERANCE_CUT_MIN_PAUSE_S` 的那一段的中点 —— 尽量把切点往后推，
        少丢内容；取中点则让切点落在停顿正中间，两边都留够余量。

        Returns:
            切点样本索引；未到上限、或找不到停顿且未到硬上限时返回 None。

        ⚠️ 找不到停顿时刻意**先等**：硬切会把半句话切断，实验里 20s 强制切分
        让 20~30s 那批录音中约 1/6 变差。但也不能无限等 —— 见
        :data:`UTTERANCE_CUT_HARD_S` 的兜底说明。
        """
        if UTTERANCE_CUT_CAP_S <= 0:
            return None
        if self._segment_samples < int(UTTERANCE_CUT_CAP_S * SAMPLE_RATE):
            return None

        audio = self._accumulated()
        if audio is not None and audio.size:
            cut = self._last_pause_cut(audio)
            if cut is not None:
                return cut

        # 兜底：等不到停顿就按硬上限切，否则会一直退化下去
        hard = int(UTTERANCE_CUT_HARD_S * SAMPLE_RATE)
        if hard > 0 and self._segment_samples >= hard:
            logger.info(
                "[ASR:stream] %.1fs 内未找到停顿，按硬上限 %.0fs 强制切段",
                self._segment_samples / SAMPLE_RATE, UTTERANCE_CUT_HARD_S,
            )
            return hard
        return None

    def _last_pause_cut(self, audio: np.ndarray) -> Optional[int]:
        """在 `audio` 最后 `UTTERANCE_CUT_LOOKBACK_S` 秒里找最靠后的停顿中点。

        取中点而非边界：切点落在停顿正中间，两侧都留够余量，避免把辅音切掉。
        """
        frame = CUT_FRAME_SAMPLES
        lookback = min(audio.size, int(UTTERANCE_CUT_LOOKBACK_S * SAMPLE_RATE))
        window_start = audio.size - lookback
        # 对齐到帧边界，保证 reshape 能整除
        window_start += (audio.size - window_start) % frame
        window = audio[window_start:]
        usable = window.size // frame * frame
        if usable < frame * 2:
            return None
        frames = window[:usable].reshape(-1, frame)
        rms = np.sqrt(np.mean(np.square(frames), axis=1))
        quiet = rms <= SPEECH_BLOCK_RMS

        need_frames = max(1, int(UTTERANCE_CUT_MIN_PAUSE_S * SAMPLE_RATE / frame))
        chosen: Optional[tuple[int, int]] = None
        index = 0
        while index < quiet.size:
            if not quiet[index]:
                index += 1
                continue
            end = index
            while end < quiet.size and quiet[end]:
                end += 1
            if end - index >= need_frames:
                chosen = (index, end)  # 继续往右找，最终保留最靠后的一段
            index = end
        if chosen is None:
            return None

        middle = (chosen[0] + chosen[1]) // 2
        cut = window_start + middle * frame
        if cut <= 0 or cut >= audio.size:
            return None
        return cut

    def _finalize_at(self, cut_samples: int) -> Optional[StreamingAsrUpdate]:
        """按切点定稿，并把切点之后的音频留给下一段继续累积。

        与 :meth:`finalize` 的两处关键区别：

          1. **只解码到切点**，切点之后的音频不丢，转进下一段。若直接复用
             `finalize`，切点之后的音频会被一并编进本段（它按最后一个语音点裁剪），
             切段就等于没切。
          2. **不补标点**。自动切段是为了接上下一段的文字，句末加句号会在
             拼接处留下错误断句（"…熬夜赶作业。然后今天…"）。标点留给发送时
             对整段文本统一恢复。

        Args:
            cut_samples: 段内切点样本索引，必须满足 ``0 < cut_samples < 段长``。

        Returns:
            定稿更新；切点之前没有可用内容时返回 None（音频已按切点重新分配）。
        """
        if not self._segment_audio:
            return None
        try:
            audio = np.concatenate(self._segment_audio)
        except ValueError:
            return None
        if cut_samples <= 0 or cut_samples >= audio.size:
            return None

        head = audio[:cut_samples]
        tail = np.ascontiguousarray(audio[cut_samples:])

        # 让 `_refine_asr` 只看到切点之前这一段
        self._segment_audio = [head]
        self._segment_samples = int(head.size)
        elapsed_ms = head.size / SAMPLE_RATE * 1000.0

        t0 = time.perf_counter()
        final_text, engine, refined = self._refine_asr("")
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # 开新段后把尾音塞回去 —— 顺序不能反：`_start_new_segment` 会清空缓冲
        self._start_new_segment()
        self._segment_audio = [tail]
        self._segment_samples = int(tail.size)
        # 重建本段的语音位置信息（`_segment_samples` 已先设好，块起点算得对）
        self._note_audio_for_speech(tail)

        if not final_text.strip():
            return None
        return StreamingAsrUpdate(
            event=AsrEventType.FINAL,
            text=final_text,
            elapsed_ms=elapsed_ms,
            latency_ms=latency_ms,
            reason="autocut",
            engine=engine,
            refined=refined,
        )

    # ---- 对外 ----
    def accept(self, samples: np.ndarray) -> list[StreamingAsrUpdate]:
        """喂入一段 float32 单声道波形 [-1,1]，返回本块产生的更新（0~2 条）。

        端点模式可能同时返回 partial 与 final（先上屏、再定稿）；
        整段录入模式只返回 partial，定稿只发生在 `finalize()`。
        """
        if samples.size == 0:
            return []

        self._segment_samples += int(samples.size)
        self._total_samples += int(samples.size)
        self._segment_audio.append(np.ascontiguousarray(samples, dtype=np.float32))
        self._note_audio_for_speech(samples)

        # 整段录入与端点模式都要先建流：`finalize()` 用"流是否存在"判断本段有没有
        # 内容，不建流会让定稿直接返回 None（用户说的话整段丢掉）。建流不清缓冲。
        stream = self._ensure_stream()

        if not self._finalize_on_endpoint:
            # 整段录入：不把音频喂给流式模型 —— 它在这儿唯一的产出是中间结果，
            # 而中间结果已经由离线大模型承担（见 `_utterance_partials`）。
            #
            # 到 `UTTERANCE_CUT_CAP_S` 且找到自然停顿就切段：超过这个长度离线
            # Paraformer 开始整句丢失（见该常量的实测对照）。切完先出定稿，
            # 再对剩下的尾音出中间结果，用户看到的是"上一段落定 + 下一段继续长"。
            updates: list[StreamingAsrUpdate] = []
            cut = self._cut_point()
            if cut is not None:
                closed = self._finalize_at(cut)
                if closed is not None:
                    updates.append(closed)
            updates.extend(self._utterance_partials())
            return updates

        stream.accept_waveform(SAMPLE_RATE, samples)

        latency_ms = self._drain()
        elapsed_ms = self._segment_samples / SAMPLE_RATE * 1000.0

        updates: list[StreamingAsrUpdate] = []
        text = self._rec.get_result(stream) or ""

        # 只在文本真的变了的时候推中间结果，避免刷屏
        if text and text != self._last_text:
            self._last_text = text
            updates.append(
                StreamingAsrUpdate(
                    event=AsrEventType.PARTIAL,
                    text=text,
                    elapsed_ms=elapsed_ms,
                    latency_ms=latency_ms,
                    engine=self._engine,
                )
            )

        if self._rec.is_endpoint(stream):
            # 定稿前先用离线大模型复识别纠错；纠错耗时也计入 latency_ms
            t0 = time.perf_counter()
            final_text, engine, refined = self._refine(text)
            latency_ms += (time.perf_counter() - t0) * 1000.0
            updates.append(
                StreamingAsrUpdate(
                    event=AsrEventType.FINAL,
                    text=final_text,
                    elapsed_ms=elapsed_ms,
                    latency_ms=latency_ms,
                    reason="endpoint",
                    engine=engine,
                    refined=refined,
                )
            )
            # reset 后这一段从头开始；_ensure_stream 会在下次 accept 时重建
            self._start_new_segment()

        return updates

    def accept_pcm16(self, raw: bytes) -> list[StreamingAsrUpdate]:
        """喂入 int16 小端 PCM 字节流（WebSocket 直接收到的格式）"""
        if not raw:
            return []
        # int16 -> float32 [-1, 1]，与 normalize_samples=True 的期望一致
        pcm = np.frombuffer(raw, dtype="<i2")
        if pcm.size == 0:
            return []
        return self.accept(pcm.astype(np.float32) / 32768.0)

    def finalize(self) -> Optional[StreamingAsrUpdate]:
        """用户主动结束：冲刷残余帧并定稿（同样走离线复识别纠错）。

        Returns:
            定稿更新；本段没有内容时返回 None。
        """
        if self._stream is None:
            return None
        stream = self._stream
        try:
            stream.input_finished()
            latency_ms = self._drain()
        except Exception:  # noqa: BLE001 —— 冲刷失败不应影响连接收尾
            logger.exception("[ASR:stream] finalize 冲刷失败")
            latency_ms = 0.0

        text = self._rec.get_result(stream) or ""
        elapsed_ms = self._segment_samples / SAMPLE_RATE * 1000.0

        # ⚠️ 顺序要紧：`_refine` 靠 `_segment_samples` / `_segment_audio` 判断
        # 这段音频值不值得复识别，必须先纠错再清计数。反了会让整段录入模式
        # （它只靠离线结果）永远拿到空文本。
        t0 = time.perf_counter()
        final_text, engine, refined = self._refine(text)
        latency_ms += (time.perf_counter() - t0) * 1000.0

        self._start_new_segment()

        if not final_text.strip():
            return None
        return StreamingAsrUpdate(
            event=AsrEventType.FINAL,
            text=final_text,
            elapsed_ms=elapsed_ms,
            latency_ms=latency_ms,
            reason="finalize",
            engine=engine,
            refined=refined,
        )

    def reset(self) -> None:
        """丢弃当前段（用户清空/取消）"""
        self._start_new_segment()

    @property
    def total_samples(self) -> int:
        """本次连接累计送入的样本数"""
        return self._total_samples

    @property
    def engine(self) -> AsrEngine:
        """本会话的流式引擎标识（整段录入走离线模型，此处仅作回落标识）"""
        return self._engine
