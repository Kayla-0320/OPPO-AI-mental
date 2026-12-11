"""用当前图文专家和最近本人发言估计当前三类表达倾向。"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import HashingVectorizer
from shared import InnovationObservation

FOLDER = Path(__file__).resolve().parents[1] / "artifacts/turn_polarity"
VECTOR = HashingVectorizer(analyzer="char", ngram_range=(1, 3), n_features=16384, dtype=np.float64)
LABELS = ["negative", "neutral", "positive"]


def text_inputs(texts: list[str], histories: list[list[str]]) -> csr_matrix:
    """将当前句和最多三条已结束的本人发言分槽编码。"""
    current = VECTOR.transform(texts)
    history = current.multiply(0)
    for lag, weight in enumerate((1., .6, .36), start=1):
        history = history + weight * VECTOR.transform([h[-lag] if len(h) >= lag else "" for h in histories])
    return hstack([current, history], format="csr")


def inputs(texts: list[str], histories: list[list[str]], probabilities: np.ndarray, visual: bool) -> csr_matrix:
    """连接真实基础专家读数与文字特征。"""
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (len(texts), 3) or not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(1), 1., atol=1e-4):
        raise ValueError("基础极性概率无效")
    return hstack([text_inputs(texts, histories), p * (not visual), p * visual], format="csr")


@lru_cache(maxsize=2)
def weights(text_only: bool = False) -> tuple[dict, np.ndarray, np.ndarray]:
    """校验冻结权重和标签，避免加载不匹配的读出头。"""
    folder = FOLDER / "text_only" if text_only else FOLDER
    meta = json.loads((folder / "manifest.json").read_text("utf8"))
    path = folder / "weights.npz"
    if meta["labels"] != LABELS or hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("上下文头摘要或标签失配")
    with np.load(path, allow_pickle=False) as data:
        return meta, data["coef"], data["intercept"]


def reference(text: str, history: list[str], base: InnovationObservation) -> dict:
    """只接收已结束的同会话本人发言；结果独立于风险评分。"""
    text_only = not base.available and base.reason in {"model_unavailable_or_artifact_mismatch", "model_runtime_unavailable"}
    if (not base.available and not text_only) or base.labels != LABELS:
        return {"available": False, "reason": "base_unavailable"}
    try:
        meta, coef, intercept = weights(text_only)
        if not text_only and base.model_id != meta["base_weights"]:
            return {"available": False, "reason": "base_model_mismatch"}
        history = [value[:4000] for value in history[-3:] if value.strip()]
        x = (text_inputs([text], [history]) if text_only else
             inputs([text], [history], [base.probabilities], "visual" in base.observed_modalities))
        z = (x @ coef.T + intercept)[0]
        prob = np.exp(z - z.max())
        return {"available": True, "model_id": meta["sha256"], "history_count": len(history),
                "labels": LABELS, "probabilities": (prob / prob.sum()).tolist(),
                "mode": "text_only_fallback" if text_only else "fusion_readout",
                "shadow": True, "validated_for_project": False}
    except (OSError, ValueError, KeyError):
        return {"available": False, "reason": "artifact_unavailable"}
