"""只加载本地冻结编码器；输出用于相关性排序，不生成个人事实。"""
from __future__ import annotations
from pathlib import Path
import threading
from typing import Sequence
import numpy as np
import torch


class LocalMemoryEncoder:
    """MiniLM均值池化或BGE的CLS池化，按本地配置选择，不下载模型。"""

    def __init__(self, path: str | Path, device: str = 'cpu') -> None:
        from transformers import AutoModel, AutoTokenizer
        self.path = Path(path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        self.model = AutoModel.from_pretrained(self.path, local_files_only=True).to(device).eval()
        self.device = device
        self.cls = 'bge' in self.path.name.lower()
        self.lock = threading.RLock()

    def __call__(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """推理不拟合语料或使用标签，长度上限256token。"""
        outputs=[]
        with self.lock, torch.inference_mode():
            for start in range(0,len(texts),batch_size):
                tokens=self.tokenizer(list(texts[start:start+batch_size]),padding=True,truncation=True,max_length=256,return_tensors='pt').to(self.device)
                hidden=self.model(**tokens).last_hidden_state
                if self.cls: vectors=hidden[:,0]
                else:
                    mask=tokens['attention_mask'].unsqueeze(-1)
                    vectors=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
                vectors=torch.nn.functional.normalize(vectors.float(),dim=1)
                outputs.append(vectors.cpu().numpy())
        return np.concatenate(outputs) if outputs else np.empty((0,self.model.config.hidden_size),np.float32)


_ENCODER: LocalMemoryEncoder | None = None
_LOCK = threading.Lock()

def runtime_encoder() -> LocalMemoryEncoder | None:
    """有本地中文编码器时使用语义；禁用或缺模型时回退词面排序。"""
    import os
    global _ENCODER
    if os.environ.get('LONGITUDINAL_SEMANTIC','1')=='0': return None
    path=Path(os.environ.get('LONGITUDINAL_ENCODER','D:/ai/models/encoders/bge-base-zh-v1.5'))
    if not path.is_dir(): return None
    with _LOCK:
        if _ENCODER is None: _ENCODER=LocalMemoryEncoder(path)
    return _ENCODER
