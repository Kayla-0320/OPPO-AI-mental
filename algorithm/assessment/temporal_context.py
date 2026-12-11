"""可重放的因果上下文特征和小型GRU；不读取历史人工情绪标签。"""
from __future__ import annotations

from typing import Any
import numpy as np
import torch
from torch import nn
import json
import hashlib
from pathlib import Path


def context_features(sequence: np.ndarray, current: np.ndarray | None = None) -> np.ndarray:
    """历史仅含观测概率、有效掩码、时长和观测年龄；空填充不计入统计。"""
    x = np.asarray(sequence, dtype=np.float64)
    if x.ndim != 3 or x.shape[2] != 10 or not np.isfinite(x).all():
        raise ValueError("上下文须为有限[N,T,10]数组")
    result = []
    for row in x:
        past = row[row[:, 7] > .5]
        if not len(past):
            raise ValueError("上下文不能为空")
        p = past[:, :7]
        if np.any(p < 0) or not np.allclose(p.sum(1), 1, atol=1e-4):
            raise ValueError("历史观测不是七类概率")
        ema = p[0].copy()
        for value in p[1:]:
            ema = .6 * ema + .4 * value
        result.append(np.concatenate([p[-1], p.mean(0), p.std(0), ema,
                                      p[-1] - p[0], np.array([np.log1p(len(past)), *past[:, 8:].mean(0)])]))
    values = np.asarray(result)
    if current is not None:
        current = np.asarray(current, dtype=float)
        if current.shape != (len(x), 7) or not np.isfinite(current).all() or np.any(current<0) or not np.allclose(current.sum(1),1,atol=1e-4):
            raise ValueError("当前观测未对齐")
        values = np.column_stack([current, values, current - values[:, :7]])
    return values


class SmallContextGRU(nn.Module):
    """对过去有效观测打包，当前概率作为独立分支进入分类头。"""

    def __init__(self, input_size: int = 10, outputs: int = 7, current: bool = False) -> None:
        super().__init__()
        self.current = current
        self.gru = nn.GRU(input_size, 32, batch_first=True)
        self.head = nn.Linear(32 + (7 if current else 0), outputs)

    def forward(self, sequence: torch.Tensor, lengths: torch.Tensor,
                current: torch.Tensor | None = None) -> torch.Tensor:
        """填充不进入隐藏态；当前分类与未来预测显式区分。"""
        packed = nn.utils.rnn.pack_padded_sequence(sequence, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        value = hidden[-1]
        if self.current:
            if current is None:
                raise ValueError("当前分类缺少当前观测")
            value = torch.cat([current, value], dim=1)
        return self.head(value)


def pack_context(sequence: np.ndarray, fit: np.ndarray | None = None,
                 scaling: dict[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """时长和年龄只在训练部分定标，返回左对齐有效序列。"""
    valid = sequence[:, :, 7] > .5
    if not valid.any(1).all():
        raise ValueError("存在空历史")
    if scaling is None:
        if fit is None:
            raise ValueError("拟合定标需要训练索引")
        z = sequence[fit][valid[fit]][:, 8:]
        scaling = {"mean": z.mean(0).tolist(), "std": np.maximum(z.std(0), 1e-5).tolist()}
    result = np.zeros_like(sequence, dtype=np.float32)
    lengths = valid.sum(1).astype(np.int64)
    for i, row in enumerate(sequence):
        values = row[valid[i]].copy()
        values[:, 8:] = (values[:, 8:] - scaling["mean"]) / scaling["std"]
        result[i, :len(values)] = values
    return result, lengths, scaling


class ContextPredictor:
    """重放已锁定七类上下文模型，不能消费平台三类或五类概率。"""

    def __init__(self, folder: str | Path) -> None:
        self.folder=Path(folder)
        self.meta=json.loads((self.folder/'manifest.json').read_text('utf-8'))
        if self.meta.get('observation_schema')!='emotiontalk_oof_ta7.v1': raise ValueError('上下文观测契约不匹配')
        path=self.folder/self.meta['weights_file']
        if path.name!=self.meta['weights_file'] or hashlib.sha256(path.read_bytes()).hexdigest()!=self.meta['weights_sha256']:
            raise ValueError('上下文模型摘要不匹配')
        self.current=self.meta['task']=='current7'
        if self.meta['kind']=='gru':
            self.model=SmallContextGRU(current=self.current)
            self.model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)); self.model.eval()
            self.scaling=json.loads((self.folder/'scaling.json').read_text('utf-8'))
        else:
            with np.load(path,allow_pickle=False) as data: self.weights={k:data[k] for k in data.files}

    def predict(self, sequence: np.ndarray, current: np.ndarray | None = None,
                observation_schema: str = '') -> np.ndarray:
        """输入只能是已完成观测，未来任务不允许当前目标概率。"""
        if observation_schema!=self.meta['observation_schema']: raise ValueError('输入来源契约不匹配')
        if np.asarray(sequence).ndim!=3 or np.asarray(sequence).shape[1]!=self.meta['context']: raise ValueError('历史长度与锁定模型不匹配')
        if not self.current and current is not None: raise ValueError('未来预测禁止目标观测')
        if self.current and current is None: raise ValueError('当前分类缺少本轮观测')
        context_features(sequence,current)
        if self.meta['kind']=='gru':
            x,lengths,_=pack_context(sequence,scaling=self.scaling)
            with torch.inference_mode():
                return self.model(torch.from_numpy(x),torch.from_numpy(lengths),
                    torch.tensor(current,dtype=torch.float32) if current is not None else None).softmax(1).numpy()
        x=current if self.meta['kind']=='current_linear' else context_features(sequence,current)
        z=(x-self.weights['mean'])/self.weights['scale']
        logits=z@self.weights['coef'].T+self.weights['intercept']; logits-=logits.max(1,keepdims=True)
        p=np.exp(logits); p/=p.sum(1,keepdims=True)
        result=np.zeros((len(p),7)); result[:,self.weights['classes'].astype(int)]=p
        return result
