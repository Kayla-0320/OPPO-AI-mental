"""与线上三类概率、编码器及模型指纹严格匹配的上下文读出。"""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
from typing import Any
import numpy as np

LABELS=['negative','neutral','positive']

def features(current: np.ndarray, histories: list[np.ndarray], ages: list[np.ndarray]) -> np.ndarray:
    """只使用已完成历史；不依赖人工历史标签、未来输入或说话人身份编码。"""
    c=np.asarray(current,dtype=float)
    if c.ndim!=2 or c.shape[1]!=3 or len(histories)!=len(c) or len(ages)!=len(c): raise ValueError('三类上下文输入未对齐')
    if not np.isfinite(c).all() or np.any(c<0) or not np.allclose(c.sum(1),1,atol=1e-4): raise ValueError('当前概率无效')
    rows=[]
    for now,h,time_ages in zip(c,histories,ages,strict=True):
        h=np.asarray(h,dtype=float);t=np.asarray(time_ages,dtype=float)
        if h.ndim!=2 or h.shape[1]!=3 or not 1<=len(h)<=10 or t.shape!=(len(h),): raise ValueError('历史形状无效')
        if not np.isfinite(h).all() or np.any(h<0) or not np.allclose(h.sum(1),1,atol=1e-4) or not np.isfinite(t).all() or np.any(t<0): raise ValueError('历史概率或时间无效')
        smooth=h[0].copy()
        for p in h[1:]:smooth=.6*smooth+.4*p
        entropy=-np.sum(h*np.log(np.maximum(h,1e-12)),axis=1)
        rows.append(np.r_[now,h[-1],h.mean(0),h.std(0),smooth,now-h[-1],
                          np.log1p(len(h)),np.log1p(np.minimum(t,86400)).mean(),entropy.mean()])
    return np.asarray(rows,dtype=np.float64)

class LiveContextPredictor:
    """只加载本轮无pickle工件；绑定原始线上辅助模型与三类顺序。"""
    def __init__(self,folder: str|Path,base_fingerprint: str,task: str='current3') -> None:
        self.folder=Path(folder);self.meta=json.loads((self.folder/'manifest.json').read_text('utf-8'))
        if self.meta.get('schema')!='live_polarity_context.v1' or self.meta.get('labels')!=LABELS or self.meta.get('base_fingerprint')!=base_fingerprint or self.meta.get('task','current3')!=task: raise ValueError('上下文模型与基础任务不匹配')
        path=self.folder/'weights.npz'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=self.meta['weights_sha256']: raise ValueError('上下文权重摘要不匹配')
        with np.load(path,allow_pickle=False) as data:self.weights={k:data[k] for k in data.files}
        if any(not np.isfinite(x).all() for x in self.weights.values()): raise ValueError('上下文权重无效')

    def predict(self,current: np.ndarray,histories: list[np.ndarray],ages: list[np.ndarray]) -> np.ndarray:
        """时间和概率均为已观测输入，输出仅作并行辅助参考。"""
        n=self.meta['lookback']
        x=features(current,[h[-n:] for h in histories],[t[-n:] for t in ages])
        if self.meta['kind']=='current_linear':x=np.asarray(current,dtype=float)
        if self.meta['kind']=='raw':return np.asarray(current,dtype=float)
        w=self.weights;z=(x-w['mean'])/w['scale'];logits=z@w['coef'].T+w['intercept'];logits-=logits.max(1,keepdims=True)
        p=np.exp(logits);p/=p.sum(1,keepdims=True);result=np.zeros((len(p),3));result[:,w['classes'].astype(int)]=p
        return result

def live_reference(user_id: str,conversation_id: str,current: Any,as_of: float,base_fingerprint: str,current_id: str='') -> dict[str,Any]:
    """读取本人开启后的同会话历史，并行输出与原始判断分开保存。"""
    import os
    from assessment.longitudinal_memory import EventMemoryStore
    from assessment.longitudinal_collection import LongitudinalCollection
    store=EventMemoryStore()
    if not conversation_id:return {'available':False,'reason':'conversation_id_required'}
    if not LongitudinalCollection(store).collection_status(user_id)['enabled']:return {'available':False,'reason':'tracking_not_enabled'}
    mode='TV' if 'visual' in current.observed_modalities else 'T'
    rows=LongitudinalCollection(store).context_history(user_id,conversation_id,mode,base_fingerprint,as_of,current_id)
    if not rows:return {'available':False,'reason':'insufficient_same_task_history'}
    folder=Path(os.environ.get('LIVE_CONTEXT_ARTIFACT',str(Path(__file__).resolve().parents[1]/'artifacts/round21/live_context')))/mode
    try:
        model=LiveContextPredictor(folder,base_fingerprint)
        p=model.predict(np.asarray([current.probabilities]),[np.asarray([r['probabilities'] for r in rows])],
                        [np.asarray([as_of-r['known_at'] for r in rows])])[0]
    except (OSError,ValueError,KeyError):return {'available':False,'reason':'artifact_or_task_unavailable'}
    forecasts=[]
    for horizon in (1,3):
        future_folder=Path(os.environ.get('LIVE_FORECAST_ARTIFACT',str(Path(__file__).resolve().parents[1]/'artifacts/round21/live_forecast')))/mode/f'h{horizon}'
        try:
            future=LiveContextPredictor(future_folder,base_fingerprint,task=f'future3_h{horizon}')
            prediction=future.predict(np.asarray([current.probabilities]),[np.asarray([r['probabilities'] for r in rows])],[np.asarray([as_of-r['known_at'] for r in rows])])[0]
            forecasts.append({'horizon_own_turns':horizon,'probabilities':prediction.tolist(),'model_version':future.meta['model_version'],
                              'scope':'next_observed_own_turn_not_calendar_day','shadow':True,'validated_for_project':False})
        except (OSError,ValueError,KeyError):continue
    return {'available':True,'probabilities':p.tolist(),'labels':LABELS,'history_count':len(rows),'mode':mode,'forecasts':forecasts,
            'model_version':model.meta['model_version'],'source_schema':'live_polarity_context.v1',
            'shadow':True,'validated_for_project':False,'base_fingerprint':base_fingerprint}
