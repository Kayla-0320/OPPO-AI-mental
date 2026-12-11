"""本人长期记录的受保护业务桥接；用户身份由已鉴权Node端注入。"""
from __future__ import annotations
from dataclasses import asdict
import hmac
import os
from pathlib import Path
import time
from typing import Literal
from fastapi import APIRouter,Depends,Header,HTTPException,Query
from pydantic import BaseModel,ConfigDict,Field
from assessment.longitudinal_memory import EventMemoryStore
from assessment.longitudinal_collection import LongitudinalCollection
from shared import PersonalEventMemory,TimedSelfReport


def require_bridge(authorization: str | None = Header(default=None)) -> None:
    """未配置共享桥接令牌时关闭接口，不允许匿名操作用户记忆。"""
    expected=os.environ.get('LONGITUDINAL_BRIDGE_TOKEN','')
    supplied=authorization.removeprefix('Bearer ') if authorization else ''
    if not expected: raise HTTPException(503,'长期记录服务尚未配置')
    if not hmac.compare_digest(expected.encode(),supplied.encode()): raise HTTPException(401,'桥接身份无效')

router=APIRouter(prefix='/longitudinal',tags=['长期记录'],dependencies=[Depends(require_bridge)])

class ConsentInput(BaseModel):
    """本人开启或撤回长期记录。"""
    model_config=ConfigDict(extra='forbid')
    user_id: str=Field(min_length=1,max_length=160)
    enabled: bool=Field(strict=True)

class EventInput(BaseModel):
    """用户确认内容及带版本的原话出处。"""
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    user_id: str=Field(min_length=1,max_length=160)
    event_id: str=Field(min_length=1,max_length=160)
    fact: str=Field(min_length=1,max_length=500)
    topic: str=Field(min_length=1,max_length=100)
    source_id: str=Field(min_length=1,max_length=160)
    source_text: str=Field(min_length=1,max_length=4000)
    source_sha256: str=Field(pattern='^[a-f0-9]{64}$')
    known_at: float
    effective_at: float
    expires_at: float | None=None
    expected_version: int=Field(strict=True,ge=0)
    kind: Literal['event','preference']='event'
    status: Literal['active','resolved','revoked']='active'

class ReportInput(BaseModel):
    """明确量表的自评，不接受模型分类概率代填。"""
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    user_id: str=Field(min_length=1,max_length=160)
    observation_id: str=Field(min_length=1,max_length=160)
    observed_at: float
    known_at: float
    value: float
    source_schema: str=Field(min_length=1,max_length=100)
    record_id: str=Field(default='',max_length=160)
    revision: int=Field(default=1,strict=True,ge=1)
    supersedes_id: str | None=Field(default=None,max_length=160)
    consent_epoch: str=Field(default='',max_length=160)

class CollectionConsentInput(ConsentInput):
    """独立于事件记忆的自动自评采集授权。"""
    epoch: str=Field(min_length=1,max_length=160)

class ContextInput(BaseModel):
    """固定七类观测概率的研究重放，不接受未来目标标签。"""
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    task: Literal['current7','future7_h1','future7_h3']
    observation_schema: Literal['emotiontalk_oof_ta7.v1']
    sequence: list[list[float]]=Field(min_length=5,max_length=10)
    current: list[float] | None=None

class DayForecastInput(BaseModel):
    """原始量表的研究日预测请求，由服务核对尺度并归一化。"""
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    days: list[int]=Field(min_length=3,max_length=56)
    values: list[float]=Field(min_length=3,max_length=56)
    horizon: Literal[1,3,7]=1
    source_schema: Literal['project:mood:1_10','openesm:kuczynski:depressed:0_10','openesm:bailon:valence:-50_50']

@router.post('/consent')
def consent(body: ConsentInput) -> dict:
    """撤回会删除事件与本服务采集的所有自评。"""
    EventMemoryStore().consent(body.user_id,body.enabled)
    return {'enabled':body.enabled}

@router.post('/collection-consent')
def collection_consent(body: CollectionConsentInput) -> dict:
    """撤回使自动队列失效，并清除已采集的副本。"""
    collection=LongitudinalCollection(EventMemoryStore())
    try:collection.collection_consent(body.user_id,body.enabled,body.epoch)
    except ValueError as exc:raise HTTPException(409,str(exc)) from exc
    return collection.collection_status(body.user_id)

@router.get('/collection-status')
def collection_status(user_id: str=Query(min_length=1,max_length=160)) -> dict:
    """返回本人自动采集状态，供业务接线核对授权批次。"""
    return LongitudinalCollection(EventMemoryStore()).collection_status(user_id)

@router.get('/memory')
def memories(user_id: str=Query(min_length=1,max_length=160),query: str=Query(default='',max_length=4000)) -> dict:
    """空查询用于用户查看当前全部有效记忆，最多显示最近100条。"""
    store=EventMemoryStore()
    if not query:
        if not store.enabled(user_id): return {'enabled':False,'items':[]}
        with store._connect() as db:
            rows=db.execute('SELECT e.payload FROM events e JOIN (SELECT event_id,MAX(version) v FROM events WHERE user_id=? GROUP BY event_id) l ON e.event_id=l.event_id AND e.version=l.v WHERE e.user_id=? ORDER BY e.known_at DESC LIMIT 100',(user_id,user_id)).fetchall()
        import json
        return {'enabled':True,'items':[json.loads(row[0]) for row in rows]}
    from assessment.semantic_memory import runtime_encoder
    return asdict(store.recall(user_id,query,encoder=runtime_encoder()))

@router.post('/memory')
def record_event(body: EventInput) -> dict:
    """版本冲突保持原记录，不静默覆盖。"""
    data=body.model_dump(); expected=data.pop('expected_version')
    try: return asdict(EventMemoryStore().record(PersonalEventMemory(**data,version=expected+1),expected))
    except ValueError as exc: raise HTTPException(409,str(exc)) from exc

@router.delete('/memory/{event_id}')
def delete_event(event_id: str,user_id: str=Query(min_length=1,max_length=160)) -> dict:
    """按本人身份删除事件所有历史版本。"""
    EventMemoryStore().delete(user_id,event_id); return {'deleted':True}

@router.post('/reports')
def record_report(body: ReportInput) -> dict:
    """保存真实收到的本人自评。"""
    try: LongitudinalCollection(EventMemoryStore()).record(TimedSelfReport(**body.model_dump()))
    except ValueError as exc: raise HTTPException(409,str(exc)) from exc
    return {'recorded':True}

@router.get('/export')
def export(user_id: str=Query(min_length=1,max_length=160)) -> dict:
    """有出处和时间的本人导出，不自动上传第三方。"""
    collection=LongitudinalCollection(EventMemoryStore())
    return collection.export_all(user_id)

@router.post('/context-predict')
def context_predict(body: ContextInput) -> dict:
    """可调用的锁定上下文模型；不覆盖平台五类情绪或风险结果。"""
    import numpy as np
    from assessment.temporal_context import ContextPredictor
    if any(len(row)!=10 for row in body.sequence): raise HTTPException(422,'历史观测须为10维')
    folder=Path(__file__).resolve().parents[1]/'artifacts/round20'/body.task
    if not (folder/'manifest.json').exists(): raise HTTPException(503,'上下文模型尚未安装')
    try:
        model=ContextPredictor(folder)
        p=model.predict(np.asarray([body.sequence],dtype=np.float32),
            np.asarray([body.current],dtype=np.float32) if body.current is not None else None,body.observation_schema)
    except ValueError as exc: raise HTTPException(422,str(exc)) from exc
    return {'task':body.task,'labels':['angry','disgusted','fearful','happy','neutral','sad','surprised'],
            'probabilities':p[0].tolist(),'project_validated':False,'scope':'released_recording_context_reference'}

@router.post('/day-forecast')
def day_forecast(body: DayForecastInput) -> dict:
    """保留尺度标记；项目跨周模型未验证时不输出正式预测。"""
    from assessment.longitudinal_forecast import MultiHorizonForecast
    from assessment.longitudinal_collection import SCALES
    if body.source_schema=='project:mood:1_10' and body.horizon!=1:
        raise HTTPException(422,'项目跨周预测仍需真实连续记录验证')
    lo,hi=SCALES[body.source_schema]
    if any(not lo<=v<=hi for v in body.values): raise HTTPException(422,'原始量表越界')
    folder=Path(__file__).resolve().parents[1]/'artifacts/round20/forecast'
    if not (folder/'manifest.json').exists(): raise HTTPException(503,'多跨度模型尚未安装')
    try: result=MultiHorizonForecast(folder).predict(body.days,[(v-lo)/(hi-lo) for v in body.values],body.horizon,body.source_schema)
    except ValueError as exc: raise HTTPException(422,str(exc)) from exc
    return {'normalized_result':result,'original_scale':[lo,hi],'prediction_original_scale':lo+(hi-lo)*result['prediction']}
