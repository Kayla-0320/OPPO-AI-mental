"""真实边界回归：版本隔离、未来泄漏、撤回清除、量表与桥接鉴权。"""
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
import hashlib
import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from assessment.longitudinal_memory import EventMemoryStore, memory_prompt, rank_texts
from assessment.longitudinal_collection import LongitudinalCollection
from assessment.longitudinal_forecast import daily_windows, daily_features, MultiHorizonForecast
from assessment.temporal_context import context_features, pack_context
from shared import PersonalEventMemory, PersonalMemoryRecall, TimedSelfReport


@pytest.fixture
def store(tmp_path: Path) -> EventMemoryStore:
    result=EventMemoryStore(tmp_path/'memory.sqlite'); result.consent('alice',True); return result

def event(**kwargs: Any) -> PersonalEventMemory:
    text='我正在准备考试'
    base=PersonalEventMemory('exam','alice',text,'考试',100.,90.,'message1',text,hashlib.sha256(text.encode()).hexdigest())
    return replace(base,**kwargs)

def test_shared_contracts() -> None:
    assert asdict(event())['version']==1
    assert asdict(PersonalMemoryRecall(False,100))['items']==[]
    assert asdict(TimedSelfReport('a','1',10,11,5,'project:mood:1_10'))['source']=='self_report'

def test_owner_and_consent(store: EventMemoryStore) -> None:
    store.record(event(),0,now=200)
    assert store.recall('alice','考试',150).items
    assert not store.recall('bob','考试',150).items
    with pytest.raises(ValueError): store.record(event(user_id='bob'),0,now=200)

def test_asof_and_new_effective(store: EventMemoryStore) -> None:
    store.record(event(),0,now=200)
    assert not store.recall('alice','考试',99).items
    store.record(event(event_id='later',effective_at=190),0,now=200)
    assert len(store.recall('alice','考试',150).items)==1

def test_revision_resolution_history(store: EventMemoryStore) -> None:
    store.record(event(),0,now=200)
    store.record(event(version=2,known_at=150,status='resolved'),1,now=200)
    assert store.recall('alice','考试',120).items[0].version==1
    assert not store.recall('alice','考试',160).items

def test_revocation_and_reenabling_do_not_restore(store: EventMemoryStore) -> None:
    collection=LongitudinalCollection(store)
    store.record(event(),0,now=200)
    collection.record(TimedSelfReport('alice','r1',110,120,5,'project:mood:1_10'),now=200)
    store.consent('alice',False)
    assert store.managed('alice') and not store.enabled('alice')
    store.consent('alice',True)
    assert not store.recall('alice','考试',150).items
    assert not collection.export('alice',150)

def test_delete_all_versions(store: EventMemoryStore) -> None:
    store.record(event(),0,now=200); store.record(event(version=2,known_at=130),1,now=200)
    store.delete('bob','exam'); assert store.recall('alice','考试',150).items
    store.delete('alice','exam'); assert not store.recall('alice','考试',120).items

def test_version_conflict_idempotency_and_backfill(store: EventMemoryStore) -> None:
    store.record(event(),0,now=200); store.record(event(),0,now=200)
    with pytest.raises(ValueError): store.record(event(version=2,known_at=99),1,now=200)
    with pytest.raises(ValueError): store.record(event(version=3,known_at=150),2,now=200)
    assert store.record(event(known_at=120,effective_at=120),0,now=200).known_at==100

@pytest.mark.parametrize('change',[{'known_at':201},{'known_at':float('nan')},{'fact':'编造的内容'},
    {'source_sha256':'0'*64},{'expires_at':80},{'version':2},{'kind':'diagnosis'}])
def test_reject_invalid_events(store: EventMemoryStore, change: dict[str, Any]) -> None:
    with pytest.raises(ValueError): store.record(event(**change),0,now=200)

def test_expiry_and_prompt(store: EventMemoryStore) -> None:
    store.record(event(expires_at=140),0,now=200)
    r=store.recall('alice','考试',120)
    assert 'message1' in memory_prompt(r)
    assert not store.recall('alice','考试',150).items

def test_semantic_rank_and_invalid_encoder() -> None:
    encoded=lambda texts:np.array([[1.,0.],[0.,1.],[0.,1.]])
    assert rank_texts('担忧',['跑步','考试'],encoded).argmax()==1
    with pytest.raises(ValueError): rank_texts('a',['a'],lambda t:np.array([[float('nan')],[0.]]))

def test_collection_time_scale_and_no_overwrite(store: EventMemoryStore) -> None:
    c=LongitudinalCollection(store); r=TimedSelfReport('alice','r1',110,120,5,'project:mood:1_10')
    c.record(r,now=200); c.record(r,now=200)
    assert not c.export('alice',119)
    assert c.export('alice',120)[0].value==5
    with pytest.raises(ValueError): c.record(replace(r,value=6),now=200)
    assert c.snapshot('alice','考试',150)['multimodal_observations']==[]

@pytest.mark.parametrize('change',[{'value':11},{'value':float('nan')},{'source':'model_probability'},
    {'source_schema':'unknown'},{'known_at':201},{'observed_at':130}])
def test_collection_rejects_invalid(store: EventMemoryStore, change: dict[str, Any]) -> None:
    with pytest.raises(ValueError): LongitudinalCollection(store).record(replace(TimedSelfReport('alice','r1',110,120,5,'project:mood:1_10'),**change),now=200)

def test_multihorizon_exact_target_and_no_future_feature() -> None:
    f=pd.DataFrame({'person':['a']*12,'day':list(range(12)),'value':np.linspace(.1,.9,12)})
    rows=daily_windows(f,7)
    first=rows[0]; assert first['target_day']==first['origin']+7
    g=f.copy(); g.loc[g.day>first['origin'],'value']=0
    changed=daily_windows(g,7)[0]
    assert changed['x']==first['x'] and changed['y']!=first['y']
    with pytest.raises(ValueError): daily_windows(pd.concat([f,f.iloc[:1]]),1)

def test_gap_reset() -> None:
    f=pd.DataFrame({'person':['a']*5,'day':[0,1,2,10,11],'value':[.2]*5})
    assert not daily_windows(f,1)

def test_context_padding_and_current_separation() -> None:
    x=np.zeros((2,5,10),np.float32); x[:,-3:,:7]=1/7; x[:,-3:,7]=1
    z=context_features(x); packed,n,scale=pack_context(x,np.array([True,False]))
    assert n.tolist()==[3,3] and np.all(packed[:,:3,7]==1)
    assert context_features(x,np.ones((2,7))/7).shape[1]==z.shape[1]+14
    with pytest.raises(ValueError): context_features(np.zeros((1,5,10)))

def test_bridge_default_closed_and_identity_scope(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from api.longitudinal import router
    monkeypatch.setenv('LONGITUDINAL_MEMORY_DB',str(tmp_path/'api.sqlite'))
    app=FastAPI(); app.include_router(router); client=TestClient(app)
    monkeypatch.delenv('LONGITUDINAL_BRIDGE_TOKEN',raising=False)
    assert client.get('/longitudinal/memory?user_id=alice').status_code==503
    monkeypatch.setenv('LONGITUDINAL_BRIDGE_TOKEN','test-token')
    assert client.get('/longitudinal/memory?user_id=alice').status_code==401
    headers={'Authorization':'Bearer test-token'}
    assert client.post('/longitudinal/consent',headers=headers,json={'user_id':'alice','enabled':True}).status_code==200
    assert client.get('/longitudinal/memory?user_id=bob',headers=headers).json()['enabled'] is False
    assert client.post('/longitudinal/consent',headers=headers,json={'user_id':'alice','enabled':'true'}).status_code==422

def test_collection_keeps_actual_snapshot_and_excludes_later_trace(store: EventMemoryStore) -> None:
    c=LongitudinalCollection(store); store.record(event(),0,now=200)
    observation={'available':True,'labels':['negative','neutral','positive'],'probabilities':[.2,.5,.3],'model_id':'test-model','observed_modalities':['text']}
    c.record_trace('alice','before',110,observation,'a'*64)
    c.record_trace('alice','later',130,observation,'b'*64)
    c.record(TimedSelfReport('alice','r1',115,120,5,'project:mood:1_10'),now=200)
    snapshot=c.export_snapshots('alice')[0]
    assert [t['observation_id'] for t in snapshot['multimodal_observations']]==['before']
    store.record(event(version=2,known_at=150,status='resolved'),1,now=200)
    assert c.export_snapshots('alice')[0]['events'][0]['version']==1
    store.consent('alice',False); store.consent('alice',True)
    assert not c.export_snapshots('alice')
    assert not c.snapshot('alice','考试',200)['multimodal_observations']

def test_frozen_context_and_forecast_runtime_contracts() -> None:
    from pathlib import Path
    from assessment.temporal_context import ContextPredictor
    root=Path(__file__).resolve().parents[1]/'artifacts/round20'
    if not root.exists(): pytest.skip('需先安装本轮冻结产物')
    model=ContextPredictor(root/'future7_h1')
    sequence=np.zeros((1,5,10),np.float32); sequence[:,:,:7]=1/7; sequence[:,:,7]=1
    p=model.predict(sequence,observation_schema='emotiontalk_oof_ta7.v1')
    assert p.shape==(1,7) and np.allclose(p.sum(1),1)
    with pytest.raises(ValueError): model.predict(sequence,np.ones((1,7))/7,'emotiontalk_oof_ta7.v1')
    with pytest.raises(ValueError): model.predict(sequence,observation_schema='platform3')
    runtime=MultiHorizonForecast(root/'forecast')
    assert runtime.predict([1,2,3],[.1,.2,.3],1,'project:mood:1_10')['validated_for_project'] is False
    assert runtime.predict([1,2,3],[.1,.2,.3],1,'project:mood:1_10')['interval'] is None
    assert runtime.predict([0,1,10,11,12],[.5]*5,1,'project:mood:1_10')['prediction']==.5
    with pytest.raises(ValueError): runtime.predict([1,2,3],[.1,.2,.3],1,'unknown')

def test_paired_examples_never_accept_future_memory() -> None:
    from experiments.round20_paired import build_examples
    from datetime import datetime,timezone
    origin=datetime(2026,11,10,12,tzinfo=timezone.utc).timestamp()
    reports=[asdict(TimedSelfReport('a',str(i),origin+i*86400,origin+i*86400,5,'project:mood:1_10')) for i in range(5)]
    snapshot={'schema':'paired_longitudinal_snapshot.v1','user_id':'a','as_of':origin+2*86400,
              'reports':reports[:3],'events':[],'multimodal_observations':[]}
    rows=build_examples([snapshot],reports,1)
    assert len(rows)==1
    snapshot['events']=[asdict(event(user_id='a',known_at=origin+3*86400))]
    with pytest.raises(ValueError): build_examples([snapshot],reports,1)

def test_real_artifact_http_inference_and_scale_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from pathlib import Path
    from api.longitudinal import router
    if not (Path(__file__).resolve().parents[1]/'artifacts/round20').exists(): pytest.skip('需安装本轮模型')
    monkeypatch.setenv('LONGITUDINAL_MEMORY_DB',str(tmp_path/'api.sqlite'))
    monkeypatch.setenv('LONGITUDINAL_BRIDGE_TOKEN','inference-test')
    app=FastAPI();app.include_router(router);client=TestClient(app);headers={'Authorization':'Bearer inference-test'}
    body={'days':[1,2,3],'values':[5,7,8],'horizon':1,'source_schema':'project:mood:1_10'}
    response=client.post('/longitudinal/day-forecast',headers=headers,json=body)
    assert response.status_code==200 and response.json()['prediction_original_scale']==pytest.approx(6.68)
    assert client.post('/longitudinal/day-forecast',headers=headers,json=dict(body,horizon=7)).status_code==422
    assert client.post('/longitudinal/day-forecast',headers=headers,json=dict(body,values=[50,70,80])).status_code==422
    seq=np.zeros((5,10));seq[:,:7]=1/7;seq[:,7]=1
    context={'task':'future7_h1','observation_schema':'emotiontalk_oof_ta7.v1','sequence':seq.tolist()}
    assert client.post('/longitudinal/context-predict',headers=headers,json=context).status_code==200
    assert client.post('/longitudinal/context-predict',headers=headers,json=dict(context,current=[1/7]*7)).status_code==422

def test_delete_redacts_archived_snapshots(store: EventMemoryStore) -> None:
    c=LongitudinalCollection(store);store.record(event(),0,now=200)
    c.record(TimedSelfReport('alice','r1',110,120,5,'project:mood:1_10'),now=200)
    assert c.export_snapshots('alice')[0]['events']
    store.delete('alice','exam')
    assert c.export_snapshots('alice')[0]['events']==[]
    assert c.export_snapshots('alice')[0]['user_redactions_applied'] is True

def test_retention_and_full_account_clear(store: EventMemoryStore) -> None:
    c=LongitudinalCollection(store);store.record(event(),0,now=200)
    c.record(TimedSelfReport('alice','r1',110,120,5,'project:mood:1_10'),now=200)
    store.record(event(version=2,known_at=140,status='resolved'),1,now=200)
    assert len(c.export_all('alice')['memory_versions'])==2
    store.purge_before('alice',130)
    assert not c.export('alice',200)
    store.clear_person('alice');assert not store.enabled('alice')
    assert not c.export_all('alice')['memory_versions']
