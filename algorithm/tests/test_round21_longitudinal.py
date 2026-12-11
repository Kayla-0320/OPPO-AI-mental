"""自动采集授权、修订时间与线上任务契约回归。"""
from dataclasses import asdict,replace
import hashlib,json,time
from pathlib import Path
import numpy as np
import pytest
from assessment.longitudinal_memory import EventMemoryStore
from assessment.longitudinal_collection import LongitudinalCollection
from assessment.live_context import LiveContextPredictor,features,live_reference
from shared import TimedSelfReport,InnovationObservation

def setup_collection(tmp_path: Path)->LongitudinalCollection:
    """建立本人显式开启的隔离库。"""
    store=EventMemoryStore(tmp_path/'test.sqlite3');store.consent('u',True)
    collection=LongitudinalCollection(store);collection.collection_consent('u',True,'epoch1');return collection

def test_revision_and_asof(tmp_path: Path)->None:
    """更正不覆盖早期快照，最新导出只包含一条逻辑自评。"""
    collection=setup_collection(tmp_path)
    first=TimedSelfReport('u','j1',1000,1001,3,'project:mood:1_10',record_id='r',consent_epoch='epoch1')
    second=replace(first,observation_id='j2',known_at=2000,value=7,revision=2,supersedes_id='j1')
    collection.record(first,now=1002);collection.record(second,now=2002);collection.record(second,now=2003)
    assert collection.export('u',1500)==[first]
    assert collection.export('u',2500)==[second]
    assert len(collection.export_all('u')['report_versions'])==2
    snapshots=collection.export_snapshots('u')
    assert snapshots[0]['reports'][0]['value']==3 and snapshots[0]['received_at']==1002
    assert snapshots[1]['reports'][0]['value']==7
    with pytest.raises(ValueError):collection.record(replace(second,value=4),now=2005)
    with pytest.raises(ValueError,match='版本已经存在'):collection.record(replace(second,observation_id='fork'),now=2005)
    with pytest.raises(ValueError):collection.record(replace(second,observation_id='j3',supersedes_id='missing'),now=2005)

def test_revoke_regrant_drops_old_epoch(tmp_path: Path)->None:
    """撤回清理副本，重新开启不能复活排队的旧观测。"""
    collection=setup_collection(tmp_path)
    report=TimedSelfReport('u','j',1000,1001,3,'project:mood:1_10',consent_epoch='epoch1')
    collection.record(report,now=1010)
    assert collection.export_snapshots('u')[0]['snapshot_status']=='reconstructed_asof_from_versioned_records'
    collection.collection_consent('u',False,'epoch1');collection.collection_consent('u',True,'epoch2')
    with pytest.raises(ValueError,match='epoch_mismatch'):collection.record(report,now=1010)
    assert collection.export('u')==[] and collection.export_snapshots('u')==[]
    collection.store.consent('u',False);collection.store.consent('u',True)
    assert not collection.collection_status('u')['enabled']

def test_trace_and_context_provenance(tmp_path: Path,monkeypatch: pytest.MonkeyPatch)->None:
    """上下文只接受本人已开启、同会话、同模式及同基础模型的历史。"""
    collection=setup_collection(tmp_path);monkeypatch.setenv('LONGITUDINAL_MEMORY_DB',str(collection.store.path))
    manifest=Path(__file__).resolve().parents[1]/'artifacts/innovation_fusion/manifest.json'
    fingerprint=hashlib.sha256(manifest.read_bytes()).hexdigest();now=time.time()
    observation=InnovationObservation(available=True,probabilities=[.7,.2,.1],observed_modalities=['text'])
    assert asdict(observation)['context_reference'] is None
    collection.record_trace('u','m1',now-2,asdict(observation),'a'*64,'c1',fingerprint,True)
    result=live_reference('u','c1',observation,now,fingerprint)
    assert result['available'] and result['shadow'] and result['history_count']==1
    assert not result['validated_for_project']
    assert len(result['forecasts'])==2
    assert all(p['scope']=='next_observed_own_turn_not_calendar_day' for p in result['forecasts'])
    assert not live_reference('u','c2',observation,now,fingerprint)['available']
    assert not live_reference('u','c1',observation,now,fingerprint,'m1')['available']
    assert not live_reference('u','c1',observation,now,'different')['available']
    collection.collection_consent('u',False,'epoch1')
    collection.record_trace('u','m2',now,asdict(observation),'a'*64,'c1',fingerprint,True)
    assert collection.snapshot('u','',time.time())['multimodal_observations']==[]

def test_task_and_future_guards()->None:
    """三类输入与非负历史年龄为硬契约，不将七类研究权重套用到线上。"""
    current=np.array([[.2,.3,.5]]);hist=[np.array([[.1,.4,.5]])]
    assert features(current,hist,[np.array([1])]).shape==(1,21)
    with pytest.raises(ValueError):features(np.ones((1,7))/7,hist,[np.array([1])])
    with pytest.raises(ValueError):features(current,hist,[np.array([-1])])
    folder=Path(__file__).resolve().parents[1]/'artifacts/round21/live_context/T'
    with pytest.raises(ValueError,match='不匹配'):LiveContextPredictor(folder,'wrong')

def test_retention_of_old_observation_correction(tmp_path: Path)->None:
    """更正旧日自评不能绕过原观测的保留期限。"""
    collection=setup_collection(tmp_path)
    first=TimedSelfReport('u','j1',1000,1001,3,'project:mood:1_10',record_id='r',consent_epoch='epoch1')
    second=replace(first,observation_id='j2',known_at=3000,value=7,revision=2,supersedes_id='j1')
    collection.record(first,now=1002);collection.record(second,now=3002)
    collection.store.purge_before('u',2000)
    assert collection.export('u')==[] and collection.export_snapshots('u')==[]

def test_pilot_excludes_reconstruction(tmp_path: Path)->None:
    """试采闸门保留迟交标记，重建样本不算实时效果证据。"""
    from experiments.round21_pilot import prepare
    collection=setup_collection(tmp_path)
    first=TimedSelfReport('u','j1',1000,1001,3,'project:mood:1_10',record_id='r1',consent_epoch='epoch1')
    collection.record(first,now=1002)
    collection.record(replace(first,observation_id='j2',record_id='r2',known_at=2000),now=2100)
    data,quality=prepare([collection.export_all('u')])
    assert quality['eligible_snapshots']==1 and quality['excluded_snapshots']['reconstructed_or_legacy']==1
    assert len(data[0]['snapshots'])==1

def test_legacy_import_can_be_corrected(tmp_path: Path)->None:
    """上一轮没有逻辑ID字段的自评可以追加更正，不能覆盖原值。"""
    collection=setup_collection(tmp_path)
    first=TimedSelfReport('u','legacy-record',1000,1001,3,'project:mood:1_10')
    collection.record(first,now=1002)
    second=replace(first,observation_id='revision2',record_id='legacy-record',known_at=2000,value=6,revision=2,supersedes_id='legacy-record')
    collection.record(second,now=2001)
    assert collection.export('u',1500)==[first] and collection.export('u',2500)==[second]
