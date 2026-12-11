"""真实连续自评的采集与因果导出；缺失记录保持缺失。"""
from __future__ import annotations
from dataclasses import asdict
import json
import math
import time
from typing import Any
from assessment.longitudinal_memory import EventMemoryStore
from shared import TimedSelfReport

SCALES={'project:mood:1_10':(1.,10.),'openesm:kuczynski:depressed:0_10':(0.,10.),'openesm:bailon:valence:-50_50':(-50.,50.)}


class LongitudinalCollection:
    """与事件同库事务检查同意；采集值始终保留原量表。"""

    def __init__(self, store: EventMemoryStore) -> None:
        self.store=store
        with store._connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS reports(user_id TEXT,observation_id TEXT,known_at REAL,payload TEXT,PRIMARY KEY(user_id,observation_id))')
            db.execute('CREATE TABLE IF NOT EXISTS traces(user_id TEXT,observation_id TEXT,known_at REAL,payload TEXT,PRIMARY KEY(user_id,observation_id))')
            db.execute('CREATE TABLE IF NOT EXISTS snapshots(user_id TEXT,observation_id TEXT,known_at REAL,payload TEXT,PRIMARY KEY(user_id,observation_id))')
            db.execute('CREATE TABLE IF NOT EXISTS collection_consent(user_id TEXT PRIMARY KEY,enabled INTEGER,epoch TEXT NOT NULL)')
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS reports_logical_revision ON reports(user_id,json_extract(payload,'$.record_id'),json_extract(payload,'$.consent_epoch'),json_extract(payload,'$.revision')) WHERE json_extract(payload,'$.record_id')!=''")

    def collection_consent(self,user_id: str,enabled: bool,epoch: str) -> None:
        """自动采集单独授权；更换授权批次后旧队列不能恢复记录。"""
        if type(enabled) is not bool or not user_id or len(user_id)>160 or not epoch or len(epoch)>160: raise ValueError('采集授权无效')
        with self.store._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            memory=db.execute('SELECT enabled FROM consent WHERE user_id=?',(user_id,)).fetchone()
            if enabled and (not memory or not memory[0]):raise ValueError('请先开启本人跨会话记录')
            db.execute('INSERT OR REPLACE INTO collection_consent VALUES (?,?,?)',(user_id,int(enabled),epoch))
            if not enabled:
                for table in ('reports','traces','snapshots'):db.execute(f'DELETE FROM {table} WHERE user_id=?',(user_id,))

    def collection_status(self,user_id: str) -> dict[str,Any]:
        """不返回内容，仅返回本人的自动采集状态。"""
        with self.store._connect() as db:
            row=db.execute('SELECT enabled,epoch FROM collection_consent WHERE user_id=?',(user_id,)).fetchone()
        return {'enabled':bool(row and row[0] and self.store.enabled(user_id)),'epoch':row[1] if row else None}

    def record(self, item: TimedSelfReport, now: float | None = None) -> None:
        """拒绝未来、非自评、未知尺度与覆盖既有观测。"""
        now=time.time() if now is None else now
        if item.source!='self_report' or item.source_schema not in SCALES:
            raise ValueError('采集只接受声明量表的本人自评')
        if not item.user_id or len(item.user_id)>160 or not item.observation_id or len(item.observation_id)>160:
            raise ValueError('观测身份无效')
        if type(item.revision) is not int or item.revision<1 or len(item.record_id)>160 or len(item.consent_epoch)>160:
            raise ValueError('自评修订契约无效')
        if item.revision>1 and (not item.supersedes_id or not item.record_id):raise ValueError('修订必须指向之前的观测')
        if not all(type(x) in (float,int) and math.isfinite(x) for x in (item.value,item.observed_at,item.known_at)) or not 0<item.observed_at<=item.known_at<=now:
            raise ValueError('观测或获知时间无效')
        lo,hi=SCALES[item.source_schema]
        if not lo<=item.value<=hi: raise ValueError('原始量表越界')
        payload=json.dumps(asdict(item),ensure_ascii=False,sort_keys=True,allow_nan=False)
        with self.store._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            consent=db.execute('SELECT enabled FROM consent WHERE user_id=?',(item.user_id,)).fetchone()
            if not consent or not consent[0]: raise ValueError('尚未开启连续记录')
            if item.consent_epoch:
                state=db.execute('SELECT enabled,epoch FROM collection_consent WHERE user_id=?',(item.user_id,)).fetchone()
                if not state or not state[0] or state[1]!=item.consent_epoch:raise ValueError('collection_consent_epoch_mismatch')
            old=db.execute('SELECT payload FROM reports WHERE user_id=? AND observation_id=?',(item.user_id,item.observation_id)).fetchone()
            if old:
                if old[0]!=payload: raise ValueError('观测ID已存在，禁止覆盖历史')
            else:
                if item.revision>1:
                    previous=db.execute('SELECT payload FROM reports WHERE user_id=? AND observation_id=?',(item.user_id,item.supersedes_id)).fetchone()
                    if not previous:raise ValueError('previous_revision_missing')
                    prior=TimedSelfReport(**json.loads(previous[0]))
                    if (prior.record_id or prior.observation_id)!=item.record_id or prior.revision+1!=item.revision or prior.consent_epoch!=item.consent_epoch or prior.known_at>item.known_at:
                        raise ValueError('自评修订顺序不匹配')
                import sqlite3
                try:db.execute('INSERT INTO reports VALUES (?,?,?,?)',(item.user_id,item.observation_id,item.known_at,payload))
                except sqlite3.IntegrityError as exc:raise ValueError('同一自评版本已经存在，请重新读取') from exc
        snapshot=self.snapshot(item.user_id,'近期生活 学业 家庭 社交 支持偏好',item.known_at)
        snapshot['received_at']=now
        snapshot['snapshot_status']='captured_near_submission' if now-item.known_at<=5 else 'reconstructed_asof_from_versioned_records'
        with self.store._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            active=db.execute('SELECT enabled FROM consent WHERE user_id=?',(item.user_id,)).fetchone()
            epoch=db.execute('SELECT enabled,epoch FROM collection_consent WHERE user_id=?',(item.user_id,)).fetchone()
            original=db.execute('SELECT 1 FROM reports WHERE user_id=? AND observation_id=?',(item.user_id,item.observation_id)).fetchone()
            if active and active[0] and original and (not item.consent_epoch or (epoch and epoch[0] and epoch[1]==item.consent_epoch)):
                db.execute('INSERT OR IGNORE INTO snapshots VALUES (?,?,?,?)',
                           (item.user_id,item.observation_id,item.known_at,json.dumps(snapshot,ensure_ascii=False,allow_nan=False)))

    def record_trace(self, user_id: str, observation_id: str, known_at: float, observation: dict[str,Any], source_sha256: str,
                     conversation_id: str='',base_fingerprint: str='',require_collection: bool=False) -> None:
        """保存当时实际推理的概率和来源，不保存原始画面或把它当自评。"""
        p=observation.get('probabilities',[])
        if observation.get('available') is not True: return
        if observation.get('labels')!=['negative','neutral','positive'] or len(p)!=3 or not all(type(x) in (int,float) and math.isfinite(x) and 0<=x<=1 for x in p) or abs(sum(p)-1)>1e-5:
            raise ValueError('模型观测的类别契约无效')
        if not observation_id or len(observation_id)>160 or not 0<known_at<=time.time(): raise ValueError('模型观测身份或时间无效')
        import re
        if not re.fullmatch('[a-f0-9]{64}',source_sha256): raise ValueError('模型观测缺少文字出处摘要')
        payload={'known_at':known_at,'observation_id':observation_id,'task':'sentiment_polarity_3',
                 'source_sha256':source_sha256,
                 'model_id':str(observation.get('model_id',''))[:200], 'probabilities':p,
                 'observed_modalities':observation.get('observed_modalities',[]), 'is_self_report':False}
        payload.update(conversation_id=conversation_id,base_fingerprint=base_fingerprint,
                       mode='TV' if 'visual' in payload['observed_modalities'] else 'T')
        with self.store._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            consent=db.execute('SELECT enabled FROM consent WHERE user_id=?',(user_id,)).fetchone()
            if not consent or not consent[0]: return
            if require_collection:
                status=db.execute('SELECT enabled FROM collection_consent WHERE user_id=?',(user_id,)).fetchone()
                if not status or not status[0]:return
            db.execute('INSERT OR IGNORE INTO traces VALUES (?,?,?,?)',(user_id,observation_id,known_at,json.dumps(payload,ensure_ascii=False,allow_nan=False)))

    def export(self, user_id: str, as_of: float | None = None) -> list[TimedSelfReport]:
        """只返回本人且截止前实际已知的观测，供离线锁定协议使用。"""
        as_of=time.time() if as_of is None else as_of
        with self.store._connect() as db:
            db.execute('BEGIN')
            consent=db.execute('SELECT enabled FROM consent WHERE user_id=?',(user_id,)).fetchone()
            if not consent or not consent[0]: return []
            rows=db.execute('SELECT payload FROM reports WHERE user_id=? AND known_at<=? ORDER BY known_at,observation_id',(user_id,as_of)).fetchall()
        latest={}
        for (payload,) in rows:
            item=TimedSelfReport(**json.loads(payload))
            key=item.record_id or item.observation_id
            previous=latest.get(key)
            if previous is None or (item.known_at,item.revision,item.observation_id)>(previous.known_at,previous.revision,previous.observation_id):latest[key]=item
        return sorted(latest.values(),key=lambda r:(r.known_at,r.observation_id))

    def context_history(self, user_id: str, conversation: str, mode: str, fingerprint: str,
                        cutoff: float, exclude: str) -> list[dict[str,Any]]:
        """先按本人、授权、会话、模型和时间筛选，再截取最近十条。"""
        with self.store._connect() as db:
            rows=db.execute("""
                SELECT t.payload FROM traces t JOIN consent m ON m.user_id=t.user_id
                JOIN collection_consent c ON c.user_id=t.user_id
                WHERE t.user_id=? AND m.enabled=1 AND c.enabled=1
                AND t.known_at BETWEEN ? AND ? AND t.observation_id!=?
                AND json_extract(t.payload,'$.conversation_id')=?
                AND json_extract(t.payload,'$.mode')=? AND json_extract(t.payload,'$.base_fingerprint')=?
                ORDER BY t.known_at DESC,t.observation_id DESC LIMIT 10
            """,(user_id,cutoff-86400,cutoff,exclude,conversation,mode,fingerprint)).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]

    def snapshot(self, user_id: str, query: str, as_of: float) -> dict[str,Any]:
        """导出同一人的实际自评与当时事件；没有观测时不补造记录。"""
        recall=self.store.active_at(user_id,as_of)
        traces=[]
        if recall.enabled:
            with self.store._connect() as db:
                records=db.execute('SELECT payload FROM traces WHERE user_id=? AND known_at<=? ORDER BY known_at DESC LIMIT 64',(user_id,as_of)).fetchall()
            traces=[json.loads(row[0]) for row in records]
        return {'schema':'paired_longitudinal_snapshot.v1','user_id':user_id,'as_of':as_of,
                'reports':[asdict(x) for x in self.export(user_id,as_of)],
                'events':[asdict(x) for x in recall.items],
                'multimodal_observations':traces, 'multimodal_status':'observed' if traces else 'not_collected',
                'paired_effect_validated':False}

    def export_snapshots(self, user_id: str) -> list[dict[str,Any]]:
        """导出采集当时保存的输入快照，禁止使用今天的记忆回填过去。"""
        if not self.store.enabled(user_id): return []
        with self.store._connect() as db:
            rows=db.execute('SELECT payload FROM snapshots WHERE user_id=? ORDER BY known_at,observation_id',(user_id,)).fetchall()
        return [json.loads(row[0]) for row in rows]

    def export_all(self, user_id: str) -> dict[str,Any]:
        """本人完整导出包含已结束事件和所有观测，避免只导出召回子集。"""
        now=time.time(); result=self.snapshot(user_id,'',now)
        result['snapshots']=self.export_snapshots(user_id)
        result['memory_versions']=[];result['observation_traces']=[]
        result['report_versions']=[]
        with self.store._connect() as db:
            db.execute('BEGIN')
            consent=db.execute('SELECT enabled FROM consent WHERE user_id=?',(user_id,)).fetchone()
            if consent and consent[0]:
                result['memory_versions']=[json.loads(r[0]) for r in db.execute('SELECT payload FROM events WHERE user_id=? ORDER BY known_at,event_id,version',(user_id,)).fetchall()]
                result['observation_traces']=[json.loads(r[0]) for r in db.execute('SELECT payload FROM traces WHERE user_id=? ORDER BY known_at,observation_id',(user_id,)).fetchall()]
                result['report_versions']=[json.loads(r[0]) for r in db.execute('SELECT payload FROM reports WHERE user_id=? ORDER BY known_at,observation_id',(user_id,)).fetchall()]
        return result
