import { useCallback, useEffect, useRef, useState } from 'react';
import { Alert, Button, Input, Space, Switch, Typography } from 'antd';
import api from '../services/api';
import type { MemoryReference } from '../services/innovationPresentation';

interface EventMemory {
  event_id: string; fact: string; topic: string; version: number; status: string; kind: 'event' | 'preference';
  effective_at?: number; expires_at?: number | null;
}
type View = { enabled: boolean; items: EventMemory[] };

/** 只保存本人明确添加的记录，关闭时一并清除本服务内的事件和自评。 */
export default function LongitudinalMemoryPanel({ references = null, active = true, onConsentChange }: {
  references?: MemoryReference[] | null; active?: boolean; onConsentChange?: () => void;
} = {}): JSX.Element {
  const [view, setView] = useState<View | null>(null);
  const [collection, setCollection] = useState<{ enabled: boolean; pending: number; delivered: number; cleanupPending?: boolean } | null>(null);
  const [fact, setFact] = useState(''); const [topic, setTopic] = useState('近期生活');
  const [editing, setEditing] = useState<EventMemory | null>(null);
  const pendingEventId = useRef<string | null>(null);
  const loadRevision = useRef(0);
  const [busy, setBusy] = useState(false); const [error, setError] = useState(''); const [notice, setNotice] = useState('');
  const load = useCallback(async (): Promise<void> => {
    const revision = ++loadRevision.current;
    let memoryLoaded = false;
    try {
      const result = await api.get<unknown, { data: View }>('/longitudinal/memory');
      if (revision !== loadRevision.current) return;
      if (typeof result.data?.enabled !== 'boolean' || !Array.isArray(result.data.items)
        || !result.data.items.every(item => item && typeof item.event_id === 'string'
          && typeof item.topic === 'string' && typeof item.fact === 'string' && Number.isInteger(item.version))) {
        throw new Error('跨会话记录暂时无法读取');
      }
      setView(result.data);
      memoryLoaded = true;
      const tracked = await api.get<unknown, { data: { enabled: boolean; pending: number; delivered: number; cleanupPending?: boolean } }>('/longitudinal/collection/status');
      if (revision === loadRevision.current) setCollection(tracked.data);
    }
    catch (failure) {
      if (revision !== loadRevision.current) return;
      if (!memoryLoaded) setView(null);
      setError((failure as Error).message || '跨会话记录暂不可用');
    }
  }, []);
  useEffect(() => { if (active) void load(); }, [active, references, load]);
  useEffect(() => {
    if (!collection?.pending && !collection?.cleanupPending) return;
    const timer = window.setInterval(() => { void load(); }, 10000); return () => window.clearInterval(timer);
  }, [collection?.pending, collection?.cleanupPending, load]);
  const action = async (work: () => Promise<unknown>): Promise<void> => {
    if (busy) return; setBusy(true); setError(''); setNotice('');
    try { await work(); await load(); } catch (failure) { setError((failure as Error).message || '记录尚未保存，请重试'); }
    finally { setBusy(false); }
  };
  const save = (): void => { void action(async () => {
    if (!editing && !pendingEventId.current) pendingEventId.current = crypto.randomUUID();
    const result = await api.post<unknown, { data: EventMemory }>('/longitudinal/memory', { fact, topic, expectedVersion: editing?.version || 0,
      eventId: editing?.event_id || pendingEventId.current, ...(editing ? { kind: editing.kind, status: editing.status } : {}) });
    if (result.data.version > 0) setNotice(`已保存第 ${result.data.version} 版，下次相关对话会按最新有效记录检索。`);
    setFact(''); setEditing(null); pendingEventId.current = null;
  }); };
  return <Space direction="vertical" style={{ width: '100%' }}>
    <Typography.Text strong>下次聊天也能用到的记录</Typography.Text>
    <Typography.Text type="secondary">只保存你主动添加的内容。可以修改、标记结束或删除；关闭后会清除这里的记录和导入的自评。</Typography.Text>
    {error && <Alert type="warning" message={error} action={!view && <Button size="small" onClick={() => {
      setError('');
      void load();
    }}>重试</Button>} />}
    {notice && <Typography.Text role="status">{notice}</Typography.Text>}
    {view && <>
      <Space><Switch aria-label="跨会话记录" checked={view.enabled} disabled={busy}
        onChange={(enabled) => { void action(async () => {
          await api.post('/longitudinal/consent', { enabled });
          onConsentChange?.();
          if (!enabled) setView({ enabled: false, items: [] });
          setEditing(null); setFact('');
        }); }} />
        <Typography.Text>允许使用这些跨会话记录</Typography.Text></Space>
      {view.enabled && <>
        {references && <section className="chat-turn-evidence" aria-label="本轮记忆召回">
          <Typography.Text strong>本轮记忆召回</Typography.Text>
          {references.length ? references.map(ref => {
            const item = view.items.find(row => row.event_id === ref.event_id);
            const now = Date.now() / 1000;
            const valid = item?.status === 'active' && (item.effective_at ?? 0) <= now
              && (item.expires_at == null || now < item.expires_at);
            const exact = valid && item.version === ref.version;
            const label = !item ? '当前列表未找到该记录' : !valid ? '当前已失效'
              : exact ? '当前有效' : `已更新为第 ${item.version} 版`;
            return <div key={ref.event_id}><Typography.Text type="secondary">第 {ref.version} 版 · {
              label
            }</Typography.Text>{exact && <Typography.Paragraph style={{ marginBottom: 0 }}>{item.fact}</Typography.Paragraph>}</div>;
          }) : <div><Typography.Text type="secondary">这轮没有召回相关记录。</Typography.Text></div>}
        </section>}
        <Space><Switch aria-label="自动保存心情自评" checked={collection?.enabled ?? false} disabled={busy || !collection}
          onChange={enabled => { void action(async () => {
            const result = await api.post<unknown, { data: { cleanupPending: boolean } }>('/longitudinal/collection/consent', { enabled });
            setCollection(old => old ? { ...old, enabled, cleanupPending: result.data.cleanupPending } : old);
            onConsentChange?.();
            if (result.data.cleanupPending) setNotice('已停止新自评采集。旧采集副本尚未完成清除，服务恢复后会继续处理。');
          }); }} />
          <Typography.Text>自动保存每次心情自评</Typography.Text></Space>
        <Typography.Text type="secondary">用于连续跟踪，也会保存当时已有的事件和辅助模型观测。更正会保留修订时间；关闭会清除采集副本，原心情打卡仍保留。</Typography.Text>
        {collection?.enabled && <Typography.Text type="secondary">已保存 {collection.delivered} 次自评{collection.pending ? `，另有 ${collection.pending} 次等待同步，系统会自动重试。` : '。'}</Typography.Text>}
        {collection?.cleanupPending && <Typography.Text type="warning">旧采集副本尚未完成清除，恢复后会自动继续处理。</Typography.Text>}
        <Input aria-label="记录话题" value={topic} maxLength={100} onChange={e => setTopic(e.target.value)} placeholder="例如：学业、朋友、支持偏好" />
        <Input.TextArea aria-label="跨会话记录内容" value={fact} maxLength={500} onChange={e => setFact(e.target.value)} placeholder="写下一件你希望下次聊天仍能记住的事" />
        <Space><Button disabled={busy || !fact.trim() || !topic.trim()} onClick={save}>{editing ? '保存修改' : '添加记录'}</Button>
          {editing && <Button onClick={() => { setEditing(null); setFact(''); }}>取消修改</Button>}</Space>
        {view.items.map(item => <div key={item.event_id} className="chat-memory-record">
          <Typography.Text type="secondary">{item.topic} · 第 {item.version} 版</Typography.Text>
          <Typography.Paragraph style={{ marginBottom: 4 }}>{item.fact}{item.status !== 'active' ? '（已结束）' : ''}</Typography.Paragraph>
          <Space>
            <Button size="small" disabled={busy} onClick={() => { setEditing(item); setFact(item.fact); setTopic(item.topic); }}>修改</Button>
            {item.status === 'active' && <Button size="small" disabled={busy} onClick={() => { void action(() => api.post('/longitudinal/memory', {
              eventId: item.event_id, expectedVersion: item.version, fact: item.fact, topic: item.topic, kind: item.kind, status: 'resolved',
            })); }}>这件事结束了</Button>}
            <Button size="small" disabled={busy} onClick={() => { void action(() => api.delete(`/longitudinal/memory/${encodeURIComponent(item.event_id)}`)); }}>删除</Button>
          </Space>
        </div>)}
        <Button disabled={busy} onClick={() => { void action(async () => {
          const result = await api.post<unknown, { data: { imported: number } }>('/longitudinal/sync-self-reports', {});
          setNotice(`已整理 ${result.data.imported} 条已有自评。`);
        }); }}>导入已有自评用于连续记录</Button>
      </>}
    </>}
  </Space>;
}
