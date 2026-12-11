import { useState } from 'react';
import { Tabs, Typography } from 'antd';
import { FusionEvidence, QualityEvidence } from './InnovationEvidence';
import PersonalSupportAgent from './PersonalSupportAgent';
import LongitudinalMemoryPanel from './LongitudinalMemoryPanel';
import type { InnovationReference, MemoryReference } from '../services/innovationPresentation';
import './chat-companion.css';
import type { LiveQualityState } from './LiveQualityPreview';

export type CompanionTab = 'fusion' | 'quality' | 'memory' | 'tracking';

/** 陪伴属于当前倾诉工作区；切换能力时保持聊天与支持活动挂载。 */
export default function ChatCompanionPanel({ reference, memoryReferences, recordedAt, currentQuote, replyFailed, waiting, activeTab, onTabChange, refreshKey, liveQuality }: {
  reference: InnovationReference | null; recordedAt?: string; waiting: boolean;
  currentQuote?: string; replyFailed: boolean;
  memoryReferences: MemoryReference[] | null;
  activeTab: CompanionTab; onTabChange: (tab: CompanionTab) => void; refreshKey: string;
  liveQuality?: LiveQualityState;
}) {
  const [consentRevision, setConsentRevision] = useState(0);
  return <div className="chat-companion-panel" data-testid="chat-companion-panel">
    <Tabs activeKey={activeTab} onChange={key => onTabChange(key as CompanionTab)} size="small" items={[
      { key: 'fusion', label: '图文理解', children: <>
        <Typography.Title level={5}>我是怎么理解你的</Typography.Title>
        {!waiting && recordedAt && <Typography.Paragraph type="secondary" className="chat-companion-source">
          这一轮 · {new Date(recordedAt).toLocaleString('zh-CN')}
        </Typography.Paragraph>}
        {waiting ? <Typography.Paragraph type="secondary" role="status">等这一轮回复完成后，这里会显示可用的依据。</Typography.Paragraph>
          : replyFailed ? <Typography.Paragraph type="secondary" role="status">这轮回复没有完成。可以在聊天区重试。</Typography.Paragraph>
            : reference?.available || reference?.turn?.mode === 'text_only_fallback' ? <FusionEvidence reference={reference} />
              : recordedAt ? <section className="ie-turn-fallback" data-testid="fusion-turn-fallback" aria-label="本轮图文理解状态">
                <Typography.Text strong>{reference?.reason === 'model_unavailable_or_artifact_mismatch'
                  ? '图文分析暂时不可用' : '本轮暂无图文分析结果'}</Typography.Text>
                <Typography.Paragraph type="secondary">这轮对话已回复。</Typography.Paragraph>
                {currentQuote && <>
                  <Typography.Text type="secondary">本轮对话中记录的原话</Typography.Text>
                  <blockquote>{currentQuote}</blockquote>
                </>}
              </section>
                : <Typography.Paragraph type="secondary">发出第一条消息后，这里会显示本轮可用的依据。</Typography.Paragraph>}
      </> },
      { key: 'quality', label: '质量纠偏', children: <>
        <Typography.Title level={5}>画面清不清楚，一眼就知道</Typography.Title>
        <Typography.Paragraph type="secondary" className="chat-companion-source">{recordedAt && !waiting ? `这一轮 · ${new Date(recordedAt).toLocaleString('zh-CN')}` : '实时预览随摄像头更新；下方是每轮对话的质量检查记录。'}</Typography.Paragraph>
        <QualityEvidence reference={reference} waiting={waiting} live={liveQuality} active={activeTab === 'quality'} />
      </> },
      { key: 'memory', label: '跨会话记录', children: <LongitudinalMemoryPanel
        references={waiting ? null : memoryReferences} active={activeTab === 'memory'}
        onConsentChange={() => setConsentRevision(revision => revision + 1)} /> },
      { key: 'tracking', label: '持续陪伴', forceRender: true, children: <>
        <PersonalSupportAgent embedded refreshKey={refreshKey} showMemory={false} consentRevision={consentRevision} />
      </> },
    ]} />
  </div>;
}
