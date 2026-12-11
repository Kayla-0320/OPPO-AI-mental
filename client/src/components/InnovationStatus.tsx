import { useState } from 'react';
import { Button, Drawer, Space, Tag, Typography } from 'antd';
import { innovationFromSentiment, replyReferencesFromSentiment } from '../services/innovationPresentation';
import { FusionEvidence, QualityEvidence, CompanionLink } from './InnovationEvidence';

/** 说明实际采用的证据及质量降级，不展示内部分类或心理断言。 */
export default function InnovationStatus({ sentiment }: { sentiment?: string }) {
  const [open, setOpen] = useState(false);
  const reference = innovationFromSentiment(sentiment);
  const sources = replyReferencesFromSentiment(sentiment);
  if (!reference && !sources?.length) return null;
  const listening = sources?.length
    ? `本轮回复参考了${sources.join('、')}`
    : sources ? '本轮回复未使用画面或声学参考' : '本轮感知详情';
  return <><div className="ie-status" data-testid="innovation-turn-status">
    <Tag color={sources?.length ? 'purple' : 'default'}>{listening}</Tag>
    {reference && <Button type="link" size="small" onClick={() => setOpen(true)}>为什么这样理解</Button>}
  </div>{reference && <Drawer title="本轮感知详情" open={open} onClose={() => setOpen(false)} width={Math.min(560, window.innerWidth)}>
    <Typography.Text type="secondary">这些是自动识别的线索。你对自己感受的描述优先。</Typography.Text>
    <Typography.Title level={5}>识别参考</Typography.Title><FusionEvidence reference={reference} />
    <Typography.Title level={5} style={{ marginTop: 28 }}>采样质量</Typography.Title><QualityEvidence reference={reference} />
    <Space style={{ marginTop: 24 }}><CompanionLink onClick={() => setOpen(false)} /></Space>
  </Drawer>}</>;
}
