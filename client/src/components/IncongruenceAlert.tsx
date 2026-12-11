import { Typography } from 'antd';
import type { SpeechEvidence } from '../services/voiceTurnEvidence';

/** 只展示由后台核验的通话摘要差异。 */
export default function IncongruenceAlert({ evidence }: { evidence: SpeechEvidence | null }) {
  if (evidence?.status !== 'available') {
    return <Typography.Text type="secondary">本轮暂未记录可核对的声学依据。</Typography.Text>;
  }
  return <div>
    <Typography.Text strong>文字与声音线索差异 {evidence.distance.toFixed(3)}</Typography.Text>
    <Typography.Paragraph type="secondary" style={{ marginBottom: 0 }}>
      来自这一轮定稿时的通话窗摘要。这个数值是两类线索的差异参考，理解以你自己的描述为准。
    </Typography.Paragraph>
  </div>;
}
