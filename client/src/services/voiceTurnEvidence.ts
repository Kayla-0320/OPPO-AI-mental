import type { VoiceAnalysis } from '../types/multimodal.types';

const MAX_SNAPSHOT_AGE_MS = 3_000;

/** 在话语定稿时复制通话窗摘要。排队和网络延迟只影响发送时间。 */
export function captureVoiceSnapshot(metrics: VoiceAnalysis, capturedAt: number): Record<string, unknown> | undefined {
  const age = capturedAt - metrics.timestamp;
  if (!metrics.isRecording || !Number.isFinite(metrics.duration) || metrics.duration <= 0
    || !Number.isFinite(age) || age < 0 || age > MAX_SNAPSHOT_AGE_MS
    || ![metrics.energy.mean, metrics.pitch.range, metrics.rate.speechRate, metrics.pauses.ratio].every(Number.isFinite)) {
    return undefined;
  }
  return {
    pitch: { ...metrics.pitch },
    energy: { ...metrics.energy },
    rate: { ...metrics.rate },
    pauses: { ...metrics.pauses },
    spectral: { ...metrics.spectral },
    riskScore: metrics.riskScore,
    detectedEmotion: metrics.detectedEmotion,
    capture: { sampled_at_ms: metrics.timestamp, finalized_at_ms: capturedAt, scope: 'call_window_at_final' },
  };
}

export type SpeechEvidence = { status: 'unavailable' } | { status: 'available'; distance: number };

/** 差异依据只采用后台对应回复上核验过的原始字段。 */
export function parseSpeechEvidence(value: unknown): SpeechEvidence | null {
  if (value === null || typeof value !== 'object') return null;
  const result = value as { speech_evidence?: { status?: unknown; scope?: unknown; distance?: unknown } };
  const speech = result.speech_evidence;
  if (speech?.status !== 'available' || speech.scope !== 'call_window_at_final' || typeof speech.distance !== 'number'
    || !Number.isFinite(speech.distance) || speech.distance < 0 || speech.distance > 2) return { status: 'unavailable' };
  return { status: 'available', distance: speech.distance };
}
