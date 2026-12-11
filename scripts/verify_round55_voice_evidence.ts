import assert from 'node:assert/strict';
import { captureVoiceSnapshot, parseSpeechEvidence } from '../client/src/services/voiceTurnEvidence';
import type { VoiceAnalysis } from '../client/src/types/multimodal.types';

const metrics = {
  timestamp: 1_000,
  duration: 4,
  isRecording: true,
  energy: { mean: -21, std: 2, peakRatio: .3 },
  pitch: { mean: 170, std: 11, range: 51, min: 120, max: 200 },
  rate: { speechRate: 4, tempo: 'normal', regularity: .6 },
  pauses: { ratio: .1, count: 1, avgDuration: .3, longPauseCount: 0 },
  spectral: { centroid: 2, rolloff: 2, flatness: .1 },
  riskScore: .2,
  detectedEmotion: '中性',
} as VoiceAnalysis;

const captured = captureVoiceSnapshot(metrics, 1_100);
assert.ok(captured);
assert.deepEqual(captured.capture, { sampled_at_ms: 1_000, finalized_at_ms: 1_100, scope: 'call_window_at_final' });
metrics.energy.mean = -50;
assert.equal((captured.energy as { mean: number }).mean, -21);
for (const unusable of [
  { ...metrics, duration: 0 }, { ...metrics, timestamp: 1_200 },
  { ...metrics, timestamp: -2_000 }, { ...metrics, isRecording: false },
  { ...metrics, energy: { ...metrics.energy, mean: Number.NaN } },
]) assert.equal(captureVoiceSnapshot(unusable, 1_100), undefined);

const good = { speech_evidence: { status: 'available', scope: 'call_window_at_final', distance: .33 } };
assert.deepEqual(parseSpeechEvidence(good), { status: 'available', distance: .33 });
assert.deepEqual(parseSpeechEvidence({ mis: .95, has_voice_input: true }), { status: 'unavailable' });
assert.deepEqual(parseSpeechEvidence({ ...good, speech_evidence: { ...good.speech_evidence, distance: Infinity } }),
  { status: 'unavailable' });
console.log('Voice snapshot, stale/missing evidence and verified display checks passed.');
