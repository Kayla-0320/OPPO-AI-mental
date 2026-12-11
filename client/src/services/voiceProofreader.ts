import api from './api';
import type { VoiceCorrection, VoiceProofreadTarget } from './voiceDraft';

export type VoiceProofreadContext = { role: 'user' | 'assistant'; text: string };

type Request = { target: VoiceProofreadTarget; context: VoiceProofreadContext[]; dueAt: number };
type InFlight = { request: Request; controller: AbortController; done: Promise<void> };

const pauseMs = 360;
const minRequestIntervalMs = 1400;
const sendWaitMs = 600;

/** 为识别中的语音片段安排短校对请求。 */
export class VoiceProofreader {
  private queued: Request | null = null;
  private active: InFlight | null = null;
  private last: VoiceProofreadTarget | null = null;
  private lastStarted = 0;
  private timer: ReturnType<typeof setTimeout> | undefined;

  constructor(private readonly onChange: () => void) {}

  enqueue(target: VoiceProofreadTarget, context: VoiceProofreadContext[]): void {
    if (this.last?.segment === target.segment && this.last.text === target.text) {
      if (this.queued?.target.segment === target.segment) this.queued = null;
      this.schedule();
      return;
    }
    this.queued = { target, context, dueAt: Date.now() + (target.final ? 0 : pauseMs) };
    this.schedule();
  }

  /** 发送优先复用正在进行的校对，只给这份草稿一个短等待窗口。 */
  async waitFor(draft: symbol): Promise<void> {
    const deadline = Date.now() + sendWaitMs;
    while (Date.now() < deadline) {
      if (!this.active && this.queued?.target.draft === draft) this.start();
      const job = this.active;
      if (!job || job.request.target.draft !== draft) return;
      let timer: ReturnType<typeof setTimeout> | undefined;
      try {
        await Promise.race([
          job.done,
          new Promise<void>(resolve => { timer = setTimeout(resolve, Math.max(0, deadline - Date.now())); }),
        ]);
      } finally {
        clearTimeout(timer);
      }
    }
  }

  discard(draft: symbol): void {
    if (this.queued?.target.draft === draft) this.queued = null;
    if (this.active?.request.target.draft === draft) this.active.controller.abort();
    this.schedule();
  }

  reset(): void {
    this.queued = null;
    this.active?.controller.abort();
    this.active = null;
    this.last = null;
    this.lastStarted = 0;
    clearTimeout(this.timer);
  }

  private schedule(): void {
    clearTimeout(this.timer);
    if (this.active || !this.queued) return;
    const due = Math.max(this.queued.dueAt, this.lastStarted + minRequestIntervalMs);
    this.timer = setTimeout(() => this.start(), Math.max(0, due - Date.now()));
  }

  private start(): void {
    const request = this.queued;
    if (this.active || !request) return;
    this.queued = null;
    clearTimeout(this.timer);
    if (!request.target.isCurrent()) return;
    const controller = new AbortController();
    this.last = request.target;
    this.lastStarted = Date.now();
    const done = this.check(request, controller.signal).finally(() => {
      if (this.active?.controller !== controller) return;
      this.active = null;
      this.schedule();
    });
    this.active = { request, controller, done };
  }

  private async check({ target, context }: Request, signal: AbortSignal): Promise<void> {
    try {
      const { data } = await api.post<unknown, { data: VoiceCorrection[] }>(
        '/consultation/voice-proofread', { text: target.text, context }, { signal, timeout: 2600 },
      );
      if (!signal.aborted && Array.isArray(data) && target.apply(data)) this.onChange();
    } catch {
      // 可选校对失败时保留本地识别，继续录音和发送。
    }
  }
}
