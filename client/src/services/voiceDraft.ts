export type VoiceDraftEvent = {
  type: 'partial' | 'final';
  text: string;
  /**
   * 仅 final：`'autocut'` 表示服务端在超过长度上限时于自然停顿处自动切段。
   *
   * 它只是**分段边界**，不是"这一轮说完了" —— 文字仍属于同一条消息，
   * 所以不能清掉 `pending`。见 `VoiceDraft.receive`。
   */
  reason?: string;
};

export type VoiceCorrection = { start: number; from: string; to: string };

export interface VoiceProofreadTarget {
  draft: symbol;
  segment: symbol;
  text: string;
  final: boolean;
  isCurrent(): boolean;
  apply(corrections: VoiceCorrection[]): boolean;
}

type AnchoredCorrection = VoiceCorrection & { prefix: string };
const asrPunctuation = /[\s，。！？、；：,.!?;:]/;

function locateCorrection(raw: string, patch: AnchoredCorrection): number | null {
  if (raw.startsWith(patch.prefix)) return patch.prefix.length - patch.from.length;
  // 定稿会补标点。允许标点改变处于替换词之外的位置，仍要求前缀的原字全部匹配。
  const expected = [...patch.prefix].filter(char => !asrPunctuation.test(char)).join('');
  let matched = 0;
  for (let i = 0; i < raw.length; i++) {
    if (asrPunctuation.test(raw[i])) continue;
    if (raw[i] !== expected[matched++]) return null;
    if (matched === expected.length) {
      const start = i + 1 - patch.from.length;
      return raw.slice(start, i + 1) === patch.from ? start : null;
    }
  }
  return null;
}

interface SpeechSegment {
  id: symbol;
  start: number;
  raw: string;
  displayed: string;
  corrections: AnchoredCorrection[];
}

/** 一段可编辑的语音草稿；识别修订只替换仍由识别器拥有的文本。 */
class Draft {
  readonly id = Symbol();
  text = '';
  private segment: SpeechSegment | null = null;
  private edited = false;
  private revision = 0;

  edit(text: string): void {
    if (text === this.text) return;
    // 用户一旦编辑，保护已有内容；后续只追加识别出的新尾部。
    this.invalidate();
    this.text = text;
    this.edited = !!this.segment?.raw;
  }

  invalidate(): void { this.revision++; }

  recognize(text: string, final: boolean): VoiceProofreadTarget | null {
    const segment = this.segment ?? {
      id: Symbol(), start: this.text.length, raw: '', displayed: '', corrections: [],
    };
    if (this.edited) {
      if (text.startsWith(segment.raw)) this.text += text.slice(segment.raw.length);
      segment.raw = text;
    } else {
      segment.raw = text;
      this.render(segment);
    }
    const target = this.edited ? null : this.target(segment, final);
    this.segment = final || (!text && !this.edited) ? null : segment;
    if (final) this.edited = false;
    return target;
  }

  private render(segment: SpeechSegment): boolean {
    segment.corrections = segment.corrections.flatMap(patch => {
      const start = locateCorrection(segment.raw, patch);
      return start === null ? [] : [{ ...patch, start }];
    });
    let updated = segment.raw;
    for (const { start, from, to } of segment.corrections) {
      updated = updated.slice(0, start) + to + updated.slice(start + from.length);
    }
    const changed = updated !== segment.displayed;
    this.text = this.text.slice(0, segment.start) + updated + this.text.slice(segment.start + segment.displayed.length);
    segment.displayed = updated;
    return changed;
  }

  private target(segment: SpeechSegment, final: boolean): VoiceProofreadTarget | null {
    const original = segment.raw;
    const text = original.slice(-120);
    if (text.length < 4 || (text.match(/[\u3400-\u9fff]/g)?.length ?? 0) < 4) return null;
    const offset = original.length - text.length;
    const revision = this.revision;
    const isCurrent = (): boolean => this.revision === revision
      && this.text.slice(segment.start, segment.start + segment.displayed.length) === segment.displayed;
    return {
      draft: this.id, segment: segment.id, text, final, isCurrent,
      apply: (corrections) => {
        if (!isCurrent()) return false;
        for (const patch of corrections) {
          if (!patch || !Number.isInteger(patch.start) || patch.start < 0
              || typeof patch.from !== 'string' || !patch.from
              || typeof patch.to !== 'string' || patch.from.length !== patch.to.length
              || text.slice(patch.start, patch.start + patch.from.length) !== patch.from) continue;
          const prefix = original.slice(0, offset + patch.start + patch.from.length);
          const start = locateCorrection(segment.raw, { ...patch, prefix });
          if (start === null || segment.corrections.some(
            other => start < other.start + other.from.length && other.start < start + patch.from.length,
          )) continue;
          segment.corrections.push({ ...patch, start, prefix });
        }
        return this.render(segment);
      },
    };
  }
}

/** 点击发送建立段边界；旧段定稿归本轮，之后的语音进入下一份草稿。 */
export class VoiceDraft {
  private draft = new Draft();
  private pending: Draft | null = null;
  get text(): string { return this.draft.text; }
  edit(text: string): void { this.draft.edit(text); }
  receive(event: VoiceDraftEvent): VoiceProofreadTarget | null {
    // 自动切段：文字接着写进当前草稿，但**不清 pending**。
    // 否则用户在切段那一刻点发送，待发送草稿的收尾会被这一条 final 顶掉。
    const autocut = event.type === 'final' && event.reason === 'autocut';
    const target = (this.pending ?? this.draft).recognize(event.text, event.type === 'final');
    if (event.type === 'final' && !autocut) this.pending = null;
    return target;
  }
  beginSend(): { draft: symbol; text: () => string; finish: () => void } {
    const submitted = this.draft;
    this.pending = submitted;
    this.draft = new Draft();
    return {
      draft: submitted.id,
      text: () => submitted.text,
      finish: () => {
        submitted.invalidate();
        if (this.pending === submitted) this.pending = null;
      },
    };
  }
}
