import { forecastDay } from './personal-forecast';

export const MULTI_DAY_HORIZONS = [3, 7] as const;
const FORECAST_LOOKBACK = 224;
export const MULTI_DAY_INPUT_DAYS = FORECAST_LOOKBACK + 28 + 7;
const RECENT_DAYS = 14;
const LOSS_DAYS = 28;
const MIN_ERRORS = 9;
const PRIOR = [.4, .2, .2, .2];
const TEMPERATURE = .45; // 0.05 on the normalized 0–1 scale.
const PSEUDO_DAYS = 5;
const MAX_INTERVAL_WIDTH = 8;

type Horizon = typeof MULTI_DAY_HORIZONS[number];
export type MoodRevision = { recordId: string; revision: number; score: number; observedAt: Date; knownAt: Date };
export type MoodDay = { day: number; score: number };
type Pending = { score: number; experts: number[] };
type Residual = { day: number; expertErrors: number[]; absError: number };
export interface MultiDayForecast {
  horizon: Horizon;
  method: 'multiscale_feedback_v1';
  targetDate: string;
  status: 'experimental' | 'abstain';
  reason?: 'latest_day_missing' | 'insufficient_history' | 'insufficient_mature_errors' | 'interval_too_wide';
  score?: number;
  errorBand?: { low: number; high: number; pairs: number };
  validatedForProject: false;
}
const median = (values: number[]) => {
  const sorted = values.sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
};
const dateLabel = (day: number) => new Date(day * 86400000).toISOString().slice(0, 10);

/** Reconstruct the last known version on each observation day. Later revisions stay out of replay. */
export function aggregateMoodDays(rows: MoodRevision[], now: Date): MoodDay[] {
  const today = forecastDay(now);
  const byRecord = new Map<string, MoodRevision>();
  for (const row of rows) {
    if (row.knownAt > now || row.observedAt > row.knownAt || !Number.isFinite(row.score) || row.score < 1 || row.score > 10) continue;
    const day = forecastDay(row.observedAt);
    if (day <= today - MULTI_DAY_INPUT_DAYS || day !== forecastDay(row.knownAt)) continue;
    const previous = byRecord.get(row.recordId);
    if (!previous || row.revision > previous.revision) byRecord.set(row.recordId, row);
  }
  const groups = new Map<number, { sum: number; n: number }>();
  for (const row of byRecord.values()) {
    const day = forecastDay(row.observedAt);
    const group = groups.get(day) ?? { sum: 0, n: 0 };
    group.sum += row.score;
    group.n++;
    groups.set(day, group);
  }
  return [...groups].sort(([a], [b]) => a - b).map(([day, g]) => ({ day, score: g.sum / g.n }));
}

/** Replay one horizon in calendar order. An observed target settles its one matching origin. */
export function replayMultiDay(days: MoodDay[], horizon: Horizon) {
  const pending = new Map<number, Pending>();
  let errors: Residual[] = [];
  let history: MoodDay[] = [];
  return days.map(({ day, score }, index) => {
    const matched = pending.get(day);
    if (matched) errors.push({
      day,
      expertErrors: matched.experts.map(value => Math.abs(score - value)),
      absError: Math.abs(score - matched.score),
    });
    for (const target of pending.keys()) if (target <= day) pending.delete(target);
    errors = errors.filter(error => day - error.day < LOSS_DAYS);
    history = history.filter(point => day - point.day < FORECAST_LOOKBACK);
    history.push({ day, score });
    const recent = history.filter(point => day - point.day < RECENT_DAYS);
    const base = { horizon, method: 'multiscale_feedback_v1', targetDate: dateLabel(day + horizon), validatedForProject: false } as const;
    const abstain = (reason: MultiDayForecast['reason']): MultiDayForecast => ({ ...base, status: 'abstain', reason });
    if (recent.length < 3 || day - days[index - 1].day > 3 || days[index - 1].day - days[index - 2].day > 3) {
      return { day, forecast: abstain('insufficient_history') };
    }

    const ema = recent.slice(1).reduce((prior, point) => .6 * prior + .4 * point.score, recent[0].score);
    const experts = [ema, ...[7, 28, FORECAST_LOOKBACK].map(span =>
      median(history.filter(point => day - point.day < span).map(point => point.score)))];
    const losses = experts.map((_, i) => errors.reduce((sum, error) => sum + error.expertErrors[i], 0)
      / (errors.length + PSEUDO_DAYS));
    const best = Math.min(...losses);
    const weights = PRIOR.map((prior, i) => prior * Math.exp((best - losses[i]) / TEMPERATURE));
    const point = experts.reduce((sum, value, i) => sum + value * weights[i], 0) / weights.reduce((a, b) => a + b);
    const fixed = experts.reduce((sum, value, i) => sum + value * PRIOR[i], 0);
    pending.set(day + horizon, { score: point, experts });

    if (errors.length < MIN_ERRORS) {
      return { day, ema, fixed, point, forecast: abstain('insufficient_mature_errors') };
    }
    const residuals = errors.map(error => error.absError).sort((a, b) => a - b);
    const radius = residuals[Math.ceil(.9 * (residuals.length + 1)) - 1];
    const low = Math.max(1, Math.floor((point - radius) * 10) / 10);
    const high = Math.min(10, Math.ceil((point + radius) * 10) / 10);
    const forecast: MultiDayForecast = high - low >= MAX_INTERVAL_WIDTH
      ? abstain('interval_too_wide')
      : { ...base, status: 'experimental', score: Number(point.toFixed(2)), errorBand: { low, high, pairs: residuals.length } };
    return { day, ema, fixed, point, forecast };
  });
}

/** Provide a separately qualified pilot result for each calendar horizon. */
export function forecastMultiDay(rows: MoodRevision[], now: Date): MultiDayForecast[] {
  const days = aggregateMoodDays(rows, now);
  const today = forecastDay(now);
  return MULTI_DAY_HORIZONS.map(horizon => {
    if (days.at(-1)?.day !== today) {
      return { horizon, method: 'multiscale_feedback_v1', targetDate: dateLabel(today + horizon),
        status: 'abstain', reason: 'latest_day_missing', validatedForProject: false };
    }
    return replayMultiDay(days, horizon).at(-1)!.forecast;
  });
}
