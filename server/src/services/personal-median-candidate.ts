import { replayMultiDay, type MoodDay } from './multi-day-forecast';

/** 离线候选：将短期波动向个人近八周中位数收缩，各跨度独立校准。 */
export function replayMedianCandidate(days: MoodDay[], horizon: 3 | 7) {
  const origins = new Map<number, number>();
  let errors: MoodDay[] = [];
  let history: MoodDay[] = [];
  return replayMultiDay(days, horizon).map((base, i) => {
    const { day, score } = days[i];
    const matured = origins.get(day);
    if (matured !== undefined) errors.push({ day, score: Math.abs(matured - score) });
    for (const target of origins.keys()) if (target <= day) origins.delete(target);
    errors = errors.filter(row => day - row.day < 28);
    history = history.filter(row => day - row.day < 56);
    history.push(days[i]);
    if (base.point === undefined) return { day, baseline: base.forecast };
    const sorted = history.map(row => row.score).sort((a, b) => a - b);
    const center = (sorted[Math.floor((sorted.length - 1) / 2)] + sorted[Math.floor(sorted.length / 2)]) / 2;
    const weight = (horizon === 3 ? .5 : .75) * Math.min(1, sorted.length / 28);
    const point = base.point + weight * (center - base.point);
    origins.set(day + horizon, point);
    if (errors.length < 9) return { day, baseline: base.forecast, point };
    const residuals = errors.map(row => row.score).sort((a, b) => a - b);
    const radius = residuals[Math.ceil(.9 * (residuals.length + 1)) - 1];
    const low = Math.max(1, Math.floor((point - radius) * 10) / 10);
    const high = Math.min(10, Math.ceil((point + radius) * 10) / 10);
    const candidate = high - low < 8 ? { score: Number(point.toFixed(2)), low, high } : undefined;
    return { day, baseline: base.forecast, point, candidate };
  });
}
