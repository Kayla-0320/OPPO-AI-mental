import { aggregateMoodDays, forecastMultiDay, MULTI_DAY_HORIZONS, type MoodRevision, type MultiDayForecast } from './multi-day-forecast';
import { forecastDay } from './personal-forecast';
import { replayMajorityCandidate } from './personal-majority-forecast';

export interface ComparedMultiDayForecast extends MultiDayForecast {
  comparison: {
    method: 'personal_majority_v1';
    status: 'experimental' | 'abstain';
    score?: number;
  };
}

/** 两种算法使用同一批自评、目标日期和经验范围。 */
export function compareMultiDayForecasts(rows: MoodRevision[], now: Date): ComparedMultiDayForecast[] {
  const days = aggregateMoodDays(rows, now);
  if (days.at(-1)?.day !== forecastDay(now)) {
    return forecastMultiDay([], now).map(baseline => ({
      ...baseline, comparison: { method: 'personal_majority_v1', status: 'abstain' },
    }));
  }
  return MULTI_DAY_HORIZONS.map(horizon => {
    const { baseline, candidate } = replayMajorityCandidate(days, horizon).at(-1)!;
    return {
      ...baseline,
      comparison: candidate
        ? { method: 'personal_majority_v1', status: 'experimental', score: candidate.score }
        : { method: 'personal_majority_v1', status: 'abstain' },
    };
  });
}
