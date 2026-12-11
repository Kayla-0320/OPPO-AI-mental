import { replayMultiDay, type MoodDay } from './multi-day-forecast';

/** 当一项自评在个人八周记录中占稳定多数时，比较以众数为点预测的绝对误差。 */
export function replayMajorityCandidate(days: MoodDay[], horizon: 3 | 7) {
  const counts = new Map<number, number>();
  let start = 0;
  return replayMultiDay(days, horizon).map(({ day, forecast }, index) => {
    while (days[start].day <= day - 56) {
      const value = days[start++].score;
      const count = counts.get(value)! - 1;
      if (count) counts.set(value, count);
      else counts.delete(value);
    }
    counts.set(days[index].score, (counts.get(days[index].score) ?? 0) + 1);
    if (!forecast.errorBand || forecast.score === undefined) return { day, baseline: forecast };
    const n = index - start + 1;
    let score = forecast.score;
    const { low, high } = forecast.errorBand;
    // 多数比例的 Wilson 下界超过 0.5 等价于 count > n/2 + z*sqrt(n)/2。
    // 这是保守的切换规则；连续日期相关，不能解释为独立抽样置信度。
    if (n >= 14) {
      for (const [value, count] of counts) {
        if (count > n / 2 + .98 * Math.sqrt(n)) {
          score = Math.max(low, Math.min(high, Number(value.toFixed(2))));
          break;
        }
      }
    }
    return { day, baseline: forecast, candidate: { score, low, high } };
  });
}
