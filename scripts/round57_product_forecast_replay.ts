/** Replay the product model on exact observed calendar targets and retain participant-level errors. */
import { readFileSync, writeFileSync } from 'node:fs';
import { MULTI_DAY_HORIZONS, replayMultiDay, type MoodDay } from '../server/src/services/multi-day-forecast';

const [, , input, output] = process.argv;
const cohorts = JSON.parse(readFileSync(input, 'utf8')) as Record<string, MoodDay[][]>;
const results = Object.fromEntries(Object.entries(cohorts).map(([name, people]) => [
  name,
  Object.fromEntries(MULTI_DAY_HORIZONS.map(h => [
    h,
    people.map(days => {
      const byDay = new Map(days.map(({ day, score }) => [day, score]));
      let eligible = 0, all = 0, issued = 0, covered = 0;
      let pointError = 0, fixedError = 0, emaError = 0;
      let issuedError = 0, issuedEmaError = 0, width = 0;
      for (const row of replayMultiDay(days, h)) {
        const actual = byDay.get(row.day + h);
        if (actual === undefined) continue;
        eligible++;
        if (row.point !== undefined && row.ema !== undefined && row.fixed !== undefined) {
          all++;
          pointError += Math.abs(actual - row.point);
          emaError += Math.abs(actual - row.ema);
          fixedError += Math.abs(actual - row.fixed);
        }
        const { score, errorBand } = row.forecast;
        if (row.forecast.status !== 'experimental' || score === undefined || !errorBand || row.ema === undefined) continue;
        issued++;
        issuedError += Math.abs(actual - score);
        issuedEmaError += Math.abs(actual - row.ema);
        covered += Number(actual >= errorBand.low && actual <= errorBand.high);
        width += errorBand.high - errorBand.low;
      }
      return { eligible, all, issued, pointError, emaError, fixedError, issuedError, issuedEmaError, covered, width };
    }),
  ])),
]));
writeFileSync(output, JSON.stringify(results));
