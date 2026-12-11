/** 直接回放产品次日函数。只传已观察日，目标缺失不计分。 */
import {readFileSync,writeFileSync} from 'node:fs';
import {forecastSelfReports} from '../server/src/services/personal-forecast';

type Day = { day: number; score: number };
type Cohorts = Record<string,Day[][]>;
const [, , input, output] = process.argv;
const cohorts = JSON.parse(readFileSync(input, 'utf8')) as Cohorts;
const results = Object.entries(cohorts).map(([cohort, people]) => {
  let targets = 0, issued = 0, bandWindows = 0;
  const means = { mae: [] as number[], coverage: [] as number[], width: [] as number[] };
  for (const series of people) {
    let absolute = 0, covered = 0, width = 0, evaluated = 0, bands = 0;
    const rows = series.map(d => ({
      recordedAt: new Date(Date.UTC(2010,0,1) + (d.day - series[0].day) * 86400000),
      score: d.score,
    }));
    for (let i=0; i+1<rows.length; i++) {
      if (series[i+1].day !== series[i].day+1) continue;
      targets++;
      const result = forecastSelfReports(rows.slice(Math.max(0,i-13),i+1),rows[i].recordedAt);
      if (result.status !== 'experimental' || result.score === undefined) continue;
      const actual=series[i+1].score;
      evaluated++;
      absolute+=Math.abs(result.score-actual);
      if (result.errorBand) {
        const {low,high}=result.errorBand;
        bands++;
        covered+=Number(actual>=low && actual<=high);
        width+=high-low;
      }
    }
    issued+=evaluated;
    bandWindows+=bands;
    if (evaluated) means.mae.push(absolute/evaluated);
    if (bands) {means.coverage.push(covered/bands);means.width.push(width/bands);}
  }
  const mean=(values:number[])=>values.length ? values.reduce((a,b)=>a+b,0)/values.length : null;
  return [cohort,{people:people.length,targets,issued,bandWindows,bandPeople:means.coverage.length,
    mae:mean(means.mae),coverage:mean(means.coverage),width:mean(means.width)}];
});
writeFileSync(output,JSON.stringify(Object.fromEntries(results),null,2));
