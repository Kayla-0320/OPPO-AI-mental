export type ActivityOutcome =
  | 'unavailable'
  | 'completed_unhelpful'
  | 'completed_helpful'
  | 'completed_unrated'
  | 'skipped';

export type RepeatPreference = 'unset' | 'yes' | 'no';

export type ActivityAttempt = {
  activityId: string;
  place: 'home' | 'school';
  outcome: ActivityOutcome;
  repeat: RepeatPreference;
};

type ActivityScore = {
  activity: { activity_id: string; title: string; minimum_minutes: number };
  feasibility: number;
  helpfulness_after_completion: number;
  feasibility_count: number;
  helpfulness_count: number;
  willingness_to_repeat: number | null;
  willingness_count: number;
};

export function rankActivityHistory(
  seed: readonly ActivityScore[],
  place: ActivityAttempt['place'],
  history: readonly ActivityAttempt[],
) {
  const ranked = seed.map(item => {
    // Recover exact event counts from the exported add-one estimates.
    let feasibilityCount = item.feasibility_count;
    let helpfulnessCount = item.helpfulness_count;
    let willingnessCount = item.willingness_count;
    let completed = Math.round(item.feasibility * (feasibilityCount + 2) - 1);
    let helpful = Math.round(item.helpfulness_after_completion * (helpfulnessCount + 2) - 1);
    let wantsRepeat = Math.round((item.willingness_to_repeat ?? 0.5) * (willingnessCount + 2) - 1);

    for (const attempt of history) {
      if (attempt.place !== place || attempt.activityId !== item.activity.activity_id || attempt.outcome === 'skipped') continue;
      feasibilityCount += 1;
      if (attempt.outcome === 'unavailable') continue;
      completed += 1;
      if (attempt.outcome !== 'completed_unrated') helpfulnessCount += 1;
      if (attempt.outcome === 'completed_helpful') helpful += 1;
      if (attempt.repeat !== 'unset') willingnessCount += 1;
      if (attempt.repeat === 'yes') wantsRepeat += 1;
    }

    const feasibility = (completed + 1) / (feasibilityCount + 2);
    const helpfulness = (helpful + 1) / (helpfulnessCount + 2);
    return {
      activity: item.activity,
      feasibility,
      helpfulness_after_completion: helpfulness,
      willingness_to_repeat: willingnessCount ? (wantsRepeat + 1) / (willingnessCount + 2) : null,
      score: feasibility * helpfulness,
    };
  });

  ranked.sort((a, b) => b.score - a.score
    || a.activity.minimum_minutes - b.activity.minimum_minutes
    || a.activity.activity_id.localeCompare(b.activity.activity_id, 'en'));

  // For equal willingness, keep the ordinary ranking order.
  let interest = ranked.find(item => (item.willingness_to_repeat ?? 0.5) >= 0.5);
  for (const item of ranked) {
    if (interest && (item.willingness_to_repeat ?? 0.5) > (interest.willingness_to_repeat ?? 0.5)) {
      interest = item;
    }
  }
  return { ranked, interest };
}
