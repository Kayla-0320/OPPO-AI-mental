import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { rankActivityHistory } from '../client/src/services/supportActivityHistory.ts';

const fixture = JSON.parse(readFileSync(new URL('../client/src/fixtures/after-school-replay.json', import.meta.url)));
const seed = fixture.activity_rankings.any['home:12:1'];
const attempt = (outcome, repeat = 'unset', place = 'home') => ({ activityId: 'walk', place, outcome, repeat });
const walk = result => result.ranked.find(item => item.activity.activity_id === 'walk');

test('two completed attempts change the interest suggestion while preserving reported helpfulness', () => {
  const first = rankActivityHistory(seed, 'home', [attempt('completed_helpful', 'yes')]);
  const later = rankActivityHistory(seed, 'home', [
    attempt('completed_helpful', 'yes'), attempt('completed_helpful', 'no'), attempt('completed_helpful', 'no'),
  ]);
  assert.equal(first.interest.activity.activity_id, 'walk');
  assert.equal(later.interest.activity.activity_id, 'music');
  assert.equal(later.ranked[0].activity.activity_id, 'walk');
  assert.equal(walk(later).willingness_to_repeat, 2 / 5);
  assert.equal(walk(later).helpfulness_after_completion, 8 / 9);
});

test('skipped and other-place feedback does not change the current context', () => {
  const initial = rankActivityHistory(seed, 'home', []);
  const history = [attempt('skipped', 'no'), attempt('completed_unhelpful', 'no', 'school')];
  assert.deepEqual(rankActivityHistory(seed, 'home', history), initial);
});

test('unavailable attempts change feasibility only', () => {
  const initial = walk(rankActivityHistory(seed, 'home', []));
  const updated = walk(rankActivityHistory(seed, 'home', [attempt('unavailable', 'no')]));
  assert.ok(updated.feasibility < initial.feasibility);
  assert.equal(updated.helpfulness_after_completion, initial.helpfulness_after_completion);
  assert.equal(updated.willingness_to_repeat, initial.willingness_to_repeat);
});
