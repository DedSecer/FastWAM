import test from 'node:test';
import assert from 'node:assert/strict';
import {HistoryBuffer, MAX_HISTORY_ROWS, historyValue, jointValue, actionValue, completePose, channelAge, streamAge, checkpointLabel} from './live-model.js';
const row = (seq, t, stream = 'measured') => ({seq, t, stream, q: Array(30).fill(.1), valid: true});

test('history is bounded to 60 seconds, count capped, and uses actual timestamps', () => {
  const buffer = new HistoryBuffer();
  buffer.ingest({rows: Array.from({length: 20000}, (_, i) => row(i + 1, 10 + i / 1000)), cursor: 20000, epoch: 'a'}, 30);
  assert.equal(buffer.rows.length, MAX_HISTORY_ROWS);
  assert.equal(buffer.rows.at(-1).t, 29.999);
  buffer.prune(89.5); assert.ok(buffer.rows.every(r => r.t >= 29.5));
  buffer.prune(100); assert.equal(buffer.rows.length, 0);
});
test('epoch, cursor regression and explicit reset clear old sessions; duplicate seq is ignored', () => {
  const buffer = new HistoryBuffer();
  buffer.ingest({rows: [row(1, 1), row(2, 2)], cursor: 2, epoch: 1}, 3);
  buffer.ingest({rows: [row(2, 2), row(3, 3)], cursor: 3, epoch: 1}, 4);
  assert.deepEqual(buffer.rows.map(r => r.seq), [1, 2, 3]);
  assert.equal(buffer.query(), '/api/history?after=3&epoch=1');
  assert.equal(buffer.ingest({rows: [row(5, 4)], cursor: 5, epoch: 2}, 5), true);
  assert.deepEqual(buffer.rows.map(r => r.seq), [5]);
  buffer.ingest({rows: [row(1, 1)], cursor: 1, epoch: 2}, 3); assert.equal(buffer.rows.length, 1);
  buffer.ingest({rows: [], cursor: 8, epoch: 2, reset: true}, 3); assert.equal(buffer.rows.length, 0);
});
test('invalid samples and partial masks are not filled with zero', () => {
  const partial = {q: Array(30).fill(.5), valid: false, q_valid: Array(30).fill(false)};
  partial.q_valid[3] = true;
  assert.equal(jointValue(partial, 3), .5); assert.equal(jointValue(partial, 2), null);
  assert.equal(historyValue(partial, 3), .5); assert.equal(completePose(partial), false);
  assert.equal(jointValue({q: [NaN], valid: true}, 0), null);
  assert.equal(jointValue({q: [null], valid: true}, 0), null);
  assert.equal(completePose({q: Array(30).fill(0), valid: true}), true);
});
test('hand publication is independently gated and measured base is never invented', () => {
  const published = {valid: true, action: Array(48).fill(1), hands_published: false};
  assert.equal(actionValue(published, 0, 'published'), 1);
  assert.equal(actionValue(published, 36, 'published'), null);
  published.hands_published = true; assert.equal(actionValue(published, 36, 'published'), 1);
  const measured = {valid: false, left_hand: Array(6).fill(.2), left_hand_valid: Array(6).fill(true)};
  assert.equal(actionValue(measured, 0, 'measured'), null);
  assert.equal(actionValue(measured, 36, 'measured'), .2);
  assert.equal(actionValue(measured, 42, 'measured'), null);
});
test('checkpoint label formats the real filename/step object and tolerates legacy strings', () => {
  assert.equal(checkpointLabel({filename: 'walker.pt', step: 12000}), 'walker.pt · step 12000');
  assert.equal(checkpointLabel({filename: 'initial.pt', step: 0}), 'initial.pt · step 0');
  assert.equal(checkpointLabel({filename: 'walker.pt'}), 'walker.pt');
  assert.equal(checkpointLabel('smoke-checkpoint'), 'smoke-checkpoint');
  for (const value of [null, undefined, {}, [], 42]) assert.equal(checkpointLabel(value), '—');
});
test('ages use reported source age plus local receipt wait, never cross-machine clock subtraction', () => {
  assert.equal(streamAge({age_s: 1.2}, .3), 1.5);
  assert.equal(channelAge({age_s: .1, q_age_s: [3]}, 0, .5), 3.5);
  assert.equal(channelAge({left_hand_age_s: [2]}, 36, .5), 2.5);
  assert.equal(streamAge({}), Infinity);
});
