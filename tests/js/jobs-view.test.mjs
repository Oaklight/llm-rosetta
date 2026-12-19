/**
 * The job board's arithmetic: ids, badges, progress, results and actions.
 *
 * These are the pieces a rendering bug hides in — a bar that never fills, a
 * failed job that offers "cancel", a deleted count that divides by zero —
 * so they live in a DOM-free module and are pinned here.
 *
 * Run with `make test-js` (or `node --test tests/js/`).
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  jobActions,
  jobActiveCount,
  jobCategory,
  jobDurationText,
  jobKindLabel,
  jobMatchesCategory,
  jobMatchesFilter,
  jobProgressPct,
  jobProgressText,
  jobResultText,
  jobShortId,
  jobStatusTag,
  jobTimeText,
  jobsHaveActive,
} from '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/core/jobs-view.js';

const job = overrides => ({
  id: '0123456789abcdef',
  kind: 'data.clear',
  status: 'queued',
  progress_done: 0,
  progress_total: null,
  progress_unit: null,
  result: null,
  error: null,
  started_at: null,
  finished_at: null,
  ...overrides,
});

test('the short id is eight characters', () => {
  assert.equal(jobShortId('0123456789abcdef'), '01234567');
  assert.equal(jobShortId(null), '');
});

test('each state has its badge, and an unknown state falls back', () => {
  assert.equal(jobStatusTag('succeeded'), 'tag is-pill tag-ok');
  assert.equal(jobStatusTag('failed'), 'tag is-pill tag-error');
  assert.equal(jobStatusTag('running'), 'tag is-pill tag-stream');
  assert.equal(jobStatusTag('queued'), 'tag is-pill tag-warning');
  assert.equal(jobStatusTag('nonsense'), 'tag is-pill tag-warning');
});

test('a known kind is translated, an unknown one shows its raw name', () => {
  const translate = key => `T:${key}`;
  assert.equal(jobKindLabel('data.trim', translate), 'T:jobs.kind.trim');
  assert.equal(jobKindLabel('data.backfill', translate), 'T:jobs.kind.backfill');
  assert.equal(jobKindLabel('batch.submit', translate), 'batch.submit');
  assert.equal(jobKindLabel('data.trim', null), 'data.trim');
});

test('progress is a percentage of the total, never out of range', () => {
  assert.equal(jobProgressPct(job({ progress_done: 50, progress_total: 200 })), 25);
  assert.equal(jobProgressPct(job({ progress_done: 300, progress_total: 200 })), 100);
  assert.equal(jobProgressPct(job({ progress_done: 5 })), 0);
  assert.equal(jobProgressPct(job({ status: 'succeeded' })), 100);
  assert.equal(jobProgressPct(null), 0);
});

test('a total is printed as done / total unit; a bare count prints alone', () => {
  assert.equal(
    jobProgressText(job({ progress_done: 5000, progress_total: 20000, progress_unit: 'rows' })),
    '5,000 / 20,000 rows',
  );
  assert.equal(jobProgressText(job({ progress_done: 5000, progress_unit: 'rows' })), '5,000 rows');
  assert.equal(jobProgressText(job({})), '');
});

test('the result names the deletion, the repair or the rebuild, and an error wins', () => {
  assert.equal(jobResultText(job({ result: { deleted: 1200 } })), '1,200 deleted');
  assert.equal(jobResultText(job({ result: { changed: 12 } })), '12 changed');
  assert.equal(jobResultText(job({ result: { rebuilt_from: 40 } })), 'rebuilt from 40');
  assert.equal(jobResultText(job({ error: 'disk full', result: { deleted: 3 } })), 'disk full');
  assert.equal(jobResultText(job({})), '');
});

test('the unit and the result follow the dictionary when a t() is passed', () => {
  // An operator reading the board in Chinese should not get "5,001 rows" and
  // "0 deleted" under a Chinese page title.
  const dict = {
    'jobs.unit.rows': '\u884c',
    'jobs.unit.step': '\u6b65',
    'jobs.result.deleted': '\u5df2\u5220\u9664 {count} \u6761',
    'jobs.result.changed': '\u5df2\u53d8\u66f4 {count} \u5904',
    'jobs.result.rebuilt': '\u4ece {count} \u91cd\u5efa',
  };
  const zh = (key, params) => {
    let out = dict[key];
    if (out == null) return key;
    if (params) for (const [k, v] of Object.entries(params)) out = out.replace(`{${k}}`, v);
    return out;
  };

  assert.equal(
    jobProgressText(job({ progress_done: 5000, progress_total: 20000, progress_unit: 'rows' }), zh),
    '5,000 / 20,000 \u884c',
  );
  assert.equal(jobResultText(job({ result: { deleted: 1200 } }), zh), '\u5df2\u5220\u9664 1,200 \u6761');
  assert.equal(jobResultText(job({ result: { rebuilt_from: 40 } }), zh), '\u4ece 40 \u91cd\u5efa');
  assert.equal(jobResultText(job({ result: { changed: 12 } }), zh), '\u5df2\u53d8\u66f4 12 \u5904');
  assert.equal(
    jobProgressText(job({ progress_done: 1, progress_total: 1, progress_unit: 'step' }), zh),
    '1 / 1 \u6b65',
  );
});

test('an unknown unit keeps the worker spelling instead of a raw key', () => {
  const t = key => key;
  assert.equal(
    jobProgressText(job({ progress_done: 2, progress_unit: 'shard' }), t),
    '2 shard',
  );
});

test('the created column reads like the log, not like an ISO string', () => {
  // The raw value has microseconds and an offset; the column shows the same
  // shape the request log uses and keeps the raw value in the title.  The
  // separator is locale-dependent (en-US inserts a comma, zh-CN does not,
  // de-DE puts the day first), so the expectation is built with the same
  // Intl call rather than one locale's text.
  const iso = '2026-11-14T01:56:20.781379+00:00';
  const shown = jobTimeText(iso);
  assert.equal(
    shown,
    new Date(iso).toLocaleString(undefined, {
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    }),
  );
  assert.ok(!shown.includes('T') && !shown.includes('+00:00'));
  assert.equal(jobTimeText(''), '');
  assert.equal(jobTimeText('not a date'), 'not a date');
});

test('a duration needs a start, and switches units', () => {
  const started = '2026-01-01T00:00:00+00:00';
  assert.equal(jobDurationText(job({}), Date.parse(started)), '');
  assert.equal(
    jobDurationText(
      job({ started_at: started, finished_at: '2026-01-01T00:00:00.250+00:00' }),
      Date.parse(started),
    ),
    '250 ms',
  );
  assert.equal(
    jobDurationText(
      job({ started_at: started, finished_at: '2026-01-01T00:00:02.000+00:00' }),
      Date.parse(started),
    ),
    '2.0 s',
  );
});

test('the board is active while anything is queued or running', () => {
  assert.equal(jobsHaveActive([job({ status: 'queued' })]), true);
  assert.equal(jobsHaveActive([job({ status: 'running' }), job({ status: 'succeeded' })]), true);
  assert.equal(jobsHaveActive([job({ status: 'succeeded' }), job({ status: 'failed' })]), false);
  assert.equal(jobsHaveActive([]), false);
});

test('the header active count prefers the server and falls back to the page', () => {
  const page = [job({ status: 'queued' }), job({ status: 'succeeded' })];
  assert.equal(jobActiveCount(7, page), 7);
  assert.equal(jobActiveCount(0, page), 0);
  assert.equal(jobActiveCount(undefined, page), 1);
  assert.equal(jobActiveCount(null, []), 0);
});

test('the filter keeps the rows the segment names', () => {
  const rows = [
    job({ status: 'queued' }),
    job({ status: 'running' }),
    job({ status: 'failed' }),
    job({ status: 'succeeded' }),
    job({ status: 'cancelled' }),
  ];
  assert.equal(rows.filter(j => jobMatchesFilter(j, 'all')).length, 5);
  assert.equal(rows.filter(j => jobMatchesFilter(j, 'active')).length, 2);
  assert.equal(rows.filter(j => jobMatchesFilter(j, 'failed')).length, 1);
});

test('a row offers the actions its state allows', () => {
  assert.deepEqual(jobActions(job({ status: 'queued' })), ['cancel']);
  assert.deepEqual(jobActions(job({ status: 'running' })), ['cancel']);
  assert.deepEqual(jobActions(job({ status: 'failed' })), ['retry']);
  assert.deepEqual(jobActions(job({ status: 'cancelled' })), []);
  assert.deepEqual(jobActions(job({ status: 'succeeded' })), []);
});

test('request work and gateway maintenance have separate pages', () => {
  const request = job({ kind: 'batch.submit', lane: 'network' });
  const emulate = job({ kind: 'batch.emulate', lane: 'network' });
  const batchByKind = job({ kind: 'batch.poll', lane: 'sqlite' });
  const ops = job({ kind: 'data.cleanup', lane: 'sqlite' });
  // `batch.cleanup` shares the batch.* name for batch results it purges, but
  // it maintains the gateway, so it belongs with Ops.
  const batchCleanup = job({ kind: 'batch.cleanup', lane: 'sqlite' });
  // `lane` is the worker queue, not a category: a data job that happens to
  // run on the network lane is still gateway maintenance.
  const opsOnNetwork = job({ kind: 'data.cleanup', lane: 'network' });

  assert.equal(jobCategory(request), 'requests');
  assert.equal(jobCategory(emulate), 'requests');
  assert.equal(jobCategory(batchByKind), 'requests');
  assert.equal(jobCategory(ops), 'ops');
  assert.equal(jobCategory(batchCleanup), 'ops');
  assert.equal(jobCategory(opsOnNetwork), 'ops');
  assert.equal(jobCategory(null), 'ops');

  assert.equal(jobMatchesCategory(request, 'requests'), true);
  assert.equal(jobMatchesCategory(request, 'ops'), false);
  assert.equal(jobMatchesCategory(ops, 'ops'), true);
  assert.equal(jobMatchesCategory(ops, 'all'), true);
});
