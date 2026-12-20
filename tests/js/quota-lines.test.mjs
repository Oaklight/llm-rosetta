/**
 * The router's verdict on a provider, as the card renders it.
 *
 * The precedence is the contract: a provider can have a healthy reading and
 * still be out of rotation, and a row claiming a share on a skipped provider
 * tells the operator the opposite of what the router is doing.
 *
 * Run with `make test-js` (or `node --test tests/js/`).
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

import {
  blockRow,
  routingRows,
  routingWeight,
  sharePercent,
} from '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/core/quota-lines.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const I18N_JS = join(
  HERE,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/core/i18n.js',
);

/** A translator that records what it was asked for. */
function translator() {
  const calls = [];
  const t = (key, vars) => {
    calls.push([key, vars]);
    return vars ? `${key}:${JSON.stringify(vars)}` : key;
  };
  return { t, calls };
}

test('a live block wins: no share row next to it', () => {
  const { t } = translator();
  const rows = routingRows({ blocked: true, excluded: false, headroom: 0.9 }, t);
  assert.deepEqual(rows, []);
});

test('excluded is failsafe and carries a translated reason', () => {
  const { t, calls } = translator();
  const rows = routingRows({ blocked: false, excluded: true, headroom: 0, reason: 'spent' }, t);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].tone, 'fail');
  assert.ok(calls.some(([key]) => key === 'quota.reason.spent'));
  assert.ok(calls.some(([key]) => key === 'quota.routingExcluded'));
});

test('an excluded provider without a reason still renders one row', () => {
  const { t } = translator();
  const rows = routingRows({ blocked: false, excluded: true, headroom: 0 }, t);
  assert.equal(rows.length, 1);
  assert.match(rows[0].text, /^—|—/);
});

test('a measured provider reports the weight it serves at', () => {
  const { t } = translator();
  const rows = routingRows({ blocked: false, excluded: false, headroom: 0.62 }, t);
  assert.equal(rows[0].tone, 'ok');
  // 0.25 + 0.75 * 0.62 = 0.715 -> 72
  assert.match(rows[0].text, /"share":72/);
  assert.match(rows[0].text, /"pct":62/);
});

test('an unmeasured provider keeps its weight, and says so', () => {
  const { t, calls } = translator();
  const rows = routingRows({ blocked: false, excluded: false, headroom: null }, t);
  assert.equal(rows[0].tone, 'warn');
  assert.ok(calls.some(([key]) => key === 'quota.routingUnmeasured'));
});

test('no routing block means no rows', () => {
  const { t } = translator();
  assert.deepEqual(routingRows(undefined, t), []);
  assert.deepEqual(routingRows(null, t), []);
});

test('a spent share still shows the quarter the router applies', () => {
  assert.equal(routingWeight(0), 0.25);
  assert.equal(sharePercent(routingWeight(0)), 25);
  // The credential share itself is 0, and the row already says "25% weight".
  assert.equal(sharePercent(0), 0);
});

test('the server weight wins over a local derivation', () => {
  const { t } = translator();
  // A payload whose weight disagrees with the local formula must render the
  // server's number: the rule lives in one place.
  const rows = routingRows({ blocked: false, excluded: false, headroom: 0.5, weight: 0.1 }, t);
  assert.match(rows[0].text, /"share":10/);
  const fallback = routingRows({ blocked: false, excluded: false, headroom: 0.5 }, t);
  assert.match(fallback[0].text, /"share":63/);
});

test('a gateway-owned block reason is translated, a vendor one passes through', () => {
  const { t, calls } = translator();
  const keyless = blockRow({ until: '2026-10-23T00:01:02Z', reason: 'keyless lane rate limited' }, t);
  assert.ok(calls.some(([key]) => key === 'quota.blockReason.keyless'));
  const vendor = blockRow({ until: '2026-10-23T00:01:02Z', reason: 'usage limit exceeded' }, t);
  assert.match(vendor.text, /usage limit exceeded/);
  assert.ok(keyless.text.startsWith('quota.blocked:'));
});

test('a nearly full window is not rounded up to a hundred', () => {
  assert.equal(sharePercent(0.996), 99);
  assert.equal(sharePercent(1), 100);
  assert.equal(sharePercent(routingWeight(1)), 100);
});

test('a block row carries the cooldown, or nothing', () => {
  const { t, calls } = translator();
  assert.equal(blockRow(null, t), null);
  const row = blockRow({ until: '2026-10-23T00:01:02Z', reason: 'usage limit' }, t);
  assert.equal(row.tone, 'warn');
  assert.ok(calls.some(([key]) => key === 'quota.blocked'));
  assert.match(row.text, /usage limit/);
});

test('a sunk provider keeps its share row and adds the sink row', () => {
  const { t, calls } = translator();
  const rows = routingRows({ blocked: false, excluded: false, headroom: 1, sunk: true }, t);
  assert.equal(rows.length, 2);
  assert.equal(rows[0].tone, 'ok');
  assert.equal(rows[1].tone, 'warn');
  assert.ok(calls.some(([key]) => key === 'quota.routingSunk'));
});

test('a provider that is not sunk adds no sink row', () => {
  const { t, calls } = translator();
  const rows = routingRows({ blocked: false, excluded: false, headroom: 1, sunk: false }, t);
  assert.equal(rows.length, 1);
  assert.ok(!calls.some(([key]) => key === 'quota.routingSunk'));
});

test('a repeated-refusal block asks for its translated reason', () => {
  const { t, calls } = translator();
  blockRow({ until: '2026-11-02T12:00:00Z', reason: 'repeated refusals' }, t);
  assert.ok(calls.some(([key]) => key === 'quota.blockReason.repeatedRefusals'));
});

test('a park with no expiry gets its own sentence, not "until —"', () => {
  const { t, calls } = translator();

  const row = blockRow({ until: null, reason: 'balance exhausted' }, t);

  assert.ok(calls.some(([key]) => key === 'quota.blockedPermanent'), 'its own row');
  assert.ok(
    calls.some(([key]) => key === 'quota.blockReason.balance'),
    'the machine reason is translated, not shown raw',
  );
  assert.ok(!calls.some(([key]) => key === 'quota.blocked'), 'a dated row would lie');
  assert.doesNotMatch(row.text, /—/, 'no missing-value dash');
  // The dictionary is text the node runner cannot import (i18n.js pulls in
  // state.js); the sentence itself is checked where it is written.
  const dictionary = readFileSync(I18N_JS, 'utf8');
  const sentence = dictionary.match(/'quota\.blockedPermanent':'([^']+)'/);
  assert.ok(sentence, 'the key is declared');
  assert.match(sentence[1], /clears it/, 'the row says what lifts the park');
});

test('a dated block keeps the dated sentence', () => {
  const { t, calls } = translator();

  blockRow({ until: '2026-11-19T21:00:00Z', reason: 'repeated refusals' }, t);

  assert.ok(calls.some(([key]) => key === 'quota.blocked'));
  assert.ok(!calls.some(([key]) => key === 'quota.blockedPermanent'));
});

import { quotaWindows } from '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/core/quota-lines.js';

test('quotaWindows takes the first credential that has windows', () => {
  const w = [{ name: 'balance', used_percent: 10 }];
  assert.deepEqual(quotaWindows({ supported: true, credentials: [{ reading: { status: 'error' } }, { reading: { windows: w } }] }), w);
  assert.equal(quotaWindows({ supported: false, credentials: [] }), null);
  assert.equal(quotaWindows({ supported: true, credentials: [{ reading: { windows: [] } }] }), null);
  assert.equal(quotaWindows(null), null);
});
