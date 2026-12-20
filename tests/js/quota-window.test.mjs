/**
 * Quota window names shown before each bar are translated.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  quotaWindowKind,
  quotaWindowLabel,
} from '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/core/quota-window.js';

const here = dirname(fileURLToPath(import.meta.url));
const read = (rel) => readFileSync(join(
  here,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin',
  rel,
), 'utf8');

const tr = (key) => key;

test('known vendor window names map to canonical i18n kinds', () => {
  assert.equal(quotaWindowKind('5 hours'), 'h5');
  assert.equal(quotaWindowKind('5h'), 'h5');
  assert.equal(quotaWindowKind('7 days'), 'd7');
  assert.equal(quotaWindowKind('7d'), 'd7');
  assert.equal(quotaWindowKind('month'), 'm1');
  assert.equal(quotaWindowKind('balance'), 'balance');
  assert.equal(quotaWindowKind('allowance'), 'allowance');
  assert.equal(quotaWindowKind('Opus week'), 'opus_week');
  assert.equal(quotaWindowKind('weird vendor window'), null);
});

test('labels use translated long and short keys, unknown names pass through', () => {
  assert.equal(quotaWindowLabel('5 hours', false, tr), 'quota.window.h5');
  assert.equal(quotaWindowLabel('5 hours', true, tr), 'quota.window.h5.short');
  assert.equal(quotaWindowLabel('7 days', true, tr), 'quota.window.d7.short');
  assert.equal(quotaWindowLabel('month', false, tr), 'quota.window.m1');
  assert.equal(quotaWindowLabel('balance', true, tr), 'quota.window.balance.short');
  assert.equal(quotaWindowLabel('weird vendor window', true, tr), 'weird vendor window');
});

test('the quota bar script renders labels through the helper', () => {
  const script = read('js/pc-quota.js');
  assert.match(script, /quotaWindowLabel\(w\.name, isList, t\)/);
  assert.match(script, /t\('quota\.window\.tip'/);
  assert.match(script, /import \{ t \} from '\.\/core\/i18n\.js'/);
});

import { quotaBarClass } from '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/core/quota-window.js';

test('quotaBarClass: red when nearly spent, else by window kind', () => {
  assert.equal(quotaBarClass('5 hours', 95), 'red');
  assert.equal(quotaBarClass('5 hours', 10), 'green');
  assert.equal(quotaBarClass('balance', 10), 'green');
  assert.equal(quotaBarClass('7 days', 10), 'gold');
  assert.equal(quotaBarClass('Opus week', 10), 'gold');
  assert.equal(quotaBarClass('custom', 10), 'blue');
});
