/**
 * Provider model-count hover text: a state summary only, with no model names.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const ADMIN_DIR = join(
  HERE,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin',
);
const providers = readFileSync(join(ADMIN_DIR, 'js/tabs/providers.js'), 'utf8');
const i18n = readFileSync(join(ADMIN_DIR, 'js/core/i18n.js'), 'utf8');

const start = providers.indexOf('function _providerModelStats(models) {');
const end = providers.indexOf('\nfunction _countModelsForProvider', start);
assert.ok(start >= 0 && end > start, 'missing _providerModelStats');
const modelStats = new Function(
  `${providers.slice(start, end)}; return _providerModelStats;`,
)();

test('counts distinct models by lane state and never returns names', () => {
  const stats = modelStats({
    a: 'p',
    b: {provider: 'p'},
    c: {providers: [{name: 'p', enabled: false}]},
    d: {providers: [{name: 'p', enabled: false}, {name: 'p', enabled: true}]},
    e: {providers: [{name: 'p', enabled: false}], enabled: false},
    f: {provider: 'p', enabled: false},
    g: {providers: ['p', {name: 'q', enabled: false}]},
    h: {providers: [{name: 'q', enabled: false}]},
  });
  assert.deepEqual(stats.p, {total: 7, active: 4, suspended: 1, disabled: 2});
  assert.deepEqual(stats.q, {total: 2, active: 0, suspended: 2, disabled: 0});
  for (const row of Object.values(stats)) {
    assert.deepEqual(Object.keys(row).sort(), ['active', 'disabled', 'suspended', 'total']);
  }
});

test('hover text is the summary in both languages', () => {
  assert.match(
    i18n,
    /'provider\.modelStats':'\{total\} models · \{active\} active · \{suspended\} suspended · \{disabled\} disabled'/,
  );
  assert.match(
    i18n,
    /'provider\.modelStats':'\{total\} 个模型 · \{active\} 个活跃 · \{suspended\} 个已暂停 · \{disabled\} 个已禁用'/,
  );
  assert.match(providers, /const modelStatsTitle = t\('provider\.modelStats', modelStat\);/);
  assert.equal(
    (providers.match(/title="\$\{esc\(p\.modelStatsTitle\)\}"/g) || []).length,
    2,
  );
  assert.doesNotMatch(providers, /title="\$\{esc\(p\.modelCount \+ ' ' \+ t\('col\.models'\)\)\}"/);
});
