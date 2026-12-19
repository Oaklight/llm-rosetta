import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const ADMIN = join(
  here,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin',
);
const html = readFileSync(join(ADMIN, 'admin.html'), 'utf8');
const css = readFileSync(join(ADMIN, 'css/components.css'), 'utf8');
const read = (rel) => readFileSync(join(ADMIN, 'js', rel), 'utf8');

test('every list pane filter block uses the shared filter-toolbar class', () => {
  for (const id of [
    'providerToolbar', 'modelFilterToolbar', 'keyFilterToolbar',
    'routingFilterToolbar', 'shimPageToolbar', 'dumpToolbar',
  ]) {
    assert.match(
      html,
      new RegExp(`class="[^"]*filter-toolbar[^"]*" id="${id}"`),
      `${id} uses the shared filter panel`,
    );
  }
  // The observability views carry it too (identified by their inner controls).
  const filterBlocks = html.match(/class="[^"]*filter-toolbar[^"]*"/g) || [];
  assert.ok(filterBlocks.length >= 8, `expected shared filter panels, found ${filterBlocks.length}`);
  assert.match(css, /\.toolbar\.filter-toolbar\s*\{/);
  assert.doesNotMatch(css, /#tab-observability \.toolbar\.is-stacked/);
});

test('filter controls sit below a separate page-actions row', () => {
  for (const marker of ['modelFilterToolbar', 'keyFilterToolbar']) {
    const at = html.indexOf(`id="${marker}"`);
    const before = html.slice(0, html.lastIndexOf('<div', at));
    assert.ok(
      before.lastIndexOf('class="page-toolbar"') > before.lastIndexOf('<div class="toolbar is-stacked filter-toolbar"'),
      `${marker} follows its page-toolbar`,
    );
  }
  assert.match(css, /\.page-toolbar\s*\{/);
});

test('every filter pane has a reset control hidden until a filter is active', () => {
  for (const id of [
    'providerResetBtn', 'modelResetBtn', 'keyResetBtn', 'routingResetBtn',
    'shimResetBtn', 'logResetBtn', 'opsLogResetBtn', 'dumpResetBtn',
  ]) {
    assert.match(html, new RegExp(`id="${id}"[^>]*btn-reset|btn-reset[^>]*id="${id}"`), id);
  }
  assert.match(css, /\.btn-reset\s*\{[^}]*display:\s*none/);
  assert.match(css, /\.btn-reset\.visible\s*\{[^}]*display:\s*inline-flex/);
});

test('reset handlers reset the whole pane filter, not just search', () => {
  const providers = read('tabs/providers.js');
  assert.match(providers, /function _syncProviderFilterReset\(/);
  assert.match(providers, /onProviderSearch|_syncProviderFilterReset\(query\)/);
  const keys = read('tabs/keys.js');
  assert.match(keys, /function resetKeyFilters\(\)/);
  assert.match(keys, /S\.keyUsageWindow = usageWindows\(\)\[0\]/);
  assert.match(keys, /resetKeyFilters/);
  const routing = read('tabs/routing.js');
  assert.match(routing, /function resetRoutingFilters\(\)/);
  assert.match(routing, /_setWindow\('5h'\)/);
  const shims = read('tabs/shims-page.js');
  assert.match(shims, /export function resetShimFilters\(\)/);
  assert.match(shims, /builtin\.checked = true/);
  for (const [file, name] of [
    ['tabs/providers.js', 'clearProviderSearch'],
    ['tabs/keys.js', 'resetKeyFilters'],
    ['tabs/routing.js', 'resetRoutingFilters'],
    ['tabs/shims-page.js', 'resetShimFilters'],
  ]) {
    assert.match(read(file), new RegExp(`\\b${name}\\b[\\s\\S]*\\b${name}\\b`), file);
  }
});

test('log and ops reset visibility follows the active filters', () => {
  const logs = read('tabs/logs.js');
  assert.match(logs, /function _syncLogFilterReset\(\)/);
  assert.match(logs, /getElementById\('logResetBtn'\)/);
  const ops = read('tabs/ops-log.js');
  assert.match(ops, /function _syncOpsLogFilterReset\(\)/);
  assert.match(ops, /getElementById\('opsLogResetBtn'\)/);
  const dashboard = read('tabs/dashboard.js');
  assert.match(dashboard, /resetBtn\.classList\.toggle\('visible', !!hasFilters\)/);
});
