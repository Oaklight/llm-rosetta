/**
 * Cross-page jumps pulse the element they land on, so the destination is
 * visible even after the tab switch resets the scroll position.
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
const read = (rel) => readFileSync(join(ADMIN_DIR, rel), 'utf8');
const utils = read('js/core/utils.js');
const models = read('js/tabs/models.js');
const providers = read('js/tabs/providers.js');
const logs = read('js/tabs/logs.js');
const css = read('css/components.css');

function bodyOf(text, signature) {
  const start = text.indexOf(signature);
  assert.notEqual(start, -1, `${signature} exists`);
  const end = text.indexOf('\n}\n', start);
  assert.notEqual(end, -1, `${signature} closes`);
  return text.slice(start, end);
}

const start = utils.indexOf('export function flashTarget');
const end = utils.indexOf('\n\nObject.assign(window', start);
const source = `${utils.slice(start, end)}; return flashTarget;`
  .replace('export function flashTarget', 'function flashTarget');
const flashTarget = new Function(source)();

test('flashTarget adds the pulse class and removes it after the duration', async () => {
  const classes = new Set();
  let scrolled = 0;
  const el = {
    offsetWidth: 0,
    classList: {
      add: (name) => classes.add(name),
      remove: (name) => classes.delete(name),
      contains: (name) => classes.has(name),
    },
    scrollIntoView: () => { scrolled += 1; },
  };
  flashTarget(el, { duration: 10 });
  assert.equal(classes.has('jump-flash'), true);
  assert.equal(scrolled, 1);
  await new Promise((resolve) => setTimeout(resolve, 25));
  assert.equal(classes.has('jump-flash'), false);
  flashTarget(null);
});

test('all cross-page jumps flash their landing target', () => {
  const routingJump = bodyOf(models, 'function goToModelRouting(');
  assert.match(routingJump, /flashTarget\(document\.getElementById\('routingCurrent'\)/);
  assert.match(routingJump, /\.routing-model-item\.is-selected/);
  const entryJump = bodyOf(models, 'function goToModelEntry(');
  assert.match(entryJump, /flashTarget\(document\.getElementById\('modelDrawer'\)/);
  const modelsFromProvider = bodyOf(models, 'function goToModelsForProvider(');
  assert.match(modelsFromProvider, /flashTarget\(document\.querySelector\('#modelTable'\)\?\.closest\('\.table-scroll'\)\)/);
  const providerFromModel = bodyOf(providers, 'function goToProviderFromModel(');
  assert.match(providerFromModel, /flashTarget\(target\)/);
  const providersModels = bodyOf(providers, 'function goToModelsForProvider(');
  assert.match(providersModels, /flashTarget\(document\.querySelector\('#modelTable'\)\?\.closest\('\.table-scroll'\)\)/);
  const logJump = bodyOf(logs, 'function renderLogs(');
  assert.match(logJump, /flashTarget\(hlRow\)/);
  const dumpJump = bodyOf(logs, 'function jumpToErrorDump(');
  assert.match(dumpJump, /flashTarget\(btn\.closest\('tr'\)\)/);
});

test('a missing error dump explains that it may have been cleared', () => {
  const dumpJump = bodyOf(logs, 'function jumpToErrorDump(');
  assert.match(dumpJump, /let loadFailed = false;/);
  assert.match(dumpJump, /if \(!match\) \{\s*showToast\(t\(loadFailed \? 'toast\.errorDumpLoadFailed' : 'toast\.errorDumpNotFound'\), 'info'\);/);
  const i18n = readFileSync(
    join(HERE, '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/core/i18n.js'),
    'utf8',
  );
  for (const key of ['toast.errorDumpNotFound', 'toast.errorDumpLoadFailed']) {
    assert.equal((i18n.match(new RegExp(`'${key}':`, 'g')) || []).length, 2, `${key} in both languages`);
  }
});

test('the jump pulse is animated and respects reduced motion', () => {
  assert.match(css, /@keyframes jump-flash\s*\{[\s\S]*outline-color:/);
  const rule = /\.jump-flash\s*\{([^}]*)\}/.exec(css);
  assert.ok(rule);
  assert.match(rule[1], /animation:\s*jump-flash\s+1\.6s/);
  assert.match(css, /@media \(prefers-reduced-motion: reduce\)\s*\{[\s\S]*\.jump-flash\s*\{[^}]*animation:\s*none/);
  assert.match(css, /\.ext-card\.is-flash[^{]*\{[^}]*animation:\s*jump-flash/);
  assert.match(css, /\.shim-vendor-card\.is-flash[^{]*\{[^}]*animation:\s*jump-flash/);
});
