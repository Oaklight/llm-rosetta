/**
 * Scrollbars stay out of the way until a surface moves, and the sticky table
 * header keeps its rightmost cell clear of the bar.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const ADMIN = join(
  HERE,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin',
);
const read = (rel) => readFileSync(join(ADMIN, rel), 'utf8');

const BASE = read('css/base.css');
const CSS = read('css/components.css');
const INIT = read('js/core/init.js');

test('the themed scrollbar thumb is transparent until its element scrolls', () => {
  assert.match(BASE, /\* \{ scrollbar-color:\s*transparent transparent;/);
  assert.match(BASE, /\.is-scrolling \{ scrollbar-color:\s*var\(--scrollbar-thumb\) transparent; \}/);
  assert.match(BASE, /::-webkit-scrollbar-thumb \{[\s\S]*background-color:\s*transparent/);
  assert.match(BASE, /\.is-scrolling::-webkit-scrollbar-thumb \{ background-color:\s*var\(--scrollbar-thumb\); \}/);
  assert.match(BASE, /transition:\s*background-color \.35s ease/);
});

test('scrolling marks the moving element and clears it after the idle delay', () => {
  assert.match(INIT, /function _markScrolling\(el\)/);
  assert.match(INIT, /el\.classList\.add\('is-scrolling'\)/);
  assert.match(INIT, /setTimeout\(\(\) => \{[\s\S]*el\.classList\.remove\('is-scrolling'\)/);
  assert.match(INIT, /target === document \|\| target === window \? document\.documentElement : target/);
  assert.match(INIT, /window\.addEventListener\('scroll', \(e\) => \{[\s\S]*_markScrolling\(/, 'capture phase catches inner scrollers');
});

test('the sticky models and keys headers leave the scrollbar strip alone', () => {
  assert.match(CSS, /#tab-models \.table-scroll, #tab-keys \.table-scroll \{[\s\S]*scrollbar-gutter:\s*stable/);
  assert.match(CSS, /#tab-models thead th:last-child, #tab-models tbody td:last-child,/);
  assert.match(CSS, /#tab-keys #keysTableEl thead th:last-child,/);
  assert.match(CSS, /padding-right:\s*22px/);
});

test('the Models page type filter carries the type ink for every registered type', () => {
  assert.match(CSS, /\.facet-chips > div\.model-type-option\.active/);
  for (const kind of ['llm', 'embedding', 'rerank', 'decision']) {
    assert.match(
      CSS,
      new RegExp(`\\.facet-chips > div\\.model-type-option\\.cap-badge-${kind}`),
      `${kind} type option keeps its own ink`,
    );
  }
  assert.match(CSS, /\.facet-chips > div\.model-type-option \{ color:var\(--text-dim\); \}/);
});

test('the provider breakdown labels the unknown target bucket instead of a blank name', () => {
  const dash = read('js/tabs/dashboard.js');
  assert.match(dash, /const bucket = key \|\| 'unknown'/);
  assert.match(dash, /esc\(t\('stat\.unknownProvider'\)\)/);
  assert.match(dash, /class="hint-icon">i<span class="menu hint-popup"/);
  assert.match(dash, /data-i18n="hint\.stat\.unknownProvider"/);
  const i18n = read('js/core/i18n.js');
  assert.equal((i18n.match(/'stat\.unknownProvider':/g) || []).length, 2);
  assert.equal((i18n.match(/'hint\.stat\.unknownProvider':/g) || []).length, 2);
});
