/**
 * The provider list view shows the shim type in its own column and offers a
 * shim filter plus sorting on that column.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const ADMIN = join(
  HERE,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin',
);
const read = (rel) => readFileSync(join(ADMIN, rel), 'utf8');
const HTML = read('admin.html');
const JS = read('js/tabs/providers.js');
const CSS = read('css/components.css');
const STATE = read('js/core/state.js');
const I18N = read('js/core/i18n.js');

function bodyOf(text, signature) {
  const start = text.indexOf(signature);
  assert.notEqual(start, -1, `${signature} exists`);
  const end = text.indexOf('\n}\n', start);
  assert.notEqual(end, -1, `${signature} closes at the top level`);
  return text.slice(start, end);
}

test('the provider list table carries a sortable Shim column', () => {
  assert.match(HTML, /<col class="pc-w-shim">/);
  assert.match(HTML, /id="providerSortShim"[^>]*onclick="sortProviders\('shim'\)"[^>]*data-i18n="col\.shim"/);
  assert.match(HTML, /id="providerShimFilter"[^>]*onchange="setProviderShimFilter\(this\.value\)"/);
  const row = bodyOf(JS, 'const rowHtml = ([name, cfg]) => {');
  assert.match(row, /<td class="pc-col-shim"[^>]*><code>\$\{esc\(p\.shimName\)\}<\/code><\/td>/);
  assert.match(CSS, /--pc-w-shim: 170px;/);
  assert.match(CSS, /#providerTable col\.pc-w-shim \{ width: var\(--pc-w-shim\); \}/);
  assert.ok(I18N.includes("'col.shim':'Shim'"), 'English header');
  assert.ok(I18N.includes("'col.shim':'\\u9002\\u914d\\u6a21\\u5757'"), 'Chinese header');
});

test('the provider shim filter narrows entries and group channels, and resets', () => {
  assert.match(STATE, /_providerShimFilter: ''/);
  const build = bodyOf(JS, 'function _buildProviderShimFilter(');
  assert.match(build, /providerFilter\.allShims/);
  assert.match(build, /sel\.value = S\._providerShimFilter \|\| ''/);
  const render = bodyOf(JS, 'function renderProviders()');
  assert.match(render, /providerTypeName\(cfg, name\) === S\._providerShimFilter/);
  assert.match(render, /providerTypeName\(channel, channel\.id \|\| ''\) === S\._providerShimFilter/);
  assert.match(bodyOf(JS, 'function clearProviderSearch('), /S\._providerShimFilter = ''/);
  assert.match(bodyOf(JS, 'export function applyProviderRoute('), /S\._providerShimFilter = route\.params\.shim \|\| ''/);
  assert.match(JS, /setProviderShimFilter, sortProviders/);
});

test('the Shim header sorts providers by shim and reflects direction', () => {
  const sort = bodyOf(JS, 'function sortProviders(');
  assert.match(sort, /S\._providerSortKey = 'shim'/);
  assert.match(sort, /S\._providerSortDir === 'asc' \? 'desc' : 'asc'/);
  const render = bodyOf(JS, 'function renderProviders()');
  assert.match(render, /S\._providerSortKey === 'shim'/);
  assert.match(render, /providerTypeName\(a\[1\], a\[0\]\)/);
  const sync = bodyOf(JS, 'function _syncProviderSortHeader()');
  assert.match(sync, /el\.setAttribute\('aria-sort'/);
});
