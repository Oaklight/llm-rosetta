/**
 * The Models page uses the shared client-side pager: one page of rows, the
 * outer page scroll, cross-page selection, and jump-to-page for a named model.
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
const admin = read('admin.html');
const css = read('css/components.css');
const models = read('js/tabs/models.js');
const state = read('js/core/state.js');

function bodyOf(text, signature) {
  const start = text.indexOf(signature);
  assert.notEqual(start, -1, `${signature} exists`);
  const end = text.indexOf('\n}\n', start);
  assert.notEqual(end, -1, `${signature} closes`);
  return text.slice(start, end);
}

test('the Models table has a pager and leaves scrolling to the page', () => {
  const table = admin.indexOf('id="modelTable"');
  const pager = admin.indexOf('id="modelsPager"');
  assert.ok(table !== -1 && pager > table);
  for (const id of [
    'modelsPrevPage', 'modelsNextPage', 'modelsPageInfo',
    'modelsPageJump', 'modelsPageGo', 'modelsPageSize',
  ]) {
    assert.match(admin, new RegExp(`id="${id}"`), `missing #${id}`);
  }
  assert.match(admin, /id="modelsPageSize"[^>]*>[\s\S]*?<option value="30" selected>30<\/option>/);
  assert.match(
    css,
    /#tab-models \.table-scroll:has\(\+ \.pagination\)[\s\S]*?max-height:\s*none;[\s\S]*?overflow-y:\s*visible/,
  );
});

test('the models view slices the filtered entries and syncs the pager', () => {
  assert.match(state, /export const MODEL_PAGE_SIZE = 30;/);
  assert.match(state, /modelOffset: 0/);
  assert.match(state, /modelPageSize: MODEL_PAGE_SIZE/);
  assert.match(state, /modelTotal: 0/);
  assert.match(state, /_selectedModels: new Set\(\)/);
  assert.match(models, /import \{ createPager \} from '\.\.\/core\/pager\.js';/);
  assert.match(models, /import \{ S, _CAP_ICONS, MODEL_PAGE_SIZE \} from '\.\.\/core\/state\.js';/);
  const render = bodyOf(models, 'function renderModels()');
  assert.match(render, /const pageEntries = entries\.slice\(S\.modelOffset, S\.modelOffset \+ limit\);/);
  assert.match(render, /tbody\.innerHTML = pageEntries\.map/);
  assert.match(render, /S\.modelTotal = entries\.length;/);
  assert.match(render, /if \(S\._modelViewKey !== viewKey\)/);
  assert.match(render, /_syncModelsPager\(\);/);
  const pager = bodyOf(models, 'function _ensureModelsPager()');
  assert.match(pager, /prev: 'modelsPrevPage'/);
  assert.match(pager, /next: 'modelsNextPage'/);
  assert.match(pager, /jump: 'modelsPageJump'/);
  assert.match(pager, /go: 'modelsPageGo'/);
});

test('changing the view resets to page one, but a jump names its page', () => {
  const render = bodyOf(models, 'function renderModels()');
  assert.match(render, /S\.modelOffset = 0;/);
  assert.match(render, /if \(S\._modelFocus\)/);
  assert.match(render, /S\.modelOffset = Math\.floor\(index \/ limit\) \* limit;/);
  const entryJump = bodyOf(models, 'function goToModelEntry(');
  assert.match(entryJump, /S\._modelFocus = name;/);
  assert.match(entryJump, /renderModels\(\);/);
  const route = bodyOf(models, 'function applyModelRoute(');
  assert.match(route, /S\._modelFocus = route\.id;/);
  const size = bodyOf(models, 'function onModelsPageSizeChange()');
  assert.match(size, /S\.modelPageSize = value;/);
  assert.match(size, /S\.modelOffset = 0;/);
  assert.match(models, /onModelsPageSizeChange,/);
});

test('selection survives paging and bulk actions use the whole set', () => {
  const render = bodyOf(models, 'function renderModels()');
  assert.match(render, /S\._selectedModels\.has\(name\) \? ' checked' : ''/);
  const all = bodyOf(models, 'function selectAllModels(');
  assert.match(all, /if \(headerCb\.checked\) S\._selectedModels\.add\(cb\.dataset\.model\);/);
  assert.match(all, /S\._selectedModels\.delete\(cb\.dataset\.model\)/);
  const bulk = bodyOf(models, 'function updateModelBulk()');
  assert.match(bulk, /const n = S\._selectedModels\.size;/);
  assert.match(bulk, /#thModelSelect input\.row-check/);
  const act = bodyOf(models, 'async function bulkModels(action)');
  assert.match(act, /const names = \[\.\.\.S\._selectedModels\];/);
  assert.match(act, /S\._selectedModels\.clear\(\);/);
});
