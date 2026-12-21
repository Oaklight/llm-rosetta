/**
 * Fetching a model whose name already exists offers an explicit choice:
 * append this provider to that model (alias fixed), or create a separate
 * model under a new alias (alias required and must differ).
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

const FETCH = read('js/components/fetch-models.js');
const CSS = read('css/components.css');
const I18N = read('js/core/i18n.js');

function bodyOf(text, signature) {
  const start = text.indexOf(signature);
  assert.notEqual(start, -1, `${signature} exists`);
  const end = text.indexOf('\n}\n', start);
  assert.notEqual(end, -1, `${signature} closes at the top level`);
  return text.slice(start, end);
}

test('a colliding fetched model offers join and new-model modes', () => {
  const render = bodyOf(FETCH, 'function renderFetchedModels()');
  assert.match(render, /meta\.mode === 'new' \? 'new' : 'append'/);
  assert.match(render, /data-can-add="true"/);
  assert.match(render, /data-mode="\$\{esc\(choice\)\}"/);
  assert.match(render, /value="append"/);
  assert.match(render, /value="new"/);
  assert.match(render, /onchange="onFetchModeChange\(this\)"/);
  assert.match(render, /choice === 'new'/);
  assert.match(render, /fetch\.newModel/);
  assert.match(render, /fetch\.mode\.append/);
  assert.match(render, /fetch\.mode\.new/);
  assert.match(render, /const locked = exists \|\| \(canAddProvider && choice === 'append'\)/,
    'joining locks the alias; creating keeps the field editable');
});

test('choosing new model clears the alias and requires a different one', () => {
  const mode = bodyOf(FETCH, 'function onFetchModeChange(');
  assert.match(mode, /radio\.value === 'new' \? 'new' : 'append'/);
  assert.match(mode, /alias: '',/);
  assert.match(mode, /aliasEdited: mode === 'new'/);
  assert.match(mode, /renderFetchedModels\(\)/);
  const count = bodyOf(FETCH, 'function updateFetchCount()');
  assert.match(count, /fetch\.aliasRequired/);
  assert.match(count, /fetch\.aliasExists/);
  assert.match(count, /hasOwnProperty\.call\(existingModels, alias\)/);
  assert.match(count, /invalid\.size > 0/);
  assert.match(count, /btn\.disabled = !hasChanges \|\| invalid\.size > 0/);
});

test('join rows append the provider; new-model rows add under their alias', () => {
  const bulk = bodyOf(FETCH, 'async function bulkAddFetchedModels()');
  assert.match(bulk, /toAddBoxes = checkedBoxes\.filter\(cb =>/);
  assert.match(bulk, /_fetchRowMeta\(cb\.value\)\.mode === 'new'/);
  assert.match(bulk, /toAppendBoxes = checkedBoxes\.filter\(cb =>/);
  assert.match(bulk, /cb\.dataset\.canAdd === 'true' && _fetchRowMeta\(cb\.value\)\.mode !== 'new'/);
  assert.match(bulk, /entry\.alias = meta\.alias\.trim\(\)/);
});

test('every fetch inline handler is exposed for inline attributes', () => {
  const bind = FETCH.slice(FETCH.indexOf('Object.assign(window, {'));
  for (const name of [
    'onFetchTypeChange', 'onFetchGlobalCapsChange', 'onFetchPrefixChange',
    'onFetchModelToggle', 'onFetchAliasInput', 'onFetchRowCap',
    'onFetchModeChange', 'openFetchModelsModal', 'bulkAddFetchedModels',
  ]) {
    assert.match(bind, new RegExp(`\\b${name}\\b`), `${name} is bound to window`);
  }
});

test('the mode control and alias error have styles and both languages', () => {
  assert.match(CSS, /\.fetch-mode\s*\{/);
  assert.match(CSS, /\.fetch-alias-error\s*\{/);
  assert.match(CSS, /\.fetch-row\.is-invalid \.fetch-alias-input\s*\{/);
  for (const key of [
    'fetch.mode.append', 'fetch.mode.new', 'fetch.newModel',
    'fetch.newAliasPlaceholder', 'fetch.aliasRequired', 'fetch.aliasExists',
  ]) {
    const occurrences = I18N.split(`'${key}':`).length - 1;
    assert.ok(occurrences >= 2, `${key} is in both dictionaries`);
  }
});

test('duplicate upstream aliases are hinted and alias collisions prompt a merge', () => {
  const render = bodyOf(FETCH, 'function renderFetchedModels()');
  assert.match(render, /_duplicateAliasesFor\(/);
  assert.match(render, /fetch\.sameUpstreamWarning/);
  assert.match(render, /fetch-dup-warning/);
  const bulk = bodyOf(FETCH, 'async function bulkAddFetchedModels()');
  assert.match(bulk, /confirm\.fetchMergeExisting/);
  assert.match(bulk, /mergeRows/);
  assert.match(bulk, /entry\.upstream_model = _fetchUpstreamTarget\(m\)/);
  assert.match(bulk, /appendBoxes/);
  for (const key of [
    'confirm.fetchMergeExisting', 'fetch.sameUpstreamWarning',
    'model.sameUpstreamWarning', 'confirm.mergeModelPreview',
    'toast.modelMergedSummary',
  ]) {
    const occurrences = I18N.split(`'${key}':`).length - 1;
    assert.ok(occurrences >= 2, `${key} is in both dictionaries`);
  }
});


test('existing rows are read-only markers with an add-again action', () => {
  const render = bodyOf(FETCH, 'function renderFetchedModels()');
  assert.match(render, /const reAdd = entryExists && meta\.reAdd === true/);
  assert.match(render, /const exists = entryExists && !reAdd/);
  assert.match(render, /fetch\.addAgainHint/);
  assert.match(render, /startFetchReAdd\(event,/);
  assert.match(render, /data-ro="\$\{esc\(exists \? 'true' : 'false'\)\}"/);
  assert.match(render, /is-readonly/);
  const toggle = bodyOf(FETCH, 'function toggleFetchRowExpand(');
  assert.match(toggle, /dataset\.ro === 'true'/);
  const readd = bodyOf(FETCH, 'function startFetchReAdd(');
  assert.match(readd, /reAdd: true/);
  assert.match(readd, /mode: 'new'/);
  assert.match(readd, /aliasEdited: true/);
  assert.match(CSS, /\.fetch-row\.is-readonly \.fetch-row-options \{ display:none; \}/);
  for (const key of ['fetch.addAgain', 'fetch.addAgainHint', 'fetch.existsReadOnly']) {
    assert.ok(I18N.split(`'${key}':`).length - 1 >= 2, `${key} is in both dictionaries`);
  }
});

test('editing a row auto-checks it and the batch panel stays pinned/collapsible', () => {
  const auto = bodyOf(FETCH, 'function _autoCheckFetchRow(');
  assert.match(auto, /cb\.checked = true/);
  assert.match(auto, /checked: true/);
  for (const fn of ['function onFetchAliasInput(', 'function onFetchRowCap(', 'function onFetchRowTypeChange(']) {
    assert.match(bodyOf(FETCH, fn), /_autoCheckFetchRow\(/);
  }
  const mode = bodyOf(FETCH, 'function onFetchModeChange(');
  assert.match(mode, /dataset\.exists === 'true' \? !!checked : true/);
  const toggle = bodyOf(FETCH, 'function toggleFetchBatch(');
  assert.match(toggle, /is-collapsed/);
  assert.match(FETCH, /fetchModelsContent'\).style\.display = 'flex'/);
  assert.match(CSS, /\.fetch-batch \{[^}]*flex:0 0 auto/);
  assert.match(CSS, /\.fetch-batch\.is-collapsed \.fetch-batch-body \{ display:none; \}/);
  assert.match(I18N, /'fetch\.batchTitle':'批量设置'/);
  assert.match(I18N, /'fetch\.batchHint':'应用于未单独设置的选中行；行自身的别名、类型与能力优先/);
  for (const key of ['fetch.customBadge', 'fetch.batchOverrideCount', 'fetch.toggleBatch']) {
    assert.ok(I18N.split(`'${key}':`).length - 1 >= 2, `${key} is in both dictionaries`);
  }
});

test('fetch modal header keeps its column alignment classes', () => {
  const html = read('admin.html');
  assert.match(html, /id="fetchBatch"/);
  assert.match(html, /id="fetchBatchToggle"/);
  assert.match(html, /id="fetchBatchOverrides"/);
  assert.match(html, /id="fetchModelsLoading"[^>]*data-i18n="fetch\.loading"/);
});

test('batch settings start collapsed and reopen collapsed', () => {
  const html = read('admin.html');
  assert.match(html, /<div class="fetch-batch is-collapsed" id="fetchBatch">/);
  assert.match(html, /id="fetchBatchToggle"[^>]*aria-expanded="false"/);
  const open = bodyOf(FETCH, 'function openFetchModelsModal(');
  assert.match(open, /toggleFetchBatch\(false\)/);
});

test('the fetch dialog starts on an available type and filters the roster by face', () => {
  assert.match(
    FETCH,
    /import \{ providerModelTypes \} from '\.\.\/core\/provider-endpoints\.js'/,
  );
  const open = bodyOf(FETCH, 'function openFetchModelsModal(');
  assert.match(open, /_collectFetchProviders\(\)/);
  assert.match(open, /const initialType = _defaultFetchType\(presetProvider\)/);
  assert.match(open, /_buildFetchTypeRadios\(initialType\)/);
  assert.doesNotMatch(open, /llmRadio/, 'the dialog must not force llm');

  const menu = bodyOf(FETCH, 'function _renderFetchProviderMenu(');
  assert.match(menu, /_fetchProviderTypes\.get\(name\)[\s\S]{0,80}\.includes\(type\)/);
  assert.match(menu, /providerRowsHtml\(/);

  const change = bodyOf(FETCH, 'function onFetchTypeChange(');
  assert.match(change, /!supported\.includes\(type\)/);
  assert.match(change, /_renderFetchProviderMenu\(\)/);
  assert.match(change, /supported\.includes\(type\)/, 'only a provider with the face is fetched');

  const select = bodyOf(FETCH, 'function selectFetchProvider(');
  assert.match(select, /!supported\.includes\(current\)/);
  assert.match(select, /_setFetchTypeRadio\(next\)/);

  const fetchFn = bodyOf(FETCH, 'async function doFetchModels()');
  assert.match(fetchFn, /supported\.length && !supported\.includes\(modelType\)/);
});
