/**
 * Each provider entry offers the fetch-from-provider flow with that provider
 * already selected, instead of making the operator switch tabs and find it
 * again in the modal's roster.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const ADMIN_JS = join(
  HERE,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js',
);
const PROVIDERS = readFileSync(join(ADMIN_JS, 'tabs/providers.js'), 'utf8');
const FETCH = readFileSync(join(ADMIN_JS, 'components/fetch-models.js'), 'utf8');
const CSS = readFileSync(join(ADMIN_JS, '../css/components.css'), 'utf8');
const HTML = readFileSync(join(ADMIN_JS, '../admin.html'), 'utf8');

test('provider entries offer a fetch button prefilled with that provider', () => {
  assert.match(
    PROVIDERS,
    /class="icon-btn btn-fetch-models"[\s\S]{0,400}?onclick="openFetchModelsModal\(\$\{jsArg\(name\)\}\)"/,
  );
  assert.match(
    PROVIDERS,
    /btn-fetch-models[\s\S]{0,400}?aria-label="\$\{esc\(t\('btn\.fetchModels'\)\)\} \$\{esc\(name\)\}"/,
  );
});

test('the fetch modal honours the preset provider and fetches immediately', () => {
  const open = FETCH.slice(
    FETCH.indexOf('function openFetchModelsModal('),
    FETCH.indexOf('function onFetchTypeChange('),
  );
  assert.match(open, /if \(presetProvider\) selectFetchProvider\(presetProvider\);/);
  const select = FETCH.slice(
    FETCH.indexOf('function selectFetchProvider('),
    FETCH.indexOf('window.selectFetchProvider'),
  );
  assert.match(select, /input\.value = name;/);
  assert.match(select, /window\.doFetchModels\(\);/);
});


test('fetch modal uses coloured type chips and icon capability chips', () => {
  assert.match(FETCH, /import \{ typeMark \} from '..\/core\/type-switch.js'/);
  assert.match(FETCH, /fetch-type-option \$\{desc\.badge_class/);
  assert.match(FETCH, /raw\(typeMark\(desc\.name\)\)/);
  assert.match(FETCH, /class="fetch-cap chip cap-chip cap-badge-/);
  assert.match(FETCH, /cap-chip-icon/);
  assert.match(HTML, /class="chip cap-chip cap-badge-text fetch-global-cap active"/);
  assert.match(HTML, /class="chip cap-chip cap-badge-vision fetch-global-cap"/);
  assert.match(CSS, /\.fetch-type-option\.cap-badge-llm/);
  assert.match(CSS, /\.fetch-type-option:has\(input:checked\)/);
  assert.match(CSS, /\.fetch-cap\.cap-badge-tools/);
});


test('fetch rows switch type per row and expand one at a time', () => {
  assert.match(FETCH, /function _fetchRowTypeHtml\(/);
  assert.match(FETCH, /function onFetchRowTypeChange\(/);
  assert.match(FETCH, /function setFetchExpanded\(/);
  assert.match(FETCH, /toggleFetchRowExpand/);
  assert.match(FETCH, /const rowType = _fetchRowType\(meta\);/);
  assert.match(FETCH, /entry\.capabilities = rowType === 'llm'/);
  assert.match(CSS, /\.fetch-row\.is-expanded \.fetch-row-options/);
  assert.match(CSS, /\.fetch-row-type \{/);
});


test('fetch modal labels the batch-wide controls', () => {
  assert.match(HTML, /class="fetch-batch-title" data-i18n="fetch\.batchTitle"/);
  assert.match(HTML, /fetch\.batchHint/);
  assert.match(HTML, /alias, type and capabilities take priority/);
  assert.match(CSS, /\.fetch-batch-head \{/);
});


test('fetching models follows the selected model type face', () => {
  const MODELS = readFileSync(join(ADMIN_JS, 'tabs/models.js'), 'utf8');
  assert.match(FETCH, /function _modelsUrl\(provider, modelType\)/);
  assert.match(FETCH, /\?model_type=\$\{encodeURIComponent\(modelType\)\}/);
  assert.match(FETCH, /api\.get\(_modelsUrl\(provider, _getFetchModelType\(\)\)\)/);
  assert.match(FETCH, /window\.doFetchModels\(\)/);
  assert.match(MODELS, /function _upstreamModelsUrl\(provider, modelType\)/);
  assert.match(MODELS, /_openModelIdMenu\([^)]*'selectUpstreamModel'[^)]*typeRadio/);
});
