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
