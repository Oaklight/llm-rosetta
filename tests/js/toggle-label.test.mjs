/**
 * Switch labels say Enabled or Disabled from the checkbox state, not a fixed
 * caption.  The shared helper tracks the state and keeps data-i18n in step so
 * a language switch repaints the same word.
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

const HTML = read('admin.html');
const UTILS = read('js/core/utils.js');
const SHIMS = read('js/tabs/shims.js');
const AUTH = read('js/core/auth.js');
const PROVIDERS = read('js/tabs/providers.js');

test('syncEnabledLabel updates text and data-i18n from the checkbox', () => {
  assert.match(UTILS, /export function syncEnabledLabel\(input\)/);
  assert.match(UTILS, /\[data-enabled-label\]/);
  assert.match(UTILS, /input\.checked \? 'label\.enabled' : 'label\.disabled'/);
  assert.match(UTILS, /label\.setAttribute\('data-i18n', key\)/);
  assert.match(UTILS, /syncEnabledLabel,/);
});

test('shim strict and error detail switches update their labels', () => {
  assert.match(HTML, /id="shimStrictInput"[^>]*syncEnabledLabel\(this\)/);
  assert.match(HTML, /id="settingsErrorDumps"[^>]*syncEnabledLabel\(this\)/);
  assert.ok((HTML.match(/data-enabled-label/g) || []).length >= 3);
  assert.match(SHIMS, /syncEnabledLabel\(strictEl\)/);
  assert.match(AUTH, /syncEnabledLabel\(ed\)/);
});

test('provider endpoint switches sync their labels on open and change', () => {
  assert.match(HTML, /id="provLlmEnabled"[^>]*syncEnabledLabel\(this\)/);
  assert.match(PROVIDERS, /syncEnabledLabel\(enabledEl\)/);
  assert.match(PROVIDERS, /syncEnabledLabel\(llmEnabledEl\)/);
  assert.match(PROVIDERS, /id="provTypeEnabled_\$\{desc\.name\}" onchange="syncEnabledLabel\(this\)"/);
});
