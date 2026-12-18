/**
 * The Edit lane modal picks its provider with the shared roster picker.
 *
 * It used to render a native <select>: no logos and no search.  The model form
 * already had the provider-picker component (logo rows, grouped channels and
 * the shared menu filter); the lane editor must use the same control.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const read = (rel) => readFileSync(join(
  here,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin',
  rel,
), 'utf8');

const html = read('admin.html');
const models = read('js/tabs/models.js');
const laneModal = html.slice(
  html.indexOf('<div class="modal-overlay" id="laneEditModal">'),
  html.indexOf('<!-- Cleanup Confirmation Modal -->'),
);

function bodyOf(text, name) {
  const start = text.search(new RegExp(`function ${name}\\s*\\(`));
  assert.notEqual(start, -1, `${name} exists`);
  const open = text.indexOf('{', start);
  let depth = 0;
  for (let i = open; i < text.length; i += 1) {
    if (text[i] === '{') depth += 1;
    else if (text[i] === '}') {
      depth -= 1;
      if (depth === 0) return text.slice(open, i + 1);
    }
  }
  throw new Error(`${name} has no closing brace`);
}

test('the Edit lane provider field is the provider-picker control, not a select', () => {
  assert.doesNotMatch(laneModal, /<select id="laneEditProvider"/);
  assert.match(laneModal, /<input type="hidden" id="laneEditProvider">/);
  assert.match(laneModal, /class="btn provider-picker-btn" id="laneEditProviderBtn"/);
  assert.match(laneModal, /class="menu more-menu provider-picker-menu" id="laneEditProviderMenu"/);
  assert.match(laneModal, /onclick="toggleLaneProviderPicker\(this\)"/);
});

test('the lane editor fills the shared roster menu with logos and grouping', () => {
  const open = bodyOf(models, 'openLaneEdit');
  assert.match(open, /providerRowsHtml\([\s\S]*?groups,/);
  assert.match(open, /_syncLaneProviderBtn\(provider\)/);
  const toggle = bodyOf(models, 'toggleLaneProviderPicker');
  assert.match(toggle, /openPickerMenu\(menu, btn, openMenu, closeMenus\)/);
  const select = bodyOf(models, 'selectLaneProvider');
  assert.match(select, /document\.getElementById\('laneEditProvider'\)\.value = name/);
  assert.match(select, /_syncLaneProviderBtn\(name\)/);
});

test('the fetch-from-provider button uses the existing btn.fetchModels key', () => {
  const i18n = read('js/core/i18n.js');
  assert.match(i18n, /'btn\.fetchModels':/);
  // A missing data-i18n key renders its raw name in the panel.
  const keys = new Set(
    [...html.matchAll(/data-i18n(?:-placeholder|-title|-aria-label|-html)?="([^"]+)"/g)]
      .map((m) => m[1]),
  );
  for (const key of keys) {
    assert.ok(
      i18n.includes(`'${key}'`) || i18n.includes(`"${key}"`),
      `admin.html data-i18n key ${key} has no dictionary entry`,
    );
  }
  assert.doesNotMatch(html, /btn\.fetchFromProvider/);
});

test('the outside-click handler keeps a provider-picker menu open on its trigger', () => {
  const init = read('js/core/init.js');
  // Both the model form and the lane editor open a provider menu from a
  // `.provider-picker-btn`; the global outside-click close runs after the
  // trigger's own click and would otherwise shut it at once.
  assert.match(init, /e\.target\.closest\('\.provider-picker-btn'\)/);
});
