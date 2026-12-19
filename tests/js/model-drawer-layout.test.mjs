/**
 * Drawer scrolling, sticky menu search and pointer-focus modality.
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

const css = read('css/components.css');
const base = read('css/base.css');
const init = read('js/core/init.js');

const rule = (sheet, selector) => {
  const esc = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const m = new RegExp(`(?:^|\\n)\\s*${esc}\\s*\\{([^}]*)\\}`).exec(sheet);
  assert.ok(m, `${selector} rule exists`);
  return m[1];
};

test('the model drawer head and both tab rows stay fixed over one scrolling pane', () => {
  const drawer = rule(css, '.model-drawer');
  assert.match(drawer, /display:\s*flex/);
  assert.match(drawer, /flex-direction:\s*column/);
  assert.match(drawer, /overflow:\s*hidden/);
  assert.match(rule(css, '.model-drawer > .md-pane'), /overflow-y:\s*auto/);
  const form = rule(css, '#modelDrawer .model-form:not([hidden])');
  assert.match(form, /display:\s*flex/);
  assert.match(form, /flex-direction:\s*column/);
  const tabs = rule(css, '#modelDrawer .model-form > .model-tab-bar,\n#modelDrawer .model-form > .panel-foot');
  assert.match(tabs, /flex:\s*0 0 auto/);
  const content = rule(css, '#modelDrawer .model-form > .model-tab-content');
  assert.match(content, /overflow-y:\s*auto/);
  assert.match(content, /overflow-x:\s*hidden/);
  assert.match(content, /flex:\s*1 1 auto/);
  const pane = rule(css, '.model-drawer > .md-pane');
  assert.match(pane, /overflow-x:\s*hidden/);
  const hideForm = rule(css, '#modelDrawer .model-form:not([hidden])');
  assert.match(hideForm, /overflow:\s*hidden/);
});

test('a dropdown search input sticks to the top of a scrolling menu', () => {
  const input = rule(css, '.menu-filter-input');
  assert.match(input, /position:\s*sticky/);
  assert.match(input, /top:\s*0/);
  assert.match(input, /background:\s*var\(--surface\)/);
  assert.match(rule(css, '.provider-picker-menu .menu-filter-input'), /margin-bottom:\s*0/);
});

test('pointer focus suppresses the ring until a key press restores keyboard mode', () => {
  assert.match(rule(base, 'html.pointer-focus :focus-visible'), /outline:\s*none/);
  assert.match(init, /addEventListener\('pointerdown'[\s\S]{0,160}classList\.add\('pointer-focus'\)/);
  assert.match(init, /addEventListener\('keydown'[\s\S]{0,160}classList\.remove\('pointer-focus'\)/);
});

test('a lane name button only covers its label, not the whole identity cell', () => {
  assert.match(rule(css, '.provider-menu-row .pm-name'), /flex:\s*0 1 auto/);
});

test('the provider list Models column right-aligns its count like every numeric column', () => {
  const num = rule(css, '#providerTable .pc-col-num');
  assert.match(num, /text-align:\s*right/);
  const html = read('admin.html');
  assert.match(html, /<th class="pc-col-num" data-i18n="col.models">/);
  assert.match(html, /data-i18n="label.quota"/);
});

test('the provider and models type filters and drawer type switch use the descriptor badge class', () => {
  const models = read('js/tabs/models.js');
  const providers = read('js/tabs/providers.js');
  assert.doesNotMatch(models, /cap-badge-\$\{typeNames/);
  assert.match(models, /classList\.add\('model-type-option', _typeBadgeClass\(typeNames\[i\]\)\)/);
  assert.match(models, /model-type-option ' \+ _typeBadgeClass\(domain\)/);
  assert.match(providers, /classList\.add\('model-type-option', desc\.badge_class/);
});

test('expansion cards and the update popup close on an outside click', () => {
  const disclosure = read('js/core/disclosure.js');
  const updates = read('js/core/updates.js');
  assert.match(disclosure, /addEventListener\('click'/);
  assert.match(disclosure, /el\.contains\(target\)/);
  assert.match(updates, /document\.addEventListener\('click'/);
  assert.match(updates, /target\.closest\('#updatePopover'\)/);
});

test('the fetch drawer uses its full height and keeps unselected rows compact', () => {
  assert.match(rule(css, '#fetchModelsModal > .modal'), /flex-direction:\s*column/);
  assert.match(rule(css, '#fetchModelsModal > .modal'), /overflow:\s*hidden/);
  assert.match(rule(css, '#fetchModelsModal #fetchModelsContent'), /flex:\s*1 1 auto/);
  assert.match(rule(css, '.fetch-models-list'), /max-height:\s*none/);
  assert.match(css, /\.fetch-models-list > label\s*\{/);
  assert.match(rule(css, '.fetch-row-options'), /display:\s*none/);
  assert.match(css, /\.fetch-row\.is-expanded \.fetch-row-options\s*\{ display:\s*flex; \}/);
});

test('an open side drawer drops its transform so fixed menus anchor to the viewport', () => {
  const css = read('css/components.css');
  assert.match(
    css,
    /#providerModal\.open > \.modal,\s*#fetchModelsModal\.open > \.modal \{ transform: none; \}/,
    'open drawers must not keep a transform containing block',
  );
});
