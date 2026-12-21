/**
 * Row actions are glyph buttons drawn by one module.
 *
 * Edit, test and remove were a word on one page, a pencil character on a
 * second and a hand-copied SVG on a third.  These cases pin that the pages
 * build them through `iconButton`, and that the keys table keeps its edit
 * action in the actions column rather than beside the label.
 */

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const ADMIN = join(HERE, '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js');
const read = (rel) => readFileSync(join(ADMIN, rel), 'utf8');

globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {}, clear() {} };
globalThis.document = {
  documentElement: { getAttribute: () => null, setAttribute() {} },
  body: { classList: { add() {}, remove() {}, contains: () => false } },
  getElementById: () => null, querySelector: () => null, querySelectorAll: () => [],
};
globalThis.window = globalThis;
const { iconButton, ROW_ICONS } = await import(`${ADMIN}/core/row-icons.js`);

test('an icon button names itself in the tooltip and the accessible name', () => {
  const out = iconButton('edit', { label: 'Edit "a<b>"', onclick: 'go(1)' });
  assert.match(out, /^<button type="button" class="icon-btn" /);
  assert.match(out, /title="Edit &quot;a&lt;b&gt;&quot;"/);
  assert.match(out, /aria-label="Edit &quot;a&lt;b&gt;&quot;"/);
  assert.match(out, /onclick="go\(1\)"/);
  assert.ok(out.includes(ROW_ICONS.edit));
});

test('extra classes follow icon-btn', () => {
  assert.match(iconButton('remove', { label: 'x', onclick: 'f()', cls: 'is-danger pd-remove' }),
    /class="icon-btn is-danger pd-remove"/);
});

test('every glyph is a decorative svg', () => {
  for (const [name, svg] of Object.entries(ROW_ICONS)) {
    assert.match(svg, /^<svg [^>]*aria-hidden="true"/, name);
  }
});

test('the keys table edits a key from the actions column', () => {
  const keys = read('tabs/keys.js');
  const row = keys.slice(keys.indexOf('<td class="key-label-cell" role="cell" aria-labelledby="keySortLabel"><span'));
  const labelCell = row.slice(0, row.indexOf('</td>'));
  assert.doesNotMatch(labelCell, /editKeyLabel/, 'the label cell carries no edit button');
  const actions = row.slice(row.indexOf('key-actions-cell'));
  assert.match(actions, /iconButton\('edit'/);
});

test('provider, lane and channel rows use icon buttons, not words or characters', () => {
  const providers = read('tabs/providers.js');
  assert.match(providers, /iconButton\('edit', \{ label: `\$\{t\('btn\.edit'\)\} \$\{name\}`/);
  assert.match(providers, /iconButton\('test', \{ label: `\$\{t\('btn\.test'\)\} \$\{name\}`/);
  assert.doesNotMatch(providers, /btn\.textContent = t\('btn\.test'\)/);
  const models = read('tabs/models.js');
  assert.doesNotMatch(models, /pd-edit[^\n]*>✎</);
  assert.doesNotMatch(models, /pd-remove[^\n]*>✕</);
});
