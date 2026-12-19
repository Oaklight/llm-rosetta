/**
 * One central pass turns off browser form history on free-text inputs while
 * preserving explicit autocomplete values such as password fields.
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
const utils = readFileSync(join(ADMIN_DIR, 'js/core/utils.js'), 'utf8');
const init = readFileSync(join(ADMIN_DIR, 'js/core/init.js'), 'utf8');
const html = readFileSync(join(ADMIN_DIR, 'admin.html'), 'utf8');

const start = utils.indexOf('const _AUTOCOMPLETE_INPUT_TYPES');
const end = utils.indexOf('\n\n/**\n * Pulse the element', start);
assert.ok(start >= 0 && end > start, 'disableFormHistory exists');
const source = `${utils.slice(start, end)}; return disableFormHistory;`
  .replace('export function disableFormHistory', 'function disableFormHistory');
const disableFormHistory = new Function(source)();

function input(type, autocomplete) {
  const attrs = {};
  if (type !== undefined) attrs.type = type;
  if (autocomplete !== undefined) attrs.autocomplete = autocomplete;
  return {
    attrs,
    hasAttribute: (name) => Object.prototype.hasOwnProperty.call(attrs, name),
    getAttribute: (name) => attrs[name] ?? null,
    setAttribute: (name, value) => { attrs[name] = value; },
  };
}

test('unknown-autocomplete text fields get autocomplete off', () => {
  const plain = input();
  const search = input('search');
  const number = input('number');
  const password = input('password');
  const checkbox = input('checkbox');
  const explicit = input('text', 'username');
  const root = {
    matches: () => false,
    querySelectorAll: () => [plain, search, number, password, checkbox, explicit],
  };
  disableFormHistory(root);
  assert.equal(plain.attrs.autocomplete, 'off');
  assert.equal(search.attrs.autocomplete, 'off');
  assert.equal(number.attrs.autocomplete, 'off');
  assert.equal(password.attrs.autocomplete, undefined);
  assert.equal(checkbox.attrs.autocomplete, undefined);
  assert.equal(explicit.attrs.autocomplete, 'username');
});

test('init applies the pass to the page and to dynamically inserted inputs', () => {
  assert.match(init, /paintThemeButton, disableFormHistory/);
  assert.match(init, /disableFormHistory\(\);/);
  assert.match(
    init,
    /new MutationObserver\(\(mutations\) => \{[\s\S]*?disableFormHistory\(node\);[\s\S]*?\}\)/,
  );
  assert.match(init, /\.observe\(document\.body, \{ childList: true, subtree: true \}\);/);
});

test('credential fields keep their explicit autocomplete values', () => {
  assert.match(html, /name="username"[^>]*autocomplete="username"/);
  assert.match(html, /id="loginPassword"[^>]*autocomplete="current-password"/);
  assert.match(html, /id="settingsNewPw"[^>]*autocomplete="new-password"/);
});
