/**
 * The About pane lists the two packages on their own rows.
 *
 * The gateway and the core are versioned and updated independently, so the
 * pane must show each version, what the index says about each, and a warning
 * when the pair no longer fits.  The status helpers are pure; the markup is
 * read from the module.
 */

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const ADMIN = join(HERE, '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin');

globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {}, clear() {} };
globalThis.document = {
  documentElement: { getAttribute: () => null, setAttribute() {} },
  body: { classList: { add() {}, remove() {}, contains: () => false } },
  getElementById: () => null, querySelector: () => null, querySelectorAll: () => [],
  addEventListener() {},
};
globalThis.window = globalThis;
const { packageStatus, compatBroken } = await import(`${ADMIN}/js/core/updates.js`);

const payload = (over = {}) => ({
  checked: true, channel: 'stable', updates: { core: null, gateway: null },
  compat: { ok: true }, ...over,
});

test('a package with a newer release says which one', () => {
  const p = payload({ updates: { core: null, gateway: '0.15.1' } });
  assert.deepEqual(packageStatus(p, 'gateway'), { kind: 'update', version: '0.15.1' });
  assert.equal(packageStatus(p, 'core').kind, 'latest');
});

test('a development build is never called current', () => {
  assert.equal(packageStatus(payload({ channel: 'dev', checked: false }), 'core').kind, 'dev');
});

test('an unanswered check says nothing rather than up to date', () => {
  assert.equal(packageStatus(payload({ checked: false }), 'gateway').kind, 'unknown');
  assert.equal(packageStatus(null, 'gateway').kind, 'unknown');
});

test('only a pair known to be outside the range is broken', () => {
  assert.equal(compatBroken(payload({ compat: { ok: false } })), true);
  assert.equal(compatBroken(payload({ compat: { ok: null } })), false);
  assert.equal(compatBroken(payload({ compat: { ok: true } })), false);
  assert.equal(compatBroken(null), false);
});

test('the pane has one row per package and an update dot on its nav button', () => {
  const html = readFileSync(join(ADMIN, 'admin.html'), 'utf8');
  assert.match(html, /id="settingsVersion" class="about-versions"/);
  assert.match(html, /id="aboutNavDot"/);
  const js = readFileSync(join(ADMIN, 'js/core/updates.js'), 'utf8');
  assert.match(js, /\['gateway', 'llm-rosetta-gateway'/);
  assert.match(js, /\['core', 'llm-rosetta'/);
});

test('every label the pane paints exists in both languages', () => {
  const source = readFileSync(join(ADMIN, 'js/core/i18n.js'), 'utf8');
  for (const key of ['about.status.update', 'about.status.latest', 'about.status.dev',
    'about.compatWarn', 'about.checkNow', 'about.viewUpdate']) {
    assert.ok(source.split(`'${key}'`).length - 1 >= 2, key);
  }
});

test('the update tag is a word, hovers the version, and opens the About pane', () => {
  const js = readFileSync(join(ADMIN, 'js/core/updates.js'), 'utf8');
  const html = readFileSync(join(ADMIN, 'admin.html'), 'utf8');
  assert.match(js, /textContent = t\('update\.tag'\)/);
  assert.match(js, /badge\.title = t\('update\.badge'/);
  assert.match(js, /setSettingsPane\?\.\('about'\)/);
  assert.match(html, /id="updateBadge"[^>]*onclick="event\.stopPropagation\(\);openAboutUpdate\(\)"/);
});
