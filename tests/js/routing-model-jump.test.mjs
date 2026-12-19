/**
 * Routing's selected model name opens that model's entry on the Models page.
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
const routing = read('js/tabs/routing.js');
const models = read('js/tabs/models.js');
const css = read('css/components.css');
const i18n = read('js/core/i18n.js');

function bodyOf(text, signature) {
  const start = text.indexOf(signature);
  assert.notEqual(start, -1, `${signature} exists`);
  const end = text.indexOf('\n}\n', start);
  assert.notEqual(end, -1, `${signature} closes`);
  return text.slice(start, end);
}

test('the routing model banner is a button, not static text', () => {
  assert.match(
    admin,
    /<button type="button" class="routing-current-name" id="routingCurrentModel"><\/button>/,
  );
  const rule = /\.routing-current-name\s*\{([^}]*)\}/.exec(css);
  assert.ok(rule);
  assert.match(rule[1], /background:\s*none/);
  assert.match(rule[1], /border:\s*0/);
  assert.match(rule[1], /cursor:\s*pointer/);
  assert.match(css, /\.routing-current-name:hover\s*\{[^}]*text-decoration:\s*underline/);
  assert.match(css, /\.routing-current-name:focus-visible\s*\{[^}]*outline/);
});

test('clicking the routing model opens its Models entry', () => {
  const banner = bodyOf(routing, 'function _renderCurrentModel(');
  assert.match(banner, /nameEl\.disabled = true/);
  assert.match(banner, /nameEl\.disabled = false/);
  assert.match(banner, /nameEl\.onclick = \(\) => window\.goToModelEntry\?\.\(_model\);/);
  assert.match(banner, /t\('routing\.openModel'\)/);
  const jump = bodyOf(models, 'function goToModelEntry(name)');
  assert.match(jump, /window\.goToTab\?\.\('models'\)/);
  assert.match(jump, /resetModelFilters\(\)/);
  assert.match(jump, /openModelDrawer\(name\)/);
  assert.match(models, /goToModelRouting, goToModelEntry,/);
  assert.match(i18n, /'routing\.openModel':'Open in Models'/);
  assert.match(i18n, /'routing\.openModel':'在模型页打开'/);
});
