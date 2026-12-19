/**
 * The Routing detail column names its selected model outside the side pane.
 *
 * The model list is a narrow aside; once an operator scrolls the route or
 * switches to Decisions/Sessions, the banner above the panes still has to
 * say which model the edits apply to.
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
const admin = readFileSync(join(ADMIN_DIR, 'admin.html'), 'utf8');
const routing = readFileSync(
  join(ADMIN_DIR, 'js/tabs/routing.js'),
  'utf8',
);
const css = readFileSync(join(ADMIN_DIR, 'css/components.css'), 'utf8');

function bodyOf(text, signature) {
  const start = text.indexOf(signature);
  assert.notEqual(start, -1, `${signature} still exists`);
  const end = text.indexOf('\n}\n', start);
  assert.notEqual(end, -1, `${signature} closes at the top level`);
  return text.slice(start, end);
}

test('the detail column carries the model banner before its panes', () => {
  const col = admin.indexOf('id="routingBoardCol"');
  const current = admin.indexOf('id="routingCurrent"');
  const panes = admin.indexOf('id="routingPanes"');
  assert.notEqual(col, -1);
  assert.notEqual(current, -1);
  assert.notEqual(panes, -1);
  assert.ok(col < current && current < panes);
  assert.match(admin, /id="routingCurrentModel"/);
  assert.match(admin, /id="routingCurrentMeta"/);
  assert.match(admin, /data-i18n="routing\.currentModel"/);
});

test('the banner shows the selected model and its lane count', () => {
  const body = bodyOf(routing, 'function _renderCurrentModel(');
  assert.match(body, /getElementById\('routingCurrent'\)/);
  assert.match(body, /getElementById\('routingCurrentModel'\)/);
  assert.match(body, /nameEl\.textContent = _model/);
  assert.match(body, /routing\.modelLanes?/);
  assert.match(body, /routing\.currentNoModel/);
  assert.match(
    bodyOf(routing, 'function _setModel('),
    /_renderCurrentModel\(\)/,
  );
  assert.match(
    bodyOf(routing, 'export function renderRouting('),
    /_renderCurrentModel\(\)/,
  );
});

test('the banner stays under the topbar while the route scrolls', () => {
  const rule = /\.routing-current\s*\{([^}]*)\}/.exec(css);
  assert.ok(rule, 'the banner rule exists');
  assert.match(rule[1], /position:\s*sticky/);
  assert.match(rule[1], /top:\s*var\(--topbar-h\)/);
  assert.match(rule[1], /background:\s*var\(--bg\)/);
  assert.doesNotMatch(rule[1], /border-left|border-radius/);
});

test('the current model is medium weight, not bold', () => {
  const name = /\.routing-current-name\s*\{([^}]*)\}/.exec(css);
  assert.ok(name, 'the model name rule exists');
  assert.match(name[1], /font-weight:\s*500/);
});
