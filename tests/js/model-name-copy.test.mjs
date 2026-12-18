/**
 * Clicking a model name in the model list copies it instead of opening the
 * drawer.
 *
 * The row itself still opens the drawer on click; the name is the copy
 * control, so both its pointer and keyboard paths must call copyText and stop
 * the click from reaching the row handler.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const MODELS = readFileSync(
  join(
    HERE,
    '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/tabs/models.js',
  ),
  'utf8',
);

function renderModelsBody(text) {
  const start = text.indexOf('function renderModels(');
  assert.notEqual(start, -1, 'renderModels still exists');
  const end = text.indexOf('\n}\n', start);
  assert.notEqual(end, -1, 'renderModels closes at the top level');
  return text.slice(start, end);
}

test('the model name copies the model instead of opening the drawer', () => {
  const body = renderModelsBody(MODELS);
  const match = body.match(/<code class="copyable"[^>]*>[\s\S]*?<\/code>/);
  assert.ok(match, 'the model name keeps its copyable code element');
  const code = match[0];
  assert.match(code, /onclick="[^"]*copyText\(\$\{jsArg\(name\)\}\)/, 'click copies the name');
  assert.match(code, /onkeydown="[^"]*copyText\(\$\{jsArg\(name\)\}\)/, 'keyboard activation copies the name');
  assert.doesNotMatch(code, /openModelDrawer/, 'the name no longer opens the drawer');
  assert.match(code, /stopPropagation\(\)/, 'the row click handler does not also fire');
});

test('the row still opens the drawer away from its controls', () => {
  const body = renderModelsBody(MODELS);
  assert.match(
    body,
    /onclick="if\(!event\.target\.closest\('button,input,label,a,\.more-menu,\.provider-link'\)\)openModelDrawer/,
    'clicking elsewhere in the row opens the drawer',
  );
});
