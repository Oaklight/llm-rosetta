/** Rename-merge confirmation preview and duplicate-upstream warning in the model form. */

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
const MODELS = readFileSync(join(ADMIN, 'js/tabs/models.js'), 'utf8');
const HTML = readFileSync(join(ADMIN, 'admin.html'), 'utf8');
const CSS = readFileSync(join(ADMIN, 'css/components.css'), 'utf8');

test('rename merge confirmation shows lane counts and keeps target settings', () => {
  assert.match(MODELS, /res\.merge_preview/);
  assert.match(MODELS, /confirm\.mergeModelPreview/);
  assert.match(MODELS, /lanes_to_add/);
  assert.match(MODELS, /duplicate_lanes/);
  assert.match(MODELS, /merge_result/);
  assert.match(MODELS, /toast\.modelMergedSummary/);
});

test('the model form warns when another alias uses the same provider and upstream', () => {
  assert.match(MODELS, /function _updateModelDuplicateWarning\(/);
  assert.match(MODELS, /_duplicateAliasesFor|_modelEntryLanes/);
  assert.match(MODELS, /model\.sameUpstreamWarning/);
  assert.match(HTML, /id="modelDuplicateWarning"/);
  assert.match(HTML, /oninput="onModelFieldInput\(\)"/);
  assert.match(CSS, /\.model-dup-warning\s*\{/);
});
