/**
 * The Provider preset lists every service, including a vendor whose only shim
 * serves a typed endpoint.
 *
 * Drex (Nace.ai) ships one shim, ``drex--systemone``, on the decisions model
 * type.  The preset tree used to filter to LLM shims, so the vendor was absent
 * from the dropdown and a stored decisions provider opened with a value the
 * tree could not name.  The LLM face picker must stay LLM-only: the preset can
 * name a decisions vendor, but a chat face cannot choose its shim.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  buildPresetTypeModel,
  buildLlmFaceTypeModel,
} from '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/core/shim-tree.js';

const SHIMS = [
  { name: 'openai--chat_completions', base: 'chat_completions', model_type: 'llm' },
  { name: 'openai--embedding', base: 'embedding', model_type: 'embeddings' },
  { name: 'drex--systemone', base: 'systemone', model_type: 'decisions', group_label: 'Drex' },
  { name: 'typesafe--systemone', base: 'systemone', model_type: 'decisions', group_label: 'TypeSafe' },
  { name: 'jina--embedding', base: 'embedding', model_type: 'embeddings' },
  { name: 'jina--rerank', base: 'rerank', model_type: 'rerank' },
];
const BASE_FORMATS = [{ name: 'chat_completions' }];

const values = (tree) => tree.roots.flatMap((r) =>
  r.children.length ? r.children.map((c) => c.value) : [r.name]);

test('the preset tree is built from the shims of every model type', () => {
  const tree = buildPresetTypeModel(SHIMS, BASE_FORMATS);
  const drex = tree.roots.find((r) => r.name === 'drex');
  assert.ok(drex, 'Drex (Nace.ai) must be a preset root');
  assert.equal(drex.kind, 'shim');
  assert.equal(drex.label, 'Drex');
  // Every registered shim, whatever its model type, is offered.
  for (const shim of SHIMS) assert.ok(values(tree).includes(shim.name), shim.name);
  // Bare formats still lead the list, as before.
  assert.equal(tree.roots[0].kind, 'format');
});

test('the LLM face picker stays LLM-only', () => {
  const tree = buildLlmFaceTypeModel(SHIMS, BASE_FORMATS);
  assert.ok(!tree.roots.some((r) => r.name === 'drex'));
  assert.ok(!tree.roots.some((r) => r.name === 'typesafe'));
  assert.ok(values(tree).includes('openai--chat_completions'));
  assert.ok(!values(tree).includes('drex--systemone'));
  assert.ok(!values(tree).includes('openai--embedding'));
  assert.ok(!values(tree).includes('jina--embedding'));
  assert.ok(!values(tree).includes('jina--rerank'));
});

test('the drawer builds the preset and LLM face trees with those builders', () => {
  const here = dirname(fileURLToPath(import.meta.url));
  const src = readFileSync(join(
    here,
    '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/tabs/providers.js',
  ), 'utf8');
  assert.match(src, /const typeModel = buildPresetTypeModel\(registeredShims, baseFormats\)/);
  assert.match(src, /const llmTypeModel = buildLlmFaceTypeModel\(registeredShims, baseFormats\)/);
  assert.match(src, /llmPicker\.setTree\(llmTypeModel\.roots, provType \|\| ''\)/);
});
