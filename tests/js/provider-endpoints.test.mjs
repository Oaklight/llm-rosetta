/**
 * The provider card's degraded-endpoint marker (#1106).
 *
 * A provider that serves several model types keeps the endpoints it parsed
 * when one of them fails; the failure travels to the panel as
 * `_auto_disabled_endpoints`.  The card must show it, and it must not invent
 * one: a marker that says nothing, or a shape the payload would never send,
 * has to be dropped rather than rendered as an empty chip.
 *
 * Run with `make test-js` (or `node --test tests/js/`).
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { degradedEndpoints, categoryKey, providerModelTypes } from '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/core/provider-endpoints.js';

test('a provider with no degraded endpoint yields nothing', () => {
  assert.deepEqual(degradedEndpoints({}), []);
  assert.deepEqual(degradedEndpoints({ base_url: 'https://x', _auto_disabled: { reason: 'r' } }), []);
  assert.deepEqual(degradedEndpoints(null), []);
  assert.deepEqual(degradedEndpoints(undefined), []);
});

test('degraded endpoints come back sorted by model type', () => {
  const cfg = {
    _auto_disabled_endpoints: {
      rerank: { reason: 'rerank_shim is unknown', category: 'unknown_shim' },
      embeddings: { reason: 'embeddings_shim serves llm, not embeddings', category: 'wrong_model_type' },
    },
  };
  assert.deepEqual(degradedEndpoints(cfg), [
    { type: 'embeddings', reason: 'embeddings_shim serves llm, not embeddings', category: 'wrong_model_type' },
    { type: 'rerank', reason: 'rerank_shim is unknown', category: 'unknown_shim' },
  ]);
});

test('a marker with no reason and no known category is dropped', () => {
  const cfg = {
    _auto_disabled_endpoints: {
      embeddings: { category: 'unknown_shim' },
      rerank: {},
      decision: { reason: '', category: '' },
      llm: null,
      other: 'not-a-marker',
    },
  };
  assert.deepEqual(degradedEndpoints(cfg), [
    { type: 'embeddings', reason: '', category: 'unknown_shim' },
  ]);
});

test('an unrecognised category keeps its reason and loses the category', () => {
  const cfg = { _auto_disabled_endpoints: { embeddings: { reason: 'something new', category: 'brand_new' } } };
  const [entry] = degradedEndpoints(cfg);
  assert.equal(entry.reason, 'something new');
  assert.equal(categoryKey(entry.category), '');
  // ...and the card then shows the reason, because the category has no label.
  assert.equal(categoryKey('unknown_shim'), 'provider.endpointCategory.unknown_shim');
});

test('a malformed marker container is ignored rather than thrown on', () => {
  assert.deepEqual(degradedEndpoints({ _auto_disabled_endpoints: 'nope' }), []);
  assert.deepEqual(degradedEndpoints({ _auto_disabled_endpoints: ['nope'] }), []);
  assert.deepEqual(degradedEndpoints({ _auto_disabled_endpoints: null }), []);
});

test('the whole-provider marker does not become an endpoint marker', () => {
  const cfg = {
    enabled: false,
    _auto_disabled: { reason: 'unknown shim nope--llm', category: 'unknown_shim', shim: 'nope--llm' },
  };
  assert.deepEqual(degradedEndpoints(cfg), []);
});

const SHIMS = [
  { name: 'openai--chat_completions', format: 'chat_completions', model_type: 'llm' },
  { name: 'cloudflare--chat', format: 'chat_completions', model_type: 'llm' },
  { name: 'cohere--embedding', format: 'openai', model_type: 'embeddings' },
  { name: 'jina--rerank', format: 'jina', model_type: 'rerank' },
  { name: 'nace--decisions', format: 'systemone', model_type: 'decisions' },
];
const MODEL_TYPES = [
  { name: 'llm', is_llm: true, formats: ['chat_completions', 'openai'] },
  {
    name: 'embeddings', is_llm: false, formats: ['openai', 'cohere'],
    config_shim_key: 'embeddings_shim', config_format_key: 'embeddings_format',
  },
  {
    name: 'rerank', is_llm: false, formats: ['jina'],
    config_shim_key: 'rerank_shim', config_format_key: 'rerank_format',
  },
  {
    name: 'decisions', is_llm: false, formats: ['systemone'],
    config_shim_key: 'decisions_shim', config_format_key: 'decisions_format',
  },
];
const BASE_FORMATS = [{ name: 'openai' }, { name: 'chat_completions' }];
const typesOf = (name, cfg) => providerModelTypes({
  name, cfg, shims: SHIMS, modelTypes: MODEL_TYPES, baseFormats: BASE_FORMATS,
});

test('a chat provider serves llm, including a bare base format', () => {
  assert.deepEqual(typesOf('chat', {
    type: 'openai--chat_completions', base_url: 'https://x',
  }), ['llm']);
  assert.deepEqual(typesOf('bare', { type: 'openai', base_url: 'https://x' }), ['llm']);
});

test('a typed-only provider serves only its own face', () => {
  assert.deepEqual(typesOf('embed', {
    type: 'embed',
    embeddings: { shim: 'cohere--embedding' },
  }), ['embeddings']);
  assert.deepEqual(typesOf('cohere--embedding', {
    type: 'cohere--embedding',
  }), ['embeddings']);
});

test('a multi-face provider lists every configured face, not others', () => {
  assert.deepEqual(typesOf('cf', {
    type: 'cloudflare--chat',
    embeddings: { shim: 'cohere--embedding' },
    decisions: { shim: 'nace--decisions' },
  }), ['llm', 'embeddings', 'decisions']);
});

test('a bare face format counts; a disabled or invalid face does not', () => {
  assert.deepEqual(typesOf('mixed', {
    type: 'openai--chat_completions',
    embeddings: { format: 'openai' },
    rerank: { format: 'not-a-format' },
    decisions: { shim: 'nace--decisions', enabled: false },
  }), ['llm', 'embeddings']);
  assert.deepEqual(typesOf('flat', {
    type: 'openai--chat_completions',
    embeddings_shim: 'cohere--embedding',
  }), ['llm', 'embeddings']);
  assert.deepEqual(typesOf('degraded', {
    type: 'openai--chat_completions',
    embeddings: { shim: 'cohere--embedding' },
    _auto_disabled_endpoints: { embeddings: { reason: 'bad', category: 'unknown_shim' } },
  }), ['llm']);
});

test('a disabled provider serves nothing', () => {
  assert.deepEqual(typesOf('off', {
    enabled: false, type: 'openai--chat_completions',
  }), []);
});
