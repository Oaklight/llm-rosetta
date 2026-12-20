/** storage.js: localStorage that never throws. Run with `node --test tests/js/`. */
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { storageGet, storageSet, storageGetJson, storageSetJson } from '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/core/storage.js';

function install(impl) { globalThis.localStorage = impl; }

test('reads and writes through a working store', () => {
  const m = new Map();
  install({ getItem: (k) => (m.has(k) ? m.get(k) : null), setItem: (k, v) => m.set(k, String(v)) });
  assert.equal(storageGet('a', 'x'), 'x');
  assert.equal(storageSet('a', '1'), true);
  assert.equal(storageGet('a', 'x'), '1');
  assert.equal(storageSetJson('j', { n: 1 }), true);
  assert.deepEqual(storageGetJson('j', {}), { n: 1 });
});

test('a throwing store yields the fallback and reports no write', () => {
  const boom = () => { throw new Error('blocked'); };
  install({ getItem: boom, setItem: boom });
  assert.equal(storageGet('a', 'x'), 'x');
  assert.equal(storageSet('a', '1'), false);
  assert.deepEqual(storageGetJson('a', { d: 1 }), { d: 1 });
  assert.equal(storageSetJson('a', {}), false);
});

test('corrupt JSON yields the fallback', () => {
  install({ getItem: () => '{not json', setItem() {} });
  assert.deepEqual(storageGetJson('a', []), []);
});
