/**
 * The fetch-models dialog preloads `vision` from the upstream's own models
 * listing when the vendor publishes input modalities.  The listing parser
 * lives on the server; this checks the dialog applies it to the row without
 * touching the other capability checkboxes.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const FETCH = readFileSync(
  join(
    HERE,
    '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin',
    'js/components/fetch-models.js',
  ),
  'utf8',
);

function bodyOf(text, signature) {
  const start = text.indexOf(signature);
  assert.notEqual(start, -1, `${signature} exists`);
  const end = text.indexOf('\n}\n', start);
  assert.notEqual(end, -1, `${signature} closes at the top level`);
  return text.slice(start, end);
}

test('the fetched capabilities map is stored on success and reset on open', () => {
  assert.match(FETCH, /S\._fetchCapabilities = data\.capabilities \|\| \{\};/);
  assert.match(FETCH, /S\._fetchCapabilities = \{\};/);
});

test('row capabilities take the measured vision and keep the dialog defaults', () => {
  const caps = bodyOf(FETCH, 'function _fetchRowCaps(');
  assert.match(caps, /S\._fetchCapabilities\[modelId\]/);
  assert.match(caps, /cap !== 'vision'/);
  assert.match(caps, /measured\.includes\('vision'\)/);
  assert.match(FETCH, /_fetchRowCaps\(meta, rowType, m\)/);
});
