/**
 * Filter and search boxes must not offer the browser's saved-form history:
 * Chrome's dark native dropdown covers the admin filters with raw model names.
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
const html = readFileSync(join(ADMIN_DIR, 'admin.html'), 'utf8');

const SEARCH_INPUTS = [
  'modelSearch',
  'providerSearch',
  'keySearch',
  'routingModelSearch',
  'dumpIdSearch',
  'shimPageSearch',
  'clearDumpsInput',
];

test('admin search boxes disable browser autocomplete', () => {
  for (const id of SEARCH_INPUTS) {
    const tag = new RegExp(`<input[^>]*id="${id}"[^>]*>`).exec(html);
    assert.ok(tag, `missing input #${id}`);
    assert.match(tag[0], /autocomplete="off"/, `#${id} needs autocomplete="off"`);
  }
});

test('every free-text search input disables autocomplete', () => {
  for (const tag of html.match(/<input[^>]*>/g) || []) {
    if (!/type="search"/.test(tag)) continue;
    assert.match(tag, /autocomplete="off"/);
  }
});
