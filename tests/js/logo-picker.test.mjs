/**
 * The provider logo picker must clear its stored custom URL when the operator
 * empties the field or clicks the clear button, not only when a search finds
 * nothing.  Otherwise a save keeps sending the URL the form no longer shows.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const SRC = readFileSync(
  join(HERE, '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/components/logo-picker.js'),
  'utf8',
);

test('emptying the logo input clears the custom URL and syncs the hidden value', () => {
  const start = SRC.indexOf('function _onInput(inst)');
  const end = SRC.indexOf('function _onClear(', start);
  assert.ok(start >= 0 && end > start);
  const fn = SRC.slice(start, end);
  assert.match(
    fn,
    /if \(!val\) \{[\s\S]*?inst\.selectedName = '';[\s\S]*?inst\.customUrl = '';[\s\S]*?_syncUI\(inst\);/,
  );
});

test('typing a plain search clears a previous custom URL and refreshes the preview', () => {
  const start = SRC.indexOf('function _onInput(inst)');
  const end = SRC.indexOf('function _onClear(', start);
  const fn = SRC.slice(start, end);
  assert.match(
    fn,
    /inst\.selectedName = '';[\s\S]*?inst\.customUrl = '';[\s\S]*?if \(inst\.open\) _syncUI\(inst\);/,
  );
});

test('the clear button also closes the dropdown before syncing the input', () => {
  const start = SRC.indexOf('function _onClear(');
  const end = SRC.indexOf('function _onKeydown', start);
  assert.ok(start >= 0 && end > start);
  const fn = SRC.slice(start, end);
  assert.match(fn, /inst\.customUrl = '';[\s\S]*?_closeDropdown\(inst\);[\s\S]*?_syncUI\(inst\);/);
});
