/**
 * The update popover waits for the versions the server says it installed.
 *
 * The two distributions are versioned independently, so a release may move
 * one of them.  The apply response names the pair; a `null` there means "this
 * one stays put".  The first cut of this code compared every key of that pair,
 * so a core-only update was waited for as `{core: '0.14.1', gateway: null}` —
 * a value no `/health` answer can match — and a successful install ended in
 * "the gateway came back on the old version".
 *
 * Text-level like the other source checks here: the module keeps browser
 * state, so the suite reads the function and holds the match to the keys that
 * carry a version.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const UPDATES = readFileSync(
  join(
    HERE,
    '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/core/updates.js',
  ),
  'utf8',
);

/** A top-level function's body, from its signature to the first `}` at column 0. */
function bodyOf(text, signature) {
  const start = text.indexOf(signature);
  assert.notEqual(start, -1, `${signature} still exists`);
  const end = text.indexOf('\n}\n', start);
  assert.notEqual(end, -1, `${signature} closes at the top level`);
  return text.slice(start, end);
}

test('a key with no version is not waited for', () => {
  const body = bodyOf(UPDATES, 'async function _waitForRestart(');
  assert.match(
    body,
    /Object\.keys\(want\)\.filter\(key => want\[key\]\)/,
    'the wait drops the keys that carry no version',
  );
  assert.match(body, /wanted\.every\(/, 'the match runs over the filtered keys');
  assert.doesNotMatch(
    body,
    /Object\.keys\(want\)\.every\(/,
    'the unfiltered match is the defect this pins',
  );
});

test('nothing to wait for reloads instead of timing out', () => {
  const body = bodyOf(UPDATES, 'async function _waitForRestart(');
  const guard = body.indexOf('if (!wanted.length)');
  assert.notEqual(guard, -1, 'an empty pair has its own branch');
  assert.match(
    body.slice(guard, guard + 200),
    /location\.reload\(\)/,
    'the empty pair reloads at once',
  );
});

test('the apply response pair is what the wait receives', () => {
  const body = bodyOf(UPDATES, 'export async function applyUpdate(');
  assert.match(
    body,
    /_waitForRestart\(\(result && result\.targets\) \|\| \{gateway: target\.version\}\)/,
    'the server pair is used, with the release version as the fallback',
  );
});
