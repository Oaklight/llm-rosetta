/**
 * Hint popups inside the model drawer stay fixed to the viewport.
 *
 * The open drawer used to keep a `transform: translateX(0)`: that value makes
 * the drawer the containing block for `position: fixed` descendants, so the
 * schema hint's viewport-computed left/top were applied inside the drawer and
 * the popup rendered off-screen while widening the drawer horizontally.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const css = readFileSync(join(
  here,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/css/components.css',
), 'utf8');

test('the open model drawer does not establish a containing block for fixed hints', () => {
  const rule = /\.model-drawer\.open\s*\{([^}]*)\}/.exec(css);
  assert.ok(rule, '.model-drawer.open rule still exists');
  assert.match(rule[1], /transform\s*:\s*none/);
});
