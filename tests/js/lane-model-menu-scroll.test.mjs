/**
 * A long upstream-model list scrolls inside its menu.
 *
 * The Fetch-from-provider menu for the upstream model carries
 * `menu more-menu lane-model-menu`.  `.more-menu` sets `overflow: hidden` for
 * the floating frame; when its rule won the cascade, the list's own cap and
 * scroll were dropped and a vendor with many models ran off the drawer with
 * no way to reach the rest.  The cap must win through specificity, not through
 * source order, because `.more-menu` sits later in the file.
 */

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const ADMIN = join(
  HERE,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin',
);
const CSS = readFileSync(join(ADMIN, 'css/components.css'), 'utf8')
  .replace(/\/\*[\s\S]*?\*\//g, '');
const HTML = readFileSync(join(ADMIN, 'admin.html'), 'utf8');

/**
 * The winning declaration of *property* for an element carrying *classes*,
 * over plain class-only selectors.  Equal specificity lets the later rule win,
 * as the browser does.
 */
function winner(property, classes) {
  let best = null;
  for (const m of CSS.matchAll(/([^{}]+)\{([^}]*)\}/g)) {
    const body = m[2];
    const value = new RegExp(`(?:^|;)\\s*${property}\\s*:\\s*([^;]+)`).exec(body);
    if (!value) continue;
    for (const part of m[1].split(',')) {
      const sel = part.trim();
      if (!/^\.[\w-]+(?:\.[\w-]+)*$/.test(sel)) continue;
      const names = sel.slice(1).split('.');
      if (!names.every((n) => classes.includes(n))) continue;
      if (!best || names.length >= best.weight) {
        best = { weight: names.length, value: value[1].trim() };
      }
    }
  }
  return best;
}

const LANE = ['menu', 'more-menu', 'lane-model-menu'];

test('both fetch menus carry the lane-model-menu hook', () => {
  assert.match(
    HTML,
    /class="menu more-menu lane-model-menu" id="modelUpstreamMenu"/,
  );
  assert.match(
    HTML,
    /class="menu more-menu lane-model-menu" id="laneEditModelsMenu"/,
  );
});

test('the lane model menu is capped and scrolls past .more-menu', () => {
  assert.equal(winner('max-height', LANE)?.value, '260px');
  assert.equal(winner('overflow-y', LANE)?.value, 'auto');
});
